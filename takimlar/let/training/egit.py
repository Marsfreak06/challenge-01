"""WDCNN eğitimi ve ONNX'e aktarma.

Model: WDCNN — Zhang, Peng, Li, Chen, Zhang (2017), "A New Deep Learning Model for Fault Diagnosis
with Good Anti-Noise and Domain Adaptation Ability on Raw Vibration Signals", Sensors 17(2):425.
Ham 1B sinyal üzerinde çalışan, ilk katmanı geniş çekirdekli (64) küçük bir CNN; arıza teşhisinde
yaygın kabul görmüş bir referans modeldir (bu uyarlamada ~79 bin parametre, kart kaynaklarına uygun).
Uyarlama: 1B evrişimler TIDL uyumu için 2B (1xK) evrişim olarak yazılmıştır; giriş PENCERE örnek, ilk katman
çok fazlı (polyphase) eşdeğer biçimde (src/onisleme.py: model_girdisi) — modelin tamamı C7x'te çalışır.

Kullanım (repo kökünden değil, takım klasöründen):
  python training/egit.py --veri veri --cikti model
veri/<sinif>/*.csv : eğitim kayıtları (src/veri_topla.py çıktısı). test-seti/ eğitimde KULLANILMAZ.

Sızıntıyı önlemek için doğrulama ayrımı pencere değil KAYIT düzeyinde yapılır.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from onisleme import ADIM, DOLGU, FAZ, PENCERE, kayit_oku, model_girdisi, pencerele  # noqa: E402

TOHUM = 42


class WDCNN(nn.Module):
    def __init__(self, sinif_sayisi: int):
        super().__init__()

        def blok(g, c, k, s=1, p=1):
            return [nn.Conv2d(g, c, (1, k), (1, s), (0, p)), nn.BatchNorm2d(c), nn.ReLU(),
                    nn.MaxPool2d((1, 2), (1, 2))]

        self.ozellik = nn.Sequential(
            # Geniş ilk katman (WDCNN: çekirdek 64, adım 16) çok fazlı girişte eşdeğer biçimi:
            # 16 faz kanalı, çekirdek 4, adım 1. Sıfır dolgu (sol 1 / sağ 2 = orijinalde sol 16 / sağ 32)
            # src/onisleme.py'de yapılır; modelde Pad katmanı TIDL'de yanlış uygulanıyordu.
            nn.Conv2d(FAZ, 16, (1, 4)), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d((1, 2), (1, 2)),   # L/16 -> L/32
            *blok(16, 32, 3),           # 64
            *blok(32, 64, 3),           # 32
            *blok(64, 64, 3),           # 16
            *blok(64, 64, 3, p=0),
        )
        with torch.no_grad():
            duz = self.ozellik(torch.zeros(1, FAZ, 1, PENCERE // FAZ + sum(DOLGU))).numel()
        self.siniflayici = nn.Sequential(
            nn.Flatten(), nn.Linear(duz, 100), nn.ReLU(), nn.Dropout(0.3), nn.Linear(100, sinif_sayisi))

    def forward(self, x):
        return self.siniflayici(self.ozellik(x))


def kayitlari_yukle(kok: Path, siniflar):
    kayitlar = []
    for ci, s in enumerate(siniflar):
        for yol in sorted((kok / s).glob("*.csv")):
            sinyal, _ = kayit_oku(yol)
            kayitlar.append((yol.name, ci, sinyal))
    return kayitlar


DC_KAYMA_A = 0.001   # ±1 mA: oturumlar arası pil/sıcaklık kaynaklı küçük DC farklarını modele "önemsiz" öğretir


def artir(x: np.ndarray) -> np.ndarray:
    """Oturumlar arası farklara dayanıklılık: rastgele kazanç, DC kayması ve küçük gürültü.
    DC kayması, modelin küçük ortalama akım farklarını ezberlemesini engeller (ölçülen sorun:
    yalnız 1. oturumla eğitilen model 2. oturumda makro-F1 0.12'ye düşüyordu)."""
    x = x * np.random.uniform(0.9, 1.1, size=(len(x), 1))
    x = x + np.random.uniform(-DC_KAYMA_A, DC_KAYMA_A, size=(len(x), 1))
    return x + np.random.normal(0, 3e-4, size=x.shape)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, required=True)
    a.add_argument("--siniflar", type=Path, default=Path("test-seti/siniflar.txt"))
    a.add_argument("--cikti", type=Path, default=Path("model"))
    a.add_argument("--epok", type=int, default=40)
    a.add_argument("--dogrulama", type=float, default=0.25, help="doğrulamaya ayrılan kayıt oranı")
    a.add_argument("--tohum", type=int, default=TOHUM)
    args = a.parse_args()

    random.seed(args.tohum); np.random.seed(args.tohum); torch.manual_seed(args.tohum)
    siniflar = args.siniflar.read_text(encoding="utf-8").split()
    kayitlar = kayitlari_yukle(args.veri, siniflar)

    egitim, dogr = [], []
    for ci in range(len(siniflar)):          # her sınıftan kayıt düzeyinde ayrım
        ks = [k for k in kayitlar if k[1] == ci]
        random.shuffle(ks)
        n = max(1, int(round(len(ks) * args.dogrulama)))
        if len(ks) < 2:
            raise SystemExit(f"'{siniflar[ci]}' sınıfında en az 2 kayıt gerekli (bulunan {len(ks)})")
        dogr += ks[:n]; egitim += ks[n:]

    def pencereler(liste, adim):
        X, Y = [], []
        for _, ci, s in liste:
            w = pencerele(s, PENCERE, adim)
            X.append(w); Y += [ci] * len(w)
        return np.concatenate(X), np.array(Y)

    Xe, Ye = pencereler(egitim, ADIM // 4)       # eğitimde daha sık pencere (artırma)
    Xd, Yd = pencereler(dogr, ADIM)
    print(f"eğitim: {len(egitim)} kayıt / {len(Xe)} pencere, doğrulama: {len(dogr)} kayıt / {len(Xd)} pencere")

    model = WDCNN(len(siniflar))
    opt = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epok)
    kayip = nn.CrossEntropyLoss()
    xd = torch.from_numpy(model_girdisi(Xd))
    en_iyi, en_iyi_durum = -1.0, None
    for ep in range(args.epok):
        model.train()
        sira = np.random.permutation(len(Xe))
        for i in range(0, len(sira), 64):
            j = sira[i:i + 64]
            xb = torch.from_numpy(model_girdisi(artir(Xe[j])))
            yb = torch.from_numpy(Ye[j]).long()
            opt.zero_grad(); l = kayip(model(xb), yb); l.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            p = model(xd).argmax(1).numpy()
        f1 = makro_f1(Yd, p, len(siniflar))
        if f1 > en_iyi:
            en_iyi, en_iyi_durum = f1, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"epok {ep + 1:2d}  kayıp {l.item():.3f}  doğrulama makro-F1 {f1:.3f}")

    model.load_state_dict(en_iyi_durum); model.eval()
    with torch.no_grad():
        p = model(xd).argmax(1).numpy()
    karisiklik = np.zeros((len(siniflar),) * 2, int)
    for y, q in zip(Yd, p):
        karisiklik[y, q] += 1

    args.cikti.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.zeros(1, FAZ, 1, PENCERE // FAZ + sum(DOLGU)), args.cikti / "model.onnx",
                      input_names=["giris"], output_names=["cikis"], opset_version=13,
                      do_constant_folding=True, dynamo=False)
    import onnx  # TIDL ara katman boyutlarını ister; yoksa hiçbir katman hızlandırıcıya atanmaz
    onnx.save(onnx.shape_inference.infer_shapes(onnx.load(args.cikti / "model.onnx")), args.cikti / "model.onnx")
    rapor = {"model": "WDCNN (Zhang vd., 2017)", "dogrulama_makro_f1": round(en_iyi, 4),
             "siniflar": siniflar, "karisiklik_matrisi": karisiklik.tolist(),
             "egitim_kayitlari": [k[0] for k in egitim], "dogrulama_kayitlari": [k[0] for k in dogr],
             "parametre_sayisi": sum(p.numel() for p in model.parameters()), "tohum": args.tohum}
    (args.cikti / "egitim_raporu.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: rapor[k] for k in ("dogrulama_makro_f1", "karisiklik_matrisi", "parametre_sayisi")}))


def makro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


if __name__ == "__main__":
    main()
