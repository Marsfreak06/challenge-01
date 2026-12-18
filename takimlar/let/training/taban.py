"""Klasik karşılaştırma modeli (taban çizgisi): FFT bant enerjileri + ortalama akım -> çok sınıflı
lojistik regresyon. Motor akım imza analizinde (MCSA) yaygın kullanılan elle tasarlanmış öznitelik yaklaşımı.
WDCNN ile AYNI veri bölmelerinde, aynı kayıt düzeyi karar kuralıyla (pencere olasılıklarının ortalaması)
karşılaştırılır.

  python training/taban.py --egitim <veri_klasoru> --test <test-seti> --siniflar test-seti/siniflar.txt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from onisleme import ADIM, PENCERE, kayit_oku, pencerele  # noqa: E402

FS = 1879
BANTLAR = np.geomspace(0.5, FS / 2, 65)          # 64 logaritmik bant


def oznitelik(w: np.ndarray) -> np.ndarray:
    X = np.abs(np.fft.rfft((w - w.mean(axis=1, keepdims=True)) * np.hanning(w.shape[1]), axis=1))
    f = np.fft.rfftfreq(w.shape[1], 1 / FS)
    e = np.stack([(X[:, (f >= a) & (f < b)] ** 2).sum(1) for a, b in zip(BANTLAR[:-1], BANTLAR[1:])], 1)
    return np.concatenate([np.log(e + 1e-12), w.mean(1, keepdims=True) * 100], 1).astype(np.float32)


def yukle(kok: Path, siniflar, alt=""):
    kayitlar = []
    for ci, s in enumerate(siniflar):
        for y in sorted((kok / alt / s).glob("*.csv")):
            kayitlar.append((ci, oznitelik(pencerele(kayit_oku(y)[0], PENCERE, ADIM))))
    return kayitlar


def makro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--egitim", type=Path, required=True)
    a.add_argument("--test", type=Path, required=True, help="test-seti/ biçiminde klasör (kayitlar/<sinif>)")
    a.add_argument("--siniflar", type=Path, required=True)
    args = a.parse_args()
    torch.manual_seed(42)
    sn = args.siniflar.read_text(encoding="utf-8").split()
    egt = yukle(args.egitim, sn)
    X = np.concatenate([x for _, x in egt]); Y = np.concatenate([[c] * len(x) for c, x in egt])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    lin = torch.nn.Linear(X.shape[1], len(sn))
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=300)
    xt, yt = torch.from_numpy((X - mu) / sd), torch.from_numpy(Y).long()

    def kapanis():
        opt.zero_grad()
        l = torch.nn.functional.cross_entropy(lin(xt), yt) + 1e-3 * lin.weight.pow(2).sum()
        l.backward()
        return l
    opt.step(kapanis)

    y, p = [], []
    with torch.no_grad():
        for c, x in yukle(args.test, sn, "kayitlar"):
            pr = torch.softmax(lin(torch.from_numpy((x - mu) / sd)), 1).mean(0)
            y.append(c); p.append(int(pr.argmax()))
    y, p = np.array(y), np.array(p)
    print(f"taban (FFT+lojistik): makro-F1 {makro_f1(y, p, len(sn)):.3f}  doğruluk {(y == p).mean():.3f}  "
          f"kayıt {len(y)}")


if __name__ == "__main__":
    main()
