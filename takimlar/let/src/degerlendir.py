"""test-seti/ üzerinde modeli çalıştırır ve sonuc.json yazar.

test-seti/
  siniflar.txt               sınıf adları (model çıkış sırası)
  kayitlar/<sinif>/*.csv     akım kayıtları (biçim: src/onisleme.py)

Her kayıt pencerelere bölünür; kaydın sınıfı pencere olasılıklarının ortalamasıyla belirlenir.
Metrik: makro F1 (sınıflar dengesiz olabileceği ve arızayı kaçırmak pahalı olduğu için doğruluktan uygun).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from onisleme import kayit_oku, model_girdisi, pencerele  # noqa: E402


def oturum_ac(model_dizini: Path):
    """C7x/MMA (TIDL) varsa onu kullanır; açılamazsa CPU'ya düşer. LET_TIDL=0 ile CPU zorlanır."""
    import os
    import onnxruntime as ort
    onnx = model_dizini / "model.onnx"
    artifacts = model_dizini / "tidl_artifacts"
    if (os.environ.get("LET_TIDL", "1") != "0" and artifacts.is_dir()
            and "TIDLExecutionProvider" in ort.get_available_providers()):
        try:
            return ort.InferenceSession(
                str(onnx),
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"artifacts_folder": str(artifacts)}, {}],
            )
        except Exception as e:  # noqa: BLE001 — hızlandırıcı açılamazsa değerlendirme yine de tamamlanmalı
            print(f"UYARI: TIDL açılamadı ({e}); CPU kullanılıyor", file=sys.stderr)
    print("Bilgi: CPUExecutionProvider", file=sys.stderr)
    return ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])


def makro_f1(y, p, k):
    f1 = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--test-seti", type=Path, required=True)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--sonuc", type=Path, required=True)
    args = a.parse_args()

    siniflar = (args.test_seti / "siniflar.txt").read_text(encoding="utf-8").split()
    sess = oturum_ac(args.model)
    giris = sess.get_inputs()[0].name

    y, p, gecikmeler = [], [], []
    for ci, sinif in enumerate(siniflar):
        for yol in sorted((args.test_seti / "kayitlar" / sinif).glob("*.csv")):
            sinyal, _ = kayit_oku(yol)
            x = model_girdisi(pencerele(sinyal))
            olas = []
            for i in range(len(x)):          # canlı çalışmadaki gibi pencere pencere
                t = time.perf_counter()
                cikti = sess.run(None, {giris: x[i:i + 1]})[0]
                gecikmeler.append((time.perf_counter() - t) * 1000)
                e = np.exp(cikti - cikti.max())
                olas.append((e / e.sum()).reshape(-1))
            y.append(ci)
            p.append(int(np.mean(olas, axis=0).argmax()))

    y, p, g = np.array(y), np.array(p), np.array(gecikmeler)
    sonuc = {
        "metrik_adi": "makro_F1",
        "metrik_degeri": round(makro_f1(y, p, len(siniflar)), 4),
        "fps": round(1000 / g.mean(), 1),
        "gecikme_ort_ms": round(float(g.mean()), 3),
        "gecikme_p95_ms": round(float(np.percentile(g, 95)), 3),
        "ornek_sayisi": int(len(y)),
        "ek_metrikler": {"dogruluk": round(float((y == p).mean()), 4), "pencere_sayisi": int(len(g))},
    }
    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False))


if __name__ == "__main__":
    main()
