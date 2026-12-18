"""ONNX modelini TIDL (C7x/MMA hızlandırıcı) için derler: model/tidl_artifacts/ üretir.

x86 Linux'ta (ör. WSL Ubuntu) TI edgeai-tidl-tools 11_00_00_00 ile çalıştırılır (kartın C7x yazılımıyla aynı sürüm olmalı; 11_00_08_00 ile derlenen model kartta açılmadı); tidl_tools yalnız x86
için dağıtılır (kartta derleme denendi, çöküyor). Gereken: Python 3.10, onnxruntime_tidl x86 tekerleği,
TIDL_TOOLS_PATH=<tidl_tools klasörü>, LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:
  TIDL_TOOLS_PATH=~/tidl_tools LD_LIBRARY_PATH=~/tidl_tools python training/derle.py --model model --kalibrasyon veri
Üretilen model/tidl_artifacts/ kartta TIDLExecutionProvider ile kullanılır.

8 bit nicemleme için kalibrasyon pencereleri EĞİTİM kayıtlarından alınır (test-seti kullanılmaz).
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from onisleme import PENCERE, kayit_oku, model_girdisi, pencerele  # noqa: E402


def kalibrasyon_pencereleri(kok: Path, adet: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    tum = [pencerele(kayit_oku(y)[0], PENCERE, PENCERE) for y in sorted(kok.rglob("*.csv"))]
    X = np.concatenate(tum)
    return X[rng.choice(len(X), size=min(adet, len(X)), replace=False)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", type=Path, default=Path("model"))
    a.add_argument("--kalibrasyon", type=Path, required=True)
    a.add_argument("--adet", type=int, default=32)
    a.add_argument("--bit", type=int, default=8, choices=(8, 16))
    args = a.parse_args()

    import onnxruntime as ort
    onnx = str(args.model / "model.onnx")
    art = args.model / "tidl_artifacts"
    shutil.rmtree(art, ignore_errors=True)
    art.mkdir(parents=True)
    X = kalibrasyon_pencereleri(args.kalibrasyon, args.adet)
    secenekler = {
        "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
        "artifacts_folder": str(art),
        "tensor_bits": args.bit,
        "accuracy_level": 1,
        "debug_level": 0,
        "advanced_options:calibration_frames": len(X),
        "advanced_options:calibration_iterations": 3,
    }
    sess = ort.InferenceSession(onnx, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                provider_options=[secenekler, {}])
    giris = sess.get_inputs()[0].name
    for x in model_girdisi(X):
        sess.run(None, {giris: x[None]})
    del sess
    print("derlendi:", sorted(p.name for p in art.iterdir()))


if __name__ == "__main__":
    main()
