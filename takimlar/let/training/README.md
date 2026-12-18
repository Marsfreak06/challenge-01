# training/

Eğitim bilgisayarda (CPU, PyTorch), TIDL derlemesi x86 Linux'ta (WSL Ubuntu) yapılır. Eğitim verisi repoda yoktur; niteliği ana README'nin "Model" başlığındadır.

| Dosya | Görev |
|---|---|
| `egit.py` | WDCNN eğitimi (kayıt düzeyinde doğrulama ayrımı, sabit tohum 42) ve ONNX'e aktarma → `model/model.onnx`, `model/egitim_raporu.json` |
| `taban.py` | Klasik karşılaştırma modeli: FFT bant enerjileri + lojistik regresyon, aynı veri bölmelerinde |
| `derle.py` | ONNX → TIDL (8 bit) derlemesi → `model/tidl_artifacts/`; kalibrasyon yalnız eğitim kayıtlarından |
