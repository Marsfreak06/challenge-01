"""Eğitim ve çıkarımda ORTAK ön işleme. İki tarafta da aynı kod kullanılmalı (tekrarlanabilirlik).

Kayıt biçimi (CSV): ilk satır `# fs=<Hz>`, ikinci satır başlık `akim_a`, sonra her satırda bir örnek (amper).
"""
from pathlib import Path

import numpy as np

FS = 1_880           # INA219 12 bit (532 us) ile ~1.9 kHz
PENCERE = 8192       # ~4.4 s: ~100 dev/dk (1.7 Hz) redüktör çıkış milinin ~7 turu
ADIM = 1024          # her ~0.55 s yeni tahmin (%75 örtüşme)


def kayit_oku(yol: Path) -> tuple[np.ndarray, int]:
    """CSV kaydını okur; (sinyal, fs) döndürür."""
    with open(yol, encoding="utf-8") as f:
        ilk = f.readline().strip()
    fs = int(ilk.split("=")[1]) if ilk.startswith("# fs=") else FS
    sinyal = np.loadtxt(yol, delimiter=",", skiprows=2, dtype=np.float32)
    return sinyal.reshape(-1), fs


def pencerele(sinyal: np.ndarray, pencere: int = PENCERE, adim: int = ADIM) -> np.ndarray:
    """Sinyali (N, pencere) boyutlu örtüşen pencerelere böler."""
    if len(sinyal) < pencere:
        raise ValueError(f"kayıt çok kısa: {len(sinyal)} < {pencere}")
    n = 1 + (len(sinyal) - pencere) // adim
    return np.stack([sinyal[i * adim: i * adim + pencere] for i in range(n)])


OLCEK_A = 0.1        # sabit ölçek (amper). Z-skor KULLANILMAZ: ortalama akım seviyesi
                     # aşırı yük sınıfının en güçlü göstergesidir, pencere başına z-skor onu siler.


def normalize(pencereler: np.ndarray) -> np.ndarray:
    """Sabit ölçekleme: DC seviye (yük) ve dalgalanma (mekanik arıza) bilgisi birlikte korunur.
    Oturumlar arası farklara dayanıklılık eğitimde kazanç ve DC kayması artırmasıyla sağlanır."""
    return (pencereler / OLCEK_A).astype(np.float32)


FAZ = 16             # WDCNN ilk katman adımı
DOLGU = (1, 2)       # ilk evrişimin sıfır dolgusu (sol, sağ), model girişi [1, 16, 1, 515]


def model_girdisi(pencereler: np.ndarray) -> np.ndarray:
    """(N, L) -> (N, 16, 1, L/16) çok fazlı (polyphase) ayrıştırma: kanal c, j. sütun = x[16j + c].
    WDCNN'in "çekirdek 64, adım 16" ilk evrişimi bu girişte "16 kanal, çekirdek 4, adım 1" evrişimine
    birebir eşdeğerdir. TIDL (C7x/MMA) yatay/dikey adımların eşit olmasını istediği için ilk katman
    ancak bu biçimde hızlandırıcıda çalışır; böylece modelin tamamı C7x'e atanır."""
    x = normalize(pencereler)
    n, L = x.shape
    x = x.reshape(n, L // FAZ, FAZ).transpose(0, 2, 1)[:, :, None, :]
    # İlk evrişimin sıfır dolgusu (sol 1, sağ 2) modelde değil burada yapılır: PyTorch asimetrik dolguyu
    # ONNX'e bir hesap zinciriyle aktarıyor ve TIDL bunu yanlış uyguluyor (kartta doğruluk çöküyordu).
    return np.ascontiguousarray(np.pad(x, ((0, 0), (0, 0), (0, 0), DOLGU)))
