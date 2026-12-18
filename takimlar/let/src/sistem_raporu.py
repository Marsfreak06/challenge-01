"""Sistem raporu: kart, hızlandırıcı, sensörler, düzenek ve model tek ekranda (yalnız okur).

Kullanım:  sudo python3 src/sistem_raporu.py --bus 1
Demo başında "neyle çalışıyoruz" sorusunu cevaplar. INA219'un ayarlarını DEĞİŞTİRMEZ;
yalnız register okur. Güç yönetim çipinin (PMIC) veriyoluna hiç dokunmaz.
"""
import argparse
import fcntl
import glob
import json
import os
import platform
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))

DUZENEK = [  # kartta otomatik algılanamayan mekanik/elektrik parçalar
    ("Motor", "5V mikro redüktörlü DC motor, çıkış ~100 dev/dk (mil ~108 Hz, kolektör ~650 Hz)"),
    ("Güç", "3.7V 300 mAh LiPo, yalnız motor için; eksi ucu kartın GND'sine bağlı"),
    ("Akım yolu", "Pil(+) -> INA219 VIN+ -> 0.1 ohm şönt -> VIN- -> motor -> pil(-)"),
    ("Arıza düzenekleri", "dengesizlik: çıkış miline eksantrik ağırlık; aşırı yük: çıkış milinin frenlenmesi"),
]


CIP = {"tps65219": "güç yönetim çipi (PMIC); bu veriyoluna kod hiç yazmaz", "24c512": "EEPROM (kart kimliği)",
       "ds1340": "gerçek zaman saati (RTC)", "hdc2010": "sıcaklık / nem sensörü",
       "sii9022": "HDMI verici", "icm20948": "9 eksenli IMU"}


def baslik(t):
    print(f"\n== {t} " + "=" * max(0, 60 - len(t)))


def satir(ad, deger, aciklama=""):
    print(f"  {ad:<22} {deger}" + (f"\n  {'':<22} -> {aciklama}" if aciklama else ""))


def oku(yol, varsayilan="?"):
    try:
        return Path(yol).read_text(errors="ignore").strip("\x00\n ")
    except OSError:
        return varsayilan


def pmic_bus(bus):
    return any(k in oku(a, "").lower() for a in glob.glob(f"/sys/bus/i2c/devices/{bus}-*/name") for k in ("tps", "pmic"))


def ina219_oku(bus, adres, sont_ohm):
    """Yalnız okuma: config, şönt ve bara gerilimi register'ları."""
    if pmic_bus(bus):
        return None, "bu veriyolu güç yönetim çipine ait, okunmadı"
    try:
        fd = os.open(f"/dev/i2c-{bus}", os.O_RDWR)
    except OSError as e:
        return None, f"/dev/i2c-{bus} açılamadı ({e.strerror})"
    try:
        fcntl.ioctl(fd, 0x0703, adres)

        def reg(r):
            os.write(fd, bytes([r]))
            return int.from_bytes(os.read(fd, 2), "big")
        cfg, sont, bara = reg(0x00), reg(0x01), reg(0x02)
    except OSError:
        return None, f"bus={bus} 0x{adres:02x} adresinde cevap yok (kablo / adres?)"
    finally:
        os.close(fd)
    sont = sont - 0x10000 if sont & 0x8000 else sont
    akim_ma = sont * 10e-6 / sont_ohm * 1000
    mod = {0b101: "yalnız şönt, sürekli", 0b111: "şönt + bara, sürekli"}.get(cfg & 7, f"mod {cfg & 7:03b}")
    bara_v = (bara >> 3) * 0.004 if cfg & 7 == 0b111 else None
    return {"config": f"0x{cfg:04x} ({mod})", "akim_ma": akim_ma, "bara_v": bara_v}, None


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--bus", type=int, default=1, help="INA219'un I2C veriyolu")
    a.add_argument("--adres", type=lambda s: int(s, 0), default=0x40)
    a.add_argument("--sont", type=float, default=0.1, help="şönt direnci (ohm)")
    a.add_argument("--model", type=Path, default=KOK / "model")
    args = a.parse_args()

    baslik("Kart")
    satir("Model", oku("/proc/device-tree/model"))
    satir("İşlemci", f"{os.cpu_count()} x {platform.machine()}" + (" (Arm Cortex-A53)" if platform.machine() == "aarch64" else ""))
    mem = next((l.split()[1] for l in oku("/proc/meminfo", "").splitlines() if l.startswith("MemTotal")), "0")
    satir("Bellek", f"{int(mem) / 1048576:.1f} GB")
    satir("İşletim sistemi", next((l.split("=", 1)[1].strip('"') for l in oku("/etc/os-release", "").splitlines()
                                   if l.startswith("PRETTY_NAME")), "?") + f", çekirdek {platform.release()}")

    baslik("Yapay zekâ hızlandırıcısı")
    try:
        import onnxruntime as ort
        prov = ort.get_available_providers()
        satir("ONNX Runtime", ort.__version__)
        satir("Sağlayıcılar", ", ".join(prov),
              "TIDLExecutionProvider = C7x DSP + MMA matris hızlandırıcısı (~4 TOPS)" if "TIDLExecutionProvider" in prov
              else "TIDL yok: 'source /opt/t3-edgeai-env' ile çalıştırın")
    except ImportError:
        satir("ONNX Runtime", "kurulu değil")

    baslik("Kart üzerindeki I2C cihazları (sürücü adları)")
    for ad in sorted(glob.glob("/sys/bus/i2c/devices/[0-9]*-[0-9]*/name")):
        cihaz, isim = Path(ad).parent.name, oku(ad)
        satir(cihaz, isim, CIP.get(isim, ""))
    iio = [oku(p) for p in sorted(glob.glob("/sys/bus/iio/devices/*/name"))]
    if iio:
        satir("IIO sensörleri", ", ".join(iio), "kartın kendi sensörleri; bu projede kullanılmıyor")

    baslik("Akım sensörü (INA219)")
    sonuc, hata = ina219_oku(args.bus, args.adres, args.sont)
    if hata:
        satir("Durum", "BULUNAMADI", hata)
    else:
        satir("Konum", f"/dev/i2c-{args.bus}, adres 0x{args.adres:02x}")
        satir("Ayar", sonuc["config"])
        satir("Anlık akım", f"{sonuc['akim_ma']:.1f} mA",
              "boşta dönen motor ~13 mA; ~0 mA ise motor duruyor ya da pil bağlı değil")
        if sonuc["bara_v"] is not None:
            satir("Motor gerilimi", f"{sonuc['bara_v']:.2f} V")

    baslik("Düzenek")
    for ad, deger in DUZENEK:
        satir(ad, deger)

    baslik("Model")
    onnx = args.model / "model.onnx"
    satir("Dosya", f"{onnx.relative_to(KOK) if onnx.exists() else 'YOK'}"
          + (f" ({onnx.stat().st_size / 1e6:.2f} MB)" if onnx.exists() else ""))
    rapor = args.model / "egitim_raporu.json"
    if rapor.exists():
        r = json.loads(rapor.read_text(encoding="utf-8"))
        satir("Mimari", "WDCNN (Zhang vd. 2017), ham akım sinyali üzerinde 1B CNN")
        satir("Parametre", f"{r.get('parametre_sayisi', '?'):,}")
        satir("Sınıflar", ", ".join(r.get("siniflar", [])))
        satir("Doğrulama makro F1", r.get("dogrulama_makro_f1", "?"))
    try:
        from onisleme import FS, PENCERE
        satir("Giriş", f"{PENCERE} örnek = {PENCERE / FS:.1f} s akım, {FS} Hz")
    except ImportError:
        pass
    art = args.model / "tidl_artifacts"
    meta = oku(art / "onnxrtMetaData.txt", "")
    satir("TIDL derlemesi", "var" if art.is_dir() else "yok",
          next((f"{l.split('=')[1]} katman tek alt grafikte C7x'e derlendi" for l in meta.splitlines()
                if l.startswith("numGraphNodes")), ""))


if __name__ == "__main__":
    main()
