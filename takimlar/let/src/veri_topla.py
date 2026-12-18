"""INA219 akım sensöründen veri toplama (I2C, ek ADC gerekmez, ek Python paketi gerekmez).

Kullanım:  python3 src/veri_topla.py --sinif saglikli --sure 30 --cikti veri/saglikli_001.csv
           python3 src/veri_topla.py --tara      # I2C veriyollarında INA219'u (0x40) arar

Bağlantı: INA219 VCC->3.3V, GND->GND, SDA/SCL->kartın 40 pinli başlığındaki I2C pinleri.
Motor akımı INA219'un VIN+ -> VIN- (şönt) üzerinden geçer (yüksek taraf, en fazla 26 V).

Hız için INA219 "yalnız şönt, sürekli" modunda çalıştırılır ve register işaretçisi bir kez
şönt gerilimine ayarlanır; sonra her okuma yalnızca 2 bayttır.
Dönüşüm süreleri (veri sayfası): 9 bit 84 us, 10 bit 148 us, 11 bit 276 us, 12 bit 532 us.
"""
import argparse
import fcntl
import glob
import os
import time
from pathlib import Path

import numpy as np

I2C_SLAVE = 0x0703
REG_CONFIG, REG_SHUNT = 0x00, 0x01
SADC = {9: 0b0000, 10: 0b0001, 11: 0b0010, 12: 0b0011}
DONUSUM_US = {9: 84, 10: 148, 11: 276, 12: 532}
PGA = {40: 0b00, 80: 0b01, 160: 0b10, 320: 0b11}   # şönt tam ölçek (mV)


def ina219_ac(bus: int, adres: int, bit: int, pga_mv: int) -> int:
    # GÜVENLİK: güç yönetim çipinin (PMIC, ör. tps65219 — O1'de bus 2) bulunduğu veriyoluna asla yazma.
    for ad in glob.glob(f"/sys/bus/i2c/devices/{bus}-*/name"):
        if any(k in open(ad).read().lower() for k in ("tps", "pmic")):
            raise SystemExit(f"bus={bus} kart üzerindeki güç yönetim çipinin veriyolu; INA219 başka veriyolunda olmalı.")
    fd = os.open(f"/dev/i2c-{bus}", os.O_RDWR)
    fcntl.ioctl(fd, I2C_SLAVE, adres)
    # GÜVENLİK: kart üzerindeki başka bir çipe (PMIC vb.) yazmamak için önce kimlik doğrula.
    # INA219 açılışta config = 0x399F; kalibrasyon register'ı (0x05) yazılmadıysa 0 okunur.
    os.write(fd, bytes([REG_CONFIG]))
    cfg = int.from_bytes(os.read(fd, 2), "big")
    os.write(fd, bytes([0x05]))
    kal = int.from_bytes(os.read(fd, 2), "big")
    if cfg not in (0x399F,) and (cfg & 0x7) != 0b101 or kal != 0:
        os.close(fd)
        raise SystemExit(f"bus={bus} 0x{adres:02x} INA219 gibi görünmüyor (config=0x{cfg:04x}, kal=0x{kal:04x}); "
                         "hiçbir şey yazılmadı.")
    config = (PGA[pga_mv] << 11) | (0b0011 << 7) | (SADC[bit] << 3) | 0b101  # yalnız şönt, sürekli
    os.write(fd, bytes([REG_CONFIG, config >> 8, config & 0xFF]))
    os.write(fd, bytes([REG_SHUNT]))   # işaretçi şönt register'ında kalır
    time.sleep(0.01)
    return fd


def topla(fd: int, sure_s: float, fs: int, sont_ohm: float) -> tuple[np.ndarray, int]:
    n = int(sure_s * fs)
    ham = np.empty(n, dtype=np.int16)
    periyot = 1.0 / fs
    t0 = time.perf_counter()
    sonraki = t0
    for i in range(n):
        b = os.read(fd, 2)
        ham[i] = int.from_bytes(b, "big", signed=True)
        sonraki += periyot
        while time.perf_counter() < sonraki:
            pass
    gercek_fs = int(round(n / (time.perf_counter() - t0)))
    akim = ham.astype(np.float32) * 10e-6 / sont_ohm      # şönt LSB = 10 uV
    return akim, gercek_fs


def tara():
    for yol in sorted(glob.glob("/dev/i2c-*")):
        bus = int(yol.split("-")[1])
        if any(k in open(ad).read().lower() for ad in glob.glob(f"/sys/bus/i2c/devices/{bus}-*/name")
               for k in ("tps", "pmic")):
            print(f"bus={bus}: güç yönetim çipi var, atlandı")
            continue
        for adres in range(0x40, 0x50):
            try:
                fd = os.open(yol, os.O_RDWR)
                fcntl.ioctl(fd, I2C_SLAVE, adres)
                os.write(fd, bytes([REG_CONFIG]))
                os.read(fd, 2)
                print(f"bulundu: bus={bus} adres=0x{adres:02x}")
            except OSError:
                pass
            finally:
                os.close(fd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tara", action="store_true")
    p.add_argument("--sinif")
    p.add_argument("--sure", type=float, default=30.0)
    p.add_argument("--bit", type=int, default=12, choices=SADC)
    p.add_argument("--fs", type=int, default=0, help="0: dönüşüm hızına eşit")
    p.add_argument("--pga", type=int, default=160, choices=PGA, help="160 mV = 0.1 ohm ile ±1.6 A (çözünürlük PGAdan bağımsız: 0.1 mA)")
    p.add_argument("--sont", type=float, default=0.1, help="şönt direnci (ohm), modüllerde genelde 0.1")
    p.add_argument("--bus", type=int, help="--tara ile bulunan ve sensör takılıyken görünen veriyolu")
    p.add_argument("--adres", type=lambda s: int(s, 0), default=0x40)
    p.add_argument("--cikti", type=Path)
    a = p.parse_args()
    if a.tara:
        return tara()
    if a.bus is None or a.sinif is None or a.cikti is None:
        p.error("--bus, --sinif ve --cikti gerekli")
    fs = a.fs or int(1e6 / DONUSUM_US[a.bit])
    fd = ina219_ac(a.bus, a.adres, a.bit, a.pga)
    try:
        akim, gercek_fs = topla(fd, a.sure, fs, a.sont)
    finally:
        os.close(fd)
    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    with open(a.cikti, "w", encoding="utf-8") as f:
        f.write(f"# fs={gercek_fs}\nakim_a\n")
        np.savetxt(f, akim, fmt="%.6f")
    tam = 0.4 * a.pga / 40 * 0.1 / a.sont
    print(f"{a.sinif}: {len(akim)} örnek, fs={gercek_fs} Hz (hedef {fs}), "
          f"ort={akim.mean()*1000:.1f} mA, RMS={np.sqrt((akim**2).mean())*1000:.1f} mA -> {a.cikti}")
    if np.abs(akim).max() > 0.95 * tam:
        print(f"UYARI: ölçek sınırına yakın (±{tam:.2f} A); --pga değerini artırın.")
    if abs(akim.mean()) < 0.005:
        print("UYARI: ortalama akım 5 mA'nın altında, motor dönmüyor olabilir; bu kaydı eğitimde kullanmayın.")
    if gercek_fs < 0.9 * fs:
        print("UYARI: hedef hıza ulaşılamadı; --bit artırın ya da okuma döngüsünü C'ye taşıyın.")


if __name__ == "__main__":
    main()
