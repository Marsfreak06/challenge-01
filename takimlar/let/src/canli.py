"""Canlı kestirimci bakım: INA219'dan sürekli akım okur, T3-GEM-O1 üzerinde gerçek zamanlı sınıflandırır,
sonucu terminale ve tarayıcıdaki panele (http://<kart-ip>:8080) yazar. İnternet gerekmez.

  sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --bus 1'
  python3 src/canli.py --dosya test-seti/kayitlar/dengesizlik/oturum1.csv   # donanımsız tekrar oynatma

Karar mantığı: son 3 tahminin olasılık ortalaması (gürültüye karşı yumuşatma). En yüksek olasılık
--guven eşiğinin altındaysa "belirsiz" denir: eğitimde görülmemiş bir durum olabilir.
"""
import argparse
import collections
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from degerlendir import oturum_ac  # noqa: E402
from onisleme import ADIM, FS, PENCERE, kayit_oku, model_girdisi  # noqa: E402

ETIKET = {"saglikli": "Sağlıklı", "dengesizlik": "Dengesizlik", "asiri_yuk": "Aşırı yük", "motor_duruyor": "Motor duruyor", "baglanti_sorunu": "Bağlantı kesiliyor"}
DURMA_MA = 5.0   # son 0.5 s ortalama akım bunun altındaysa motor dönmüyor: model sınıflandırma yapmaz
durum = {"sinif": "-", "olasiliklar": {}, "gecikme_ms": 0.0, "akim_ma": 0.0, "dalga": [],
         "hizlandirici": "", "kaynak": "", "fs": FS, "alarm": False, "zaman": 0.0, "sayac": 0}
kilit = threading.Lock()


class Halka:
    def __init__(self, n):
        self.v = np.zeros(n, np.float32); self.i = 0; self.dolu = 0; self.n = n

    def ekle(self, x):
        self.v[self.i] = x; self.i = (self.i + 1) % self.n; self.dolu = min(self.dolu + 1, self.n)

    def son(self):
        return np.concatenate([self.v[self.i:], self.v[:self.i]])


def ina219_kaynak(bus, adres, dur):
    from veri_topla import DONUSUM_US, ina219_ac
    fd = ina219_ac(bus, adres, 12, 160)
    periyot = DONUSUM_US[12] * 1e-6
    sonraki = time.perf_counter()
    try:
        while not dur.is_set():
            b = os.read(fd, 2)
            yield int.from_bytes(b, "big", signed=True) * 10e-6 / 0.1
            sonraki += periyot
            while time.perf_counter() < sonraki:
                pass
    finally:
        os.close(fd)


def dosya_kaynak(yol, dur):
    x, fs = kayit_oku(Path(yol))
    while not dur.is_set():
        t0 = time.perf_counter()
        for i, v in enumerate(x):
            if dur.is_set():
                return
            yield float(v)
            if i % 256 == 0:                       # gerçek zamanlı hızda oynat
                bekle = t0 + (i + 1) / fs - time.perf_counter()
                if bekle > 0:
                    time.sleep(bekle)


def calis(kaynak, sess, siniflar, guven):
    giris = sess.get_inputs()[0].name
    halka = Halka(PENCERE)
    gecmis = collections.deque(maxlen=3)
    yeni = 0
    for v in kaynak:
        halka.ekle(v); yeni += 1
        if halka.dolu < PENCERE or yeni < ADIM:
            continue
        yeni = 0
        w = halka.son()
        t = time.perf_counter()
        c = sess.run(None, {giris: model_girdisi(w[None])})[0].reshape(-1)
        gecikme = (time.perf_counter() - t) * 1000
        e = np.exp(c - c.max()); gecmis.append(e / e.sum())
        p = np.mean(gecmis, axis=0)
        k = int(p.argmax())
        sinif = siniflar[k] if p[k] >= guven else "belirsiz"
        if abs(w[-ADIM:].mean()) * 1000 < DURMA_MA:   # model yalnız dönen motorda eğitildi
            sinif = "motor_duruyor"; gecmis.clear(); p = np.zeros(len(siniflar))
        elif np.mean(np.abs(w) * 1000 < 1.0) > 0.03:   # pencerede akımın sıfıra düştüğü anlar var
            sinif = "baglanti_sorunu"   # gevşek temas / güç kesintisi: mekanik arıza sınıfı verilmez
        with kilit:
            durum.update(sinif=sinif, olasiliklar={s: round(float(q), 3) for s, q in zip(siniflar, p)},
                         gecikme_ms=round(gecikme, 2), akim_ma=round(float(w.mean() * 1000), 2),
                         dalga=[round(float(a * 1000), 2) for a in w[-1880::4]],   # son ~1 s
                         alarm=sinif not in ("saglikli", "belirsiz", "motor_duruyor", "baglanti_sorunu"), zaman=time.time(),
                         sayac=durum["sayac"] + 1)
        print(f"{time.strftime('%H:%M:%S')}  {ETIKET.get(sinif, sinif):12s} "
              + "  ".join(f"{s}={q:.2f}" for s, q in zip(siniflar, p))
              + f"  akım={w.mean() * 1000:5.1f} mA  çıkarım={gecikme:.2f} ms", flush=True)


SAYFA = """<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><title>Motor Kestirimci Bakım</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#0f1419;color:#e6e6e6}
main{max-width:900px;margin:auto;padding:24px}
h1{font-size:20px;font-weight:600;margin:0 0 4px} .alt{color:#8b98a5;font-size:13px;margin-bottom:20px}
#durum{font-size:44px;font-weight:700;padding:22px;border-radius:12px;text-align:center;margin-bottom:18px;transition:background .3s}
.saglikli{background:#14532d}.ariza{background:#7f1d1d}.belirsiz{background:#78350f}.yok{background:#1f2937}
.satir{display:flex;align-items:center;gap:12px;margin:8px 0}.ad{width:120px}
.cubuk{flex:1;height:22px;background:#1f2937;border-radius:6px;overflow:hidden}.dolgu{height:100%;background:#3b82f6;transition:width .3s}
.deger{width:56px;text-align:right;font-variant-numeric:tabular-nums}
canvas{width:100%;height:180px;background:#111827;border-radius:12px;margin-top:18px}
.bilgi{display:flex;gap:24px;color:#8b98a5;font-size:13px;margin-top:12px;font-variant-numeric:tabular-nums}
</style></head><body><main>
<h1>Motor Kestirimci Bakım · T3 Gemstone O1</h1>
<div class="alt">INA219 akım sensörü · WDCNN · çıkarım tamamen kart üzerinde, internetsiz</div>
<div id="durum" class="yok">Bekleniyor…</div><div id="olas"></div>
<canvas id="c" width="900" height="180"></canvas>
<div class="bilgi"><span id="akim"></span><span id="gec"></span><span id="hiz"></span></div>
</main><script>
const AD={saglikli:"Sağlıklı",dengesizlik:"Dengesizlik",asiri_yuk:"Aşırı yük",belirsiz:"Belirsiz",motor_duruyor:"Motor duruyor",baglanti_sorunu:"Bağlantı kesiliyor"};
async function yenile(){try{const d=await (await fetch("/durum")).json();
 const e=document.getElementById("durum");e.textContent=AD[d.sinif]||d.sinif;
 e.className=d.sinif==="saglikli"?"saglikli":d.sinif==="belirsiz"?"belirsiz":(d.sinif==="-"||d.sinif==="motor_duruyor")?"yok":d.sinif==="baglanti_sorunu"?"belirsiz":"ariza";
 document.getElementById("olas").innerHTML=Object.entries(d.olasiliklar).map(([k,v])=>
  `<div class="satir"><span class="ad">${AD[k]||k}</span><div class="cubuk"><div class="dolgu" style="width:${v*100}%"></div></div><span class="deger">${(v*100).toFixed(0)}%</span></div>`).join("");
 document.getElementById("akim").textContent=`Ortalama akım: ${d.akim_ma} mA`;
 document.getElementById("gec").textContent=`Çıkarım: ${d.gecikme_ms} ms`;
 document.getElementById("hiz").textContent=`${d.kaynak}  ·  Çalışma birimi: ${d.hizlandirici}`;
 const c=document.getElementById("c"),g=c.getContext("2d"),w=d.dalga;g.clearRect(0,0,c.width,c.height);
 if(w.length){const mn=Math.min(...w),mx=Math.max(...w),r=(mx-mn)||1;g.strokeStyle="#60a5fa";g.lineWidth=1.5;g.beginPath();
  w.forEach((v,i)=>{const x=i/(w.length-1)*c.width,y=c.height-8-(v-mn)/r*(c.height-16);i?g.lineTo(x,y):g.moveTo(x,y)});g.stroke();
  g.fillStyle="#8b98a5";g.font="12px system-ui";g.fillText(`akım (mA), son ~1 s · ${mn.toFixed(1)}–${mx.toFixed(1)}`,10,16);}
}catch(_){}}
setInterval(yenile,400);yenile();
</script></body></html>"""


class Isleyici(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/durum"):
            with kilit:
                govde = json.dumps(durum, ensure_ascii=False).encode()
            tur = "application/json; charset=utf-8"
        else:
            govde, tur = SAYFA.encode(), "text/html; charset=utf-8"
        self.send_response(200); self.send_header("Content-Type", tur)
        self.send_header("Content-Length", str(len(govde))); self.end_headers(); self.wfile.write(govde)

    def log_message(self, *a):
        pass


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--bus", type=int, help="INA219 I2C veriyolu (O1 40 pin başlık: 1)")
    a.add_argument("--adres", type=lambda s: int(s, 0), default=0x40)
    a.add_argument("--dosya", help="donanım yerine CSV kaydını gerçek zamanlı oynat")
    a.add_argument("--model", type=Path, default=KOK / "model")
    a.add_argument("--siniflar", type=Path, default=KOK / "test-seti" / "siniflar.txt")
    a.add_argument("--guven", type=float, default=0.6)
    a.add_argument("--port", type=int, default=8080)
    args = a.parse_args()
    if not args.dosya and args.bus is None:
        a.error("--bus ya da --dosya gerekli")

    siniflar = args.siniflar.read_text(encoding="utf-8").split()
    sess = oturum_ac(args.model)
    durum["hizlandirici"] = "C7x/MMA (TIDL)" if "TIDLExecutionProvider" in sess.get_providers() else "CPU"
    sunucu = ThreadingHTTPServer(("0.0.0.0", args.port), Isleyici)
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    print(f"Panel: http://<kart-ip>:{args.port}  ·  çalışma birimi: {durum['hizlandirici']}", flush=True)
    dur = threading.Event()
    durum["kaynak"] = f"KAYIT OYNATMA (canlı değil): {Path(args.dosya).name}" if args.dosya else f"CANLI: INA219 /dev/i2c-{args.bus}"
    kaynak = dosya_kaynak(args.dosya, dur) if args.dosya else ina219_kaynak(args.bus, args.adres, dur)
    try:
        calis(kaynak, sess, siniflar, args.guven)
    except KeyboardInterrupt:
        pass
    finally:
        dur.set(); sunucu.shutdown()


if __name__ == "__main__":
    main()
