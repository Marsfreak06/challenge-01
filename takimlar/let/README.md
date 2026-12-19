# Motor Akımından Kestirimci Bakım (MCSA + WDCNN)

Redüktörlü bir DC motorun akımını INA219 sensörüyle ölçüp T3 Gemstone O1 üzerinde gerçek zamanlı olarak **sağlıklı / dengesizlik / aşırı yük** durumlarını sınıflandıran, motora dokunmadan (yalnız besleme hattından) çalışan bir kestirimci bakım sistemi.

## Problem ve kullanım senaryosu

Fabrikalardaki elektrik motorlarında arızalar çoğunlukla aniden ortaya çıkmaz; dengesizlik, aşırı yük gibi sorunlar motorun çektiği akımın dalga biçiminde önceden iz bırakır. **Motor Akım İmza Analizi (MCSA)**, bu izleri yalnızca besleme hattındaki akımdan okur: motorun üzerine sensör takmak gerekmez, motor durdurulmadan izlenir (yarı-girişimsiz: akım sensörü besleme hattına seri bağlanır).

Çıkarımın kartta (uçta) yapılmasının gerekçesi:
- **Gecikme:** arıza uyarısı motorun yanında, buluta gidip gelmeden ~0.5 saniyede üretilir.
- **Bağlantı bağımsızlığı:** fabrika sahasında internet her zaman yoktur; sistem tamamen internetsiz çalışır.
- **Veri hacmi:** saniyede ~1900 örneklik ham akım verisini sürekli buluta göndermek yerine yalnız sonuç üretilir.
- **Maliyet:** tek bir kart ve ucuz bir akım sensörü, motor başına uygulanabilir bir çözümdür.

## Donanım düzeneği

| Parça | Model / değer | Bağlantı |
|---|---|---|
| Akım sensörü | INA219 modülü (0.1 Ω şönt, 12 bit ADC) | I2C, 40 pinli başlık: VCC→pin 1 (3.3V), GND→pin 6, SDA→pin 3, SCL→pin 5 (`/dev/i2c-1`, adres 0x40) |
| Motor | 5V mikro redüktörlü DC motor (çıkış ~100 dev/dk) | Pil (+) → INA219 VIN+ → VIN− → motor → pil (−) |
| Güç | 3.7V 300 mAh LiPo (yalnız motor için) | Pil (−) kartın GND'sine bağlı (ortak toprak) |

Ölçüm ayarları: yalnız-şönt sürekli mod, 12 bit (532 µs dönüşüm) → **1879 Hz** örnekleme, ±1.6 A aralık, 0.1 mA çözünürlük. Bu hız, motor mili (~108 Hz) ve fırça-kolektör dalgalanmasını (~650 Hz, 6 × mil frekansı) Nyquist sınırının (940 Hz) altında kayıpsız yakalar.

> Güvenlik: kod, kart üzerindeki güç yönetim çipinin (TPS65219) bulunduğu I2C veriyoluna yazmayı ve INA219 olduğu doğrulanmamış bir cihaza yazmayı reddeder (`src/veri_topla.py`).

![Düzenek](docs/duzenek.jpg)

*Soldan sağa: redüktörlü DC motor, 3.7V LiPo pil, INA219 modülü (yeşil klemens: VIN+/VIN−, akım bu iki uç arasındaki şönt dirençten ölçülür) ve T3 Gemstone O1. INA219, kartın 40 pinli başlığına I2C, besleme ve GND kablolarıyla bağlıdır.*

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek Python ya da sistem paketi gerekmez (numpy ve onnxruntime referans ortamda hazır).
# requirements.txt ve apt.txt bilerek boştur.

# Canlı uygulama (INA219 bağlıyken); panel: http://<kart-ip>:8080
sudo bash -c 'source /opt/t3-edgeai-env && python3 takimlar/let/src/canli.py --bus 1'

# Sistem raporu: kart, hızlandırıcı, sensörler, düzenek, model (yalnız okur)
sudo bash -c 'source /opt/t3-edgeai-env && python3 takimlar/let/src/sistem_raporu.py --bus 1'

# Donanımsız deneme: bir kaydı gerçek zamanlı oynatır
python3 takimlar/let/src/canli.py --dosya takimlar/let/test-seti/kayitlar/dengesizlik/oturum1.csv

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim let
```

Kendi verinizi toplamak ve modeli yeniden eğitmek için (takım klasöründen):

```bash
sudo python3 src/veri_topla.py --tara                                   # INA219'u bul
sudo python3 src/veri_topla.py --bus 1 --sinif saglikli --sure 20 --cikti veri/saglikli/o1_kayit_001.csv
python3 training/egit.py --veri veri --cikti model                     # PC'de (PyTorch)
python3 training/taban.py --egitim veri --test test-seti --siniflar test-seti/siniflar.txt   # klasik karşılaştırma
```

## Model

- **Mimari:** WDCNN — Zhang, Peng, Li, Chen, Zhang (2017), *A New Deep Learning Model for Fault Diagnosis with Good Anti-Noise and Domain Adaptation Ability on Raw Vibration Signals*, Sensors 17(2):425. Ham 1B sinyalde çalışan, ilk katmanı geniş çekirdekli (64, adım 16) 5 evrişim bloklu küçük bir CNN; arıza teşhisi literatüründe yaygın bir referans modeldir. Uyarlamalar: 1B evrişimler TIDL uyumu için 2B (1×K) evrişim olarak yazıldı; giriş **8192 örnek (~4.4 s)** — redüktör çıkış milinin (~1.7 Hz) yaklaşık 7 turunu kapsar. İlk katman **çok fazlı (polyphase) eşdeğer biçimde** uygulandı (aşağıda *Hızlandırıcıya derleme*). 130 bin parametre.
- **Model biçimi:** ONNX (opset 13, ara katman boyutları kayıtlı), giriş `giris` [1, 16, 1, 515]: 8192 örneğin 16 faza ayrılmış ve ilk evrişim için sıfır dolgusu eklenmiş hâli (`src/onisleme.py: model_girdisi`); çıkış `cikis` [1, 3].
- **Model dosyaları:** `model/model.onnx` (0.5 MB) ve TIDL derleme çıktısı `model/tidl_artifacts/` (repo içinde). Eğitim raporu: `model/egitim_raporu.json`.
- **Görev türü:** zaman serisi sınıflandırma (3 sınıf).
- **Başarım metriği ve gerekçesi:** **makro F1**, kayıt düzeyinde (her kaydın pencere olasılıkları ortalanır). Kestirimci bakımda bir arıza sınıfını kaçırmak, sağlıklı sınıfı iyi bilmekle telafi edilemez; makro F1 her sınıfa eşit ağırlık verir ve sınıf dengesizliğinden etkilenmez. Doğruluk ek metrik olarak raporlanır.
- **Eğitim verisi:** Bu yarışma için kendi düzeneğimizde toplandı. 2 ayrı oturum (oturumlar arasında arıza düzenekleri söküp yeniden kuruldu, sınıf sırası ters çevrildi, pil seviyesi farklı); sınıf başına 9 kayıt × 20 s eğitim+doğrulama için. Etiketleme: her kayıt, kayıt sırasında fiziksel olarak oluşturulan duruma göre etiketlendi — *dengesizlik*: çıkış miline takılı parçanın kenarına ağırlık; *aşırı yük*: çıkış milinin hafifçe frenlenmesi (1. oturum ağır ~19.5 mA, 2. oturum hafif ~15.6 mA; sağlıklı ~13 mA). Motor kalkışını ya da duran motoru içeren kayıtlar ayıklandı. Veri seti paylaşılmamaktadır; kişisel veri içermez.
- **Test verisi:** `test-seti/` — 6 kayıt (3 sınıf × 2 oturum), her biri 20 s, toplam 174 pencere. Seçim kuralı önceden sabit: her sınıfın her oturumdaki **son** kaydı. Bu kayıtlar eğitimde, doğrulamada ve TIDL kalibrasyonunda hiç kullanılmadı. Sınırlama: test kayıtları eğitimle aynı iki oturumdan ayrılmıştır, ayrı bir oturumdan değil; oturumlar arası genelleme ayrıca aşağıda raporlanmıştır.
  Biçim: `siniflar.txt` (model çıkış sırası) ve `kayitlar/<sinif>/*.csv`; CSV'nin ilk satırı `# fs=<Hz>`, ikinci satırı başlık `akim_a`, sonraki her satır bir akım örneği (amper).
- **Eğitim süreci:** PyTorch (CPU), 40 epok, Adam (1e-3, kosinüs azalım), 64'lük grup, sabit tohum 42. Doğrulama ayrımı **pencere değil kayıt düzeyinde** (aynı kaydın parçalarının hem eğitimde hem doğrulamada olması sonucu şişirir). Artırma: ±%10 kazanç, ±1 mA DC kayması, küçük gürültü. Ön işleme sabit ölçekli (z-skor değil): ortalama akım seviyesi aşırı yükün en güçlü göstergesidir. Betikler: `training/egit.py`, `training/taban.py`.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools **11_00_00_00** (kartın C7x yazılımı ve t3-gem-o1-edgeai 11.0 ile aynı sürüm), x86 Ubuntu (WSL) üzerinde `training/derle.py`; 8 bit nicemleme, yalnız eğitim kayıtlarından 32 kalibrasyon penceresi. Karşılaştığımız dört engel ve çözümü: (1) ONNX'te ara katman boyutları yoktu → hiçbir katman C7x'e atanmıyordu; dışa aktarımdan sonra `onnx.shape_inference` eklendi. (2) WDCNN'in ilk katmanı (çekirdek 64, adım 16) TIDL'de desteklenmiyor (yatay/dikey adımlar eşit olmalı) → giriş 16 faza ayrıldı, ilk katman **16 kanallı, çekirdek 4, adım 1** evrişim olarak yazıldı; matematiksel olarak birebir eşdeğer (aynı ağırlıklarla en büyük fark 6×10⁻⁸). (3) Daha yeni araç sürümüyle (11_00_08_00) derlenen model kartta açılmadı (C7x'te düğüm oluşturma hatası); TI'nin karttaki hazır modelinin 11_00_00_00 ile derlendiğini görüp aynı sürüme geçtik. (4) Model kartta çalıştı ama doğruluk çöktü (makro F1 0.17; 16 bitte 0.56). Neden: PyTorch, ilk evrişimin asimetrik sıfır dolgusunu ONNX'e 16 düğümlük bir hesap zinciriyle aktarıyor ve TIDL bunu yanlış uyguluyordu. Dolguyu modelden çıkarıp ön işlemeye taşıdık (CPU çıktısı birebir aynı, fark 0.0); 8 bitte doğruluk tam geri geldi.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Derleyici raporuna göre **19 katmanın 19'u C7x/MMA'da (tek alt grafik), CPU'da 0 katman**. CPU'da yalnız ön işleme (ölçekleme, faz ayrıştırma, dolgu), softmax ve karar mantığı çalışır. `src/degerlendir.py` ve `src/canli.py` hızlandırıcıyı varsayılan olarak kullanır; TIDL açılamazsa otomatik olarak CPU'ya geçer (`LET_TIDL=0` ile CPU zorlanabilir).
- **Hazır model kullanıldıysa:** Önceden eğitilmiş ağırlık kullanılmadı; yalnız WDCNN mimarisi (yayınlanmış makale) temel alındı, model sıfırdan eğitildi.

## Sonuçlar
`olcum/calistir.py` ile kartta, internetsiz ortamda (`test-seti/`, 6 kayıt / 174 pencere; gecikme = tek pencerelik çıkarım):

| | C7x/MMA (TIDL, 8 bit) — varsayılan | Yalnız CPU (4× A53, float32) |
|---|---|---|
| Makro F1 | **1.00** | 1.00 |
| Doğruluk | **1.00** | 1.00 |
| FPS (pencere/s) | **746** | 598 |
| Gecikme ortalama / p95 (ms) | **1.34 / 1.46** | 1.67 / 1.95 |

8 bit nicemleme test setinde doğruluk kaybı yaratmadı. Çıkarım hızlanırken CPU çekirdekleri sensör okuma ve web paneli için boş kalır. Ölçülen sürenin önemli bir kısmı Python ve veri aktarımı yükü; model bu kadar küçük olduğu için hızlandırıcının asıl kazancı, ağır modellerde ve aynı anda birden fazla motor izlenirken ortaya çıkar.

Test seti küçük olduğu için daha zorlu iki değerlendirme de yaptık. **Oturumlar arası genelleme** (bir oturumla eğit, hiç görülmemiş diğer oturumda test et; kayıt düzeyi makro F1) ve klasik yöntemle karşılaştırma. WDCNN satırları 5 farklı rastgele tohumla eğitimin ortalama ± standart sapmasıdır (klasik yöntem deterministiktir):

| Veri bölmesi | WDCNN | FFT bant enerjisi + lojistik regresyon |
|---|---|---|
| 1. oturum → 2. oturum (18 kayıt) | 0.39 ± 0.11 | **0.664** |
| 2. oturum → 1. oturum (15 kayıt) | 0.78 ± 0.00 | **1.000** |
| Nihai test seti (6 kayıt) | 1.000 | 1.000 |
| Doğrulama (eğitim içi, 6 kayıt) | 0.92 | – |

Yorum:
- **Tek oturumla eğitildiğinde oturumlar arası genellemede klasik yöntem daha iyi.** Ana neden veri kapsamı: 1. oturumdaki aşırı yük ağır (~19.5 mA), 2. oturumdaki hafif (~15.6 mA); tek oturumla eğitilen model diğer yük seviyesini hiç görmüyor. Klasik yöntemin açık "ortalama akım" özniteliği bu kaymayı daha kolay tolere ediyor; WDCNN ise tohuma da duyarlı (aynı mimaride tek bir tohumla 0.94, beş tohum ortalamasıyla 0.39 ölçtük — bu yüzden tek koşu sonucu raporlamıyoruz). Nihai model iki oturumla, yani iki yük seviyesiyle eğitildi. Gerçek genellemeyi ölçmek için bir sonraki adım üçüncü, bağımsız bir oturumdur.
- **Geliştirme sırasında yakaladığımız hata:** İlk 4 sınıflı modelimiz tek oturum içinde 0.99 makro F1 veriyordu, ama oturumlar arası testte 0.12'ye düştü. Spektrum analizi, *periyodik sürtünme* sınıfının 2. oturum kayıtlarının sağlıklıdan ayırt edilemediğini gösterdi (kâğıt şerit motora etki etmemişti); bu sınıf çıkarıldı. Bu deneyim, değerlendirmeyi kayıt ve oturum düzeyinde yapmamızın nedenidir.
- Doğrulamadaki tek karışıklık: dengesizlik pencerelerinin bir kısmının aşırı yük sanılması (12/58 pencere).


## Demo videosu

**▶ https://www.youtube.com/watch?v=EFga_6Wh4gE** (liste dışı, 33 sn)

- Tek çekim, kesintisiz ve kurgusuz. Yalnızca seslendirme ve altyazı sonradan eklendi; görüntü değiştirilmedi.
- Ekrandaki akım INA219 sensöründen canlı gelir (panelde kaynak `CANLI: INA219` yazar); test seti kayıtları kullanılmaz.
- Model kartın C7x hızlandırıcısında (TIDL) çalışır; tüm hesaplama kartın içinde yapılır.
- Akış: motor sağlıklı → mil elle sıkılarak zorlanır → panel **Aşırı yük** gösterir → mil bırakılınca kısa bir geçişten sonra tekrar **Sağlıklı**.
- Model son ~4,4 sn'lik pencereye baktığı için sınıflar arasında geçerken panelde kısa süre ara durumlar (Dengesizlik/Belirsiz) görünür; bunu videoda da açıkça söylüyoruz. Dengesizlik sınıfı bu videoda ayrıca gösterilmemiştir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic, Claude Code): kart kurulumu, veri toplama ve değerlendirme kodu, eğitim betikleri, veri analizi ve bu README'nin taslağı. Düzenek kurulumu, veri toplama sırasında arıza durumlarının fiziksel olarak oluşturulması ve kararlar takım tarafından yapılmıştır.

## Takım ve lisans

- **Takım:** LET
- **Takım Kaptanı:** Marsfreak06
- **Üyeler:** Marsfreak06, ankaralii, Metekaganisikli
- **Danışman:** Yok (takımda lise öğrencisi olmayan üyeler bulunduğu için zorunlu değildir)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - WDCNN mimarisi: Zhang vd. (2017), Sensors 17(2):425, açık erişim (CC BY 4.0). Yalnız mimari kullanıldı, ağırlık kullanılmadı.
  - NumPy (BSD-3-Clause), ONNX Runtime / onnxruntime-tidl (MIT), PyTorch (BSD-3-Clause, yalnız eğitimde), TI edgeai-tidl-tools (TI lisansı, yalnız derlemede).
  - Harici veri seti kullanılmadı.
