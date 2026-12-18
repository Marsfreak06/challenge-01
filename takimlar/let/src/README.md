# src/

Kart üzerinde çalışan kod. Çıkarımın tamamı T3-GEM-O1 üzerinde, internetsiz yapılır.

| Dosya | Görev |
|---|---|
| `onisleme.py` | Eğitimde ve çıkarımda ORTAK ön işleme: CSV okuma, pencereleme (8192 örnek, adım 1024), sabit ölçekleme |
| `degerlendir.py` | `test-seti/` ile değerlendirme, `sonuc.json` yazar (makro F1, gecikme, FPS); `model/tidl_artifacts/` varsa TIDL'i kullanır |
| `canli.py` | Gerçek zamanlı uygulama: INA219'dan okur, sınıflandırır, terminal + web paneli (`:8080`); `--dosya` ile donanımsız oynatma. Akım 5 mA altındaysa sınıflandırmaz, "Motor duruyor" der (model yalnız dönen motorla eğitildi) |
| `veri_topla.py` | INA219'dan etiketli kayıt alma; `--tara` ile sensörü bulur. PMIC veriyoluna ve doğrulanmamış cihaza yazmayı reddeder |
| `sistem_raporu.py` | Kart, hızlandırıcı, I2C cihazları, INA219 anlık okuma, düzenek ve model bilgisini tek ekranda gösterir (yalnız okur) |
