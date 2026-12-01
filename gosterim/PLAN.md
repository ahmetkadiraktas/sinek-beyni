# Gösterim (şov) planı

Kural (Kadir, 2026-11-01): Gösterim deneyden ayrıdır. Görselleştirme için deneyin doğruluğuna zarar verecek hiçbir değişiklik yapılmaz.

## Ayrımı nasıl koruyoruz
- Gösterim kodu yalnız `gosterim/` klasöründe. Deney dosyalarına (`devre.py`, `koku.py`, `gercek_devre.py`, `kollar.py`, `simulasyon.py`, `deney_*.py`, `veri/`, `sonuclar/`) dokunmaz; onları yalnız okur ve çağırır.
- Gösterim hiçbir zaman `veri/` ya da `sonuclar/` içine yazmaz. Kendi ürettiği her şey `gosterim/onbellek/` altında.
- Model tarayıcıda yeniden yazılmaz. Öğrenme ve kararlar Python'da, deneydeki fonksiyonlarla hesaplanır; tarayıcı yalnız çizer.
- **Bekçi testi** (`tests/test_deney_bekcisi.py`): kayıtlı deney sonuçlarını (birkaç tohumla) sabit değerlerle karşılaştırır. Gösterimdeki her aşamadan önce ve sonra çalışır; bir sayı değişirse durulur.

## Mimari
- `gosterim/sunucu.py`: yalnız 127.0.0.1'de çalışan küçük yerel sunucu (Python standart kütüphanesi, yeni bağımlılık yok).
  - `/api/yapi?kol=gercek|bizim`: nöron konumları (3D), gruplar, seyreltilmiş bağlantılar.
  - `/api/akis?kol=..&bas=..&adet=..`: eğitim/test akışından adımlar (aktif KC'ler, 56 koku, karar, yaklaş/kaç, etiket, o adımdaki bağlantı gücü). Hepsi deney fonksiyonlarıyla önceden hesaplanır, bellekte tutulur.
  - `/api/galeri`: sineğin eğitimde görmediği 200 test fotoğrafı.
  - `/api/dene`: seçilen test fotoğrafı ya da yüklenen fotoğraf için iki kolun kararı ve animasyon verisi.
  - `/foto/...`: yalnız veri setindeki fotoğraflar (izinli klasörler).
- `gosterim/web/`: `index.html` + Three.js (CDN). Fareyle döndürme/yakınlaştırma, parlama (bloom), akan atımlar.

## Aşamalar (her biri bitince Kadir'e gösterilir)
0. **Ayrım ve bekçi** (~30 dk): `gosterim/` klasörü, bekçi testi. pygame görünümü `gosterim/eski/`ye taşınır (silinmez).
1. **Sunucu** (~1-1,5 saat): yukarıdaki uçlar ve testleri. Sunucunun verdiği kararlar `kollar.karar` ile birebir karşılaştırılır.
2. **3D sinek yapısı** (~2 saat): FlyWire "Marked Neuron Coordinates" (5 MB, indirme onayı gerekli) ile nöronlar gerçek konumlarında. KC bulutu, anten lobu, MBON'lar, PAM/PPL1, APL. Aktif nöronlar parlar, atımlar bağlantılar boyunca akar, dopamin lob bölmelerinde bulut olur.
   - İsteğe bağlı sonra: "Synapse Coordinates" (317 MB) ile nöronların gerçek şekli (dendrit calyx'te, akson loblarda).
3. **Bizim yapı + geçiş** (~1 saat): düzenli katmanlar (koku düzlemi, KC 3D ızgarası, 2 çıkış nöronu). Tek butonla iki yapı arasında nöronlar akarak yer değiştirir.
4. **Klasik görünüm sekmesi** (~1 saat): eski simülasyondaki paneller (fotoğraf, CLIP, 56 kanal, KC ızgarası, MBON, başarı eğrisi) aynı veriden.
5. **Kendin test et** (~1 saat): 200 test fotoğrafından galeri; tıklayınca fotoğraf 3D beyinde akar, büyük kart: KEDİ / KÖPEK, güven, doğru cevap, iki kolun kararı. Kendi fotoğrafını sürükle-bırak.

Toplam tahmin: 6-7 saat, 2 oturum.

## Doğrulama
- Her aşamada: bekçi testi + yeni testler.
- Görsel kontrol: sayfa Chrome'da açılıp ekran görüntüsüyle bakılır.
- Söylenmesi gereken: atımlar aktiviteden türetilir (görsel); öğrenme, bağlantı gücü ve kararlar modelden.

## Durum (2026-11-01)
- 0-5 aşamaları bitti. Açmak: `.venv/bin/python -m gosterim.sunucu`, sonra http://127.0.0.1:8765
- 3D sinek: FlyWire hücre gövdesi konumları (`coordinates.csv.gz`); KC gövdeleri ~20 µm öbek, lob şekli yok.
- `synapse_coordinates.csv.gz` (317 MB) eski kimlik sürümünde (Temmuz 2025 öncesi): v783 KC'lerinin yalnız 9'u eşleşiyor, lob şekli için kullanılamadı. `gosterim/kc_sekli.py` hazır; güncel "Raw Synapse Table" (2,7 GB) ile çalıştırılabilir (Kadir'in kararı bekleniyor).
- Bekçi testi her aşamada geçti.

## Sürüm 2 (2026-11-01, Kadir'in istekleri)
- 7 görev: kedi/köpek, zor mod, 4 ırk çifti, **reels kapaktan izlenme** (MicroLens; gösterimde 2.500 videoluk dengeli alt küme).
- 4 kol: sinek / bizim + **evrimli** sürümleri (`gosterim/evrimli.py`; ırk çiftlerinde o çifti görmeden evrimleşen 6e tarifi, reels'te 8b tarifi; bizim yapının glomerül tercihleri kaydedilmediği için eşit, yaklaşık).
- **CLIP makinesi** (`web/makine.js`): fotoğraf huniye girer, çarklar döner, gerçek 512 CLIP sayısı kare kare dökülür, 56 koku çubuğuna süzülür. Her denemenin ilk aşaması.
- **Doğru/yanlış rengi:** rozet, fotoğraf çerçevesi, ekran kenarı parlaması, sonuç kartı (yeşil / kırmızı); klasik görünümde de.
- **Yeni tasarım:** başlık şeridi, 5 adımlı aşama göstergesi, cam paneller, ikonlu kontrol çubuğu, büyük başarı göstergesi, sonuç kartında dört kolun kararı.
- `?an=0.15` ile sayfa o anda durur (gösterim / ekran görüntüsü için).
