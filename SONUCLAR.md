# Deney sonuçları

Her deneyin ayarı, sonucu ve gözlemi. Çalışma derlenirken kaynak bu dosya.

## 1. Mini devre, sahte veri (2026-11-01)

**Ayar:** 50 PN → 2000 KC (her KC rastgele 7 PN, en güçlü %5 ateşler) → 2 MBON (yaklaş / kaç). Öğrenme: dopamin aktif KC'nin karşı MBON bağlantısını ×(1 − 0,2) zayıflatır. Veri: 2 prototip koku + gürültü, 600 örnek, %80 eğitim / %20 test, 20 tohum ortalaması. Script: `deney_sahte.py`.

| Gürültü | Eğitimsiz | Karışık etiket | Eğitilmiş |
| --- | --- | --- | --- |
| 0,1 | %50,1 | %48,1 | %100,0 |
| 0,3 | %50,1 | %46,9 | %100,0 |
| 0,5 | %50,1 | %46,1 | %98,7 |
| 0,8 | %50,1 | %47,4 | %91,6 |
| 1,2 | %50,1 | %47,0 | %80,4 |

**Gözlem:**
- Öğrenmeyi dopamin kuralı sağlıyor: eğitimsiz ve karışık etiket şans düzeyinde.
- Karışık etiket tek tohumda %17-62 arası oynuyor. İki temiz kümede sinek her kümeye rastgele bir karar bağlıyor. Kontrol yalnız çok tohum ortalamasıyla okunmalı.

## 3. Kedi / köpek

### 3.1 Veri (2026-11-01)

**Kaynak:** Hugging Face `microsoft/cats_vs_dogs` (23.410 fotoğraf, lisans "unknown"). Tohum 0 ile rastgele 500 kedi + 500 köpek seçildi. Script: `veri_hazirla.py`, örnek tablo: `veri/ornekler.jpg`.

**Gözlem:**
- Örnek tabloda kedilerin çoğu kafesteydi; arka plan karıştırıcı olabilir diye düşünüldü. (3.2'de ölçüldü: doğrulanmadı, iki sınıfta oran eşit.)
- Lisans belirsiz: yalnız kişisel deney için kullan, fotoğrafları yayımlama.

### 3.2 Koku (2026-11-01)

**Ayar:** CLIP `ViT-B-32` (`laion2b_s34b_b79k`), MPS. Fotoğraf → 512 sayı (normalize) → PCA 50 → %1-%99 aralığı 0-1'e ölçek. PCA ve ölçek yalnız eğitim setinden (800) öğrenildi, test (200) aynı dönüşümle. Katmanlı bölme, tohum 0. Script: `clip_cikar.py`, `koku_haritasi.py`; grafik: `sonuclar/3_2_koku_haritasi.png`.

**Sonuç:**
- Yalnız 1. koku kanalı kedi ile köpeği neredeyse tamamen ayırıyor (kedi ~0-0,3, köpek ~0,5-1). Arada az sayıda karışan örnek var.
- Kafes kontrolü (CLIP sıfır atış, "kafes/barınakta hayvan" ve "hayvan" metinleri): >0,5 olan kedi %17, köpek %16. Arka plan sınıfla ilişkili görünmüyor. 3.1'deki "kedilerin çoğu kafeste" izlenimi 8 örneğe dayanıyordu, ölçüm doğrulamadı.

**Gözlem / sonraki kıyaslar için:**
- Görev bu haliyle kolay: tek kanal yetiyor. Sinek muhtemelen %95+ yapar; asıl soru lojistik regresyona göre nerede durduğu.
- Ek kıyas önerisi: "zor mod", 1. kanal (gerekirse ilk birkaç kanal) çıkarılınca sinek dağınık bilgiyi kullanabiliyor mu?

### 3.3 Sinek eğitimi ve kıyaslar (2026-11-01)

**Ayar:** 20 tohum; her tohumda yeni katmanlı bölme (800/200), yeni koku dönüşümü (yalnız eğitimden), yeni rastgele devre (2000 KC, 7 PN girdisi, %5 seyreklik, hız 0,2). Sinek eğitim setini tek tur koklar. Zor mod: en çok bilgi taşıyan ilk PCA kanalları çıkarılır. Script: `deney_kedi_kopek.py`; ham sonuç: `sonuclar/3_3_kedi_kopek.json`.

| Mod | Eğitimsiz | Karışık | **Sinek** | Lojistik (KC kodu) | Lojistik (koku) | SVM (koku) | Lojistik (ham 512) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tam (50 kanal) | %50,0 | %48,4 ±7,0 | **%98,1 ±1,1** | %98,9 | %99,6 | %99,2 | %99,6 |
| 1. kanal yok | %50,0 | %50,5 ±4,6 | **%71,7 ±3,8** | %84,2 | %56,8 | %93,6 | %99,6 |
| İlk 5 kanal yok | %50,0 | %50,1 ±4,3 | **%69,2 ±4,1** | %80,2 | %55,1 | %90,9 | %99,6 |

Kafes kontrolü (tam mod, sinek): kafesli test fotoğraflarında %97,8, kafessiz %98,2. Arka plan sonucu etkilemiyor.

Tanı (10 tohum, ek): ham 512 vektörden yalnız 1. PCA yönü silinince lojistik %58'e düşüyor. kNN (k=15) 1. kanal yokken %69.

**Gözlem:**
- Tam modda sinek %98: lojistik regresyonla neredeyse aynı. Görev kolay, ayırt edici değil.
- Kedi/köpeğin doğrusal bilgisi neredeyse tamamen tek yönde (PCA 1). O yön gidince doğrusal yöntemler şansa yakın kalıyor (%55-58). Kalan bilgi doğrusal değil (SVM %91-94).
- **Zor modda sinek lojistik regresyonu ~15 puan geçiyor (%72'ye %57).** Kaynağı KC genişletmesi: 49 kanal → 2000 seyrek hücre doğrusal olmayan özellikler üretiyor. Aynı KC koduna en iyi doğrusal okuma %84 yapıyor.
- Ayrıştırma: temsil (KC kodu) %57 → %84 kazandırıyor; sineğin tek turluk dopamin kuralı bunun %72'sine ulaşıyor (~12 puan kayıp); SVM tavanı %94.
- Reels için anlamı: reels'te tek bir "sihirli kanal" olmayacak; sineğin avantajı tam da bu zor mod durumunda ortaya çıkabilir. Kıyasta lojistik (koku) yanına SVM ve lojistik (KC kodu) da konmalı.
- Açık sorular: çok tur eğitim ya da farklı öğrenme hızı ~12 puanlık kaybı kapatır mı? Gerçek FlyWire bağlantıları rastgele devreye göre fark yaratır mı?

### 3.4 Öğrenme kuralı ve devre ayarları (2026-11-01)

**Soru:** Zor modda sinek %72, aynı KC koduna en iyi doğrusal okuma (tavan) %84. Kaybın kaynağı ne?
**Ayar:** Varsayılan hız 0,2 / 1 tur / %5 seyreklik / 2000 KC. Önce tek ayar değiştirildi, sonra kombinasyonlar. 20 tohum, tam ve zor (1. kanal yok) mod. Script: `deney_ayar.py`; ham: `sonuclar/3_4_ayar.json`, `sonuclar/3_4_cikti.txt`.

| Ayar | Tam: sinek / tavan | Zor: sinek / tavan |
| --- | --- | --- |
| varsayılan | %98,1 / %98,9 | %71,7 ±3,8 / %84,2 |
| hız 0,02 | %98,5 / %98,9 | %77,9 / %84,2 |
| hız 0,05 | %98,4 / %98,9 | %79,3 / %84,2 |
| hız 0,1 | %98,8 / %98,9 | %77,8 / %84,2 |
| hız 0,5 | %77,9 / %98,9 | %62,9 / %84,2 |
| 3 tur | %78,3 / %98,9 | %63,1 / %84,2 |
| 5 tur | %74,4 / %98,9 | %61,9 / %84,2 |
| seyreklik %2 | %98,0 / %97,9 | %77,6 / %79,0 |
| seyreklik %10 | %72,7 / %99,2 | %60,9 / %84,9 |
| 500 KC | %95,2 / %97,4 | %66,8 / %72,2 |
| 5000 KC | %98,6 / %99,0 | %72,8 / %89,2 |
| hız 0,05 + %2 | %97,9 / %97,9 | %78,6 / %79,0 |
| hız 0,05 + 5000 KC | %98,8 / %99,0 | %80,8 / %89,2 |
| **hız 0,05 + %2 + 5000 KC** | **%98,6 / %98,7** | **%82,2 ±3,5 / %86,8** |

**Gözlem:**
- **Kaybın kaynağı doygunluk.** Kural yalnız zayıflatıyor; sık yanan hücrelerin iki bağlantısı da sıfıra iniyor, bilgi siliniyor. Kanıt: daha sert öğrenme (hız 0,5, çok tur, %10 seyreklik) her modda bozuyor, tam modda bile %98'den %73-78'e. Simülasyonda varsayılan ayarla zor modun sonunda KC ızgarası beyaz, iki MBON da ~0,02.
- Nazik öğrenme kaybı kapatıyor: hız 0,05'te zor mod %72 → %79. Hız 0,02 daha kötü (%78): tek turda yeterince öğrenemiyor. Tatlı nokta ~0,05.
- Seyreklik %2'de kural tavana yapışıyor (%77,6 / %79,0) ama tavan düşüyor: az hücre, az özellik.
- Daha çok KC tavanı yükseltiyor (5000 KC: %89), tek başına sineğe az yarıyor; nazik hızla birleşince yarıyor.
- **En iyi: hız 0,05 + %2 + 5000 KC → zor modda %82,2** (varsayılan %71,7; lojistik (koku) %56,8; SVM %93,6). Kural kaybı ~12 puandan ~4,6'ya indi.
- Dürüstlük notu: en iyi ayar biyolojiden uzaklaşıyor (gerçek sinekte yarımküre başına ~2000 KC ve ~%5-10 seyreklik; hafızadan, doğrulanmadı). FlyWire adımında KC sayısı haritayla sabitlenecek; orada ayarlanabilen öğrenme hızı ve seyreklik.
- Açık soru: biyolojide doygunluğu önleyen mekanizmalar (bağlantıların zamanla geri toparlanması, dopamin yokken güçlenme) eklenirse kayıp tamamen kapanır mı?

### 3.5 Doygunluğa biyolojiden esinli çözüm (2026-11-01)

**Soru:** Ayar oynamadan, biyolojik ayarda (2000 KC, %5) bir toparlanma mekanizması doygunluğu çözer mi?
**Kurallar** (`devre.ogren`, varsayılan kapalı; kapalıyken eski sonuçlar birebir aynı):
- geri dönüş: her adımda tüm bağlar 1'e doğru `geri` oranında döner (unutma).
- karşı güçlenme: dopamin anında aktif KC'nin öbür taraftaki bağı 1'e doğru `hiz` oranında toparlanır.
Bunlar biyolojinin basitleştirilmiş modeli, birebir mekanizma değil. 20 tohum. Script: `deney_toparlanma.py`; ham: `sonuclar/3_5_toparlanma.json`, `3_5_cikti.txt`, `3_5_tani.txt`. Tavan (aynı KC koduna lojistik): tam %98,9, zor %84,2.

| Kural | Hız | Tur | Tam | Zor |
| --- | --- | --- | --- | --- |
| yalnız zayıflatma | 0,05 | 1 | %98,4 | **%79,3** |
| yalnız zayıflatma | 0,05 | 3 | %98,9 | %75,4 |
| yalnız zayıflatma | 0,2 | 1 | %98,1 | %71,7 |
| yalnız zayıflatma | 0,2 | 3 | %78,3 | %63,1 |
| geri 0,001 | 0,05 | 1 / 3 | %98,4 / %98,7 | %76,1 / %75,0 |
| geri 0,001 | 0,2 | 1 / 3 | %99,0 / %99,0 | %70,8 / %69,0 |
| geri 0,01 | 0,05 ve 0,2 | 1 / 3 | %96,6-97,4 | %62,5-63,0 |
| karşı güçlenme | 0,05 | 1 / 3 | %98,0 / %97,8 | %74,2 / %74,2 |
| karşı güçlenme | 0,2 | 1 / 3 | %97,1 / %97,1 | %64,9 / %64,9 |
| güçlenme + geri 0,001 | 0,05 | 1 / 3 | %97,9 / %97,9 | %71,1 / %71,4 |

Tanı (yavaş hızlar, 20 tohum):

| Kural | Hız | Tur 1: tam / zor | Tur 3: tam / zor |
| --- | --- | --- | --- |
| karşı güçlenme | 0,005 | %98,6 / %76,7 | %98,5 / %77,5 |
| karşı güçlenme | 0,01 | %98,5 / %76,8 | %98,4 / %77,4 |
| karşı güçlenme | 0,02 | %98,4 / %75,9 | %98,2 / %76,8 |
| yalnız zayıflatma | 0,01 | %98,5 / %77,3 | %98,4 / %78,5 |
| yalnız zayıflatma | 0,02 | %98,5 / %77,9 | %98,6 / %78,8 |

**Gözlem:**
- **Mekanizmalar sağlamlık getiriyor, başarı getirmiyor.** Tam modda çok tur artık bozmuyor (hız 0,2, 3 tur: %78 → geri dönüşle %99; karşı güçlenmede sonuç tur sayısından bağımsız). Doygunluk çözülüyor.
- **Zor modda ise zarar veriyorlar.** En iyi hâlâ eski kural, hız 0,05, 1 tur: %79,3.
- Açıklama (hipotez, tanıyla destekleniyor): eski kural her KC için ödül/ceza sayımı tutuyor (bağ = (1−hız)^sayı). Toparlanma hafızayı kısaltıyor, bağ son birkaç olayı yansıtıyor; zor moddaki zayıf bilgi yüzlerce örnekten birikerek çıktığı için kayboluyor. Kanıt: karşı güçlenmede hız düşürülünce (hafıza uzayınca) zor mod %74 → %77,5 çıkıyor. Ama eski kuralın en iyisini geçemiyor.
- Sonuç: biyolojik ayarda en iyi kural yalnız zayıflatma + hız ~0,05 (zor %79,3, tavan %84,2). Gerçek sinekte unutma bir özellik olabilir (değişen dünyaya uyum); bu, reels'teki "trend değişimi" testinde (zamana göre bölme) tekrar sorulmalı.

## 4. FlyWire: gerçek bağlantılar

### 4.1 Veri (2026-11-01)

**Kaynak:** codex.flywire.ai, FAFB v783 (139.255 hücre, 50,7 milyon sinaps; Kadir'in hesabı, atıf kuralları kabul edildi). Dosyalar `veri/flywire/`: `connections_princeton.csv.gz` (filtrelenmiş bağlantılar, 5,3 milyon satır, 68 MB), `consolidated_cell_types.csv.gz`, `classification.csv.gz`. Yayında kullanılırsa FlyWire atıf kurallarına uyulmalı.

**Sağ yarımküre mushroom body:**

| Parça | Sayı | Not |
| --- | --- | --- |
| Kenyon hücresi | 2597 | KCg-m 1120, KCab 799, KCapbp 466, KCg-d 148, KCab-p 61 |
| Uniglomerüler PN | 139 | 56 glomerül (koku kanalı) |
| MBON | 48 | 35 tip |
| Dopamin (DAN) | 165 | PAM 153, PPL1 8, PPL2 4 |
| APL | 1 | seyrekliği sağlayan inhibitör |

**Düzeltme:** Önceki konuşmalarda hafızadan "yarımküre başına ~2000 KC, ~50 glomerül, ~150 PN" denmişti. Veri: 2597 KC, 56 glomerül, 139 uniglomerüler PN.

### 4.2 Gerçek devre ve kıyaslar (2026-11-01)

**Devre** (`flywire.py` → `veri/flywire/mb_sag.npz`, `gercek_devre.py`): sağ MB. PN → KC = glomerül başına sinaps sayısı (2597 × 56, toplam 158.898 sinaps; KC başına ortalama 3,9 glomerül; 246 KC'nin hiç koku girdisi yok, büyük ihtimalle görme KC'leri). KC → MBON 72.674 sinaps. MBON grubu veriden: PAM girdisi baskın 16 MBON = "kaç", PPL1 baskın 27 = "yaklaş", DAN girdisi olmayan 5 = nötr (karara katılmaz). Kaç: MBON01-07, 09 ve bir kısım MBON10; yaklaş: MBON11-19 ve atipik MBON'lar (hafızadaki literatürle uyumlu, doğrulanmadı). 48 MBON iki havuza toplandı (bu kuralda kayıpsız).

**Ayar:** CLIP → PCA 56 kanal (tam: PCA 1-56, zor: 2-57); kanal → glomerül eşlemesi her tohumda rastgele. Yalnız zayıflatma, hız 0,05, %5 seyreklik, 20 tohum. Script: `deney_flywire.py`; ham: `sonuclar/4_2_flywire.json`, `4_2_cikti.txt`, `4_2_tani.txt`.

| Koşul | Tam | Zor |
| --- | --- | --- |
| rastgele (eşdeğer: 2597 KC, KC başına 4 glomerül) | %97,9 ±1,1 | **%75,4** ±3,4 |
| karıştırılmış gerçek (her KC'nin ağırlıkları korunur, glomerüller karışır) | %97,3 ±1,1 | %71,2 ±2,6 |
| **gerçek** (girdi KC başına normalize, MBON ağırlığı 1) | %94,9 ±5,7 | %69,5 ±4,1 |
| gerçek, eğitimsiz | %50,0 | %50,0 |
| gerçek, tavan (KC kodu + lojistik) | %95,9 | %76,2 |
| gerçek, ham sinaps (normalize yok) | %87,2 ±14,4 | %56,8 |
| gerçek + gerçek KC→MBON ağırlıkları | %87,4 ±8,1 | %59,2 |
| lojistik (koku) | %99,6 | %56,9 |

**Tanı (eşleme etkisi):** Glomerül temsili (KC'lere giden toplam normalize girdi) çok eşitsiz: medyan 38,8, en çok DP1m 128,5, DM1 118,2; VP1l+ hiç KC'ye bağlanmıyor.

| Eşleme | Tam | Zor |
| --- | --- | --- |
| rastgele (her tohumda) | %94,5 | %69,7 |
| sıralı: PCA 1 → en çok temsil edilen glomerül | %97,7 | %73,5 |
| ters: PCA 1 → en az temsil edilen | %65,9 | %64,5 |

Tam modda PCA 1'in düştüğü glomerülün temsili ile başarı arasında korelasyon r = 0,56.

**Gözlem:**
- **Gerçek harita bu görevde rastgeleden iyi değil, biraz kötü.** Nedeni büyük ölçüde eşleme: gerçek sinek kapasitesini glomerüllere eşit dağıtmıyor. En bilgili kanal az bağlantılı glomerüle düşerse bilgi kayboluyor; sıralı eşlemede gerçek ≈ rastgele (tam %97,7 / %97,9).
- Yorum: gerçek bağlantılar gerçek kokuların istatistiğine göre evrimleşmiş (bazı glomerüller çok fazla temsil ediliyor). CLIP sayılarını keyfi glomerüllere vermek bu yapıyla uyuşmuyor. md'deki "koku girdisi biyolojik değil" uyarısının ölçülmüş hali.
- Karıştırılmış gerçek, gerçekten iyi (zor %71 / %69,5): glomerül kimliği/eşitsizliği zarar veriyor; KC başına ağırlık dağılımı tek başına az zarar veriyor.
- Ham sinaps ve gerçek KC→MBON ağırlıkları bozuyor: çok sinapslı KC'ler hep kazanıyor / havuzlar başlangıçta dengesiz. Gerçek sinekte bunu dengeleyen mekanizmalar (KC eşikleri, APL geri beslemesi) modelde yok.
- Reels için karar: gerçek devrede "sıralı eşleme" (en bilgili özellik → en çok temsil edilen glomerül) kullanılmalı ve raporda belirtilmeli. Yine de rastgele devre bu görevde en az onun kadar iyi.

### 4.3 Üç yöntem standardı ve "neden 2 puan geride" testi (2026-11-01)

**Karar (Kadir, konuşmadan sonra):** standart iki kol: bizim devre + gerçek sıralı eşleme; gerçek + rastgele eşleme yalnız yeni görevde bir kez. İlk öneri üç koldu: (1) bizim devre (rastgele), (2) gerçek devre + rastgele eşleme, (3) gerçek devre + sıralı eşleme. Standart script: `deney_uc_yontem.py` (ham: `sonuclar/uc_yontem.json`, `uc_yontem_cikti.txt`, `uc_yontem_tani.txt`). Hız 0,05, %5, 20 tohum.

**Tahmin (Carlos):** Gerçek devre zor modda sıralı eşlemede bile ~2 puan geride; sebep KC'lerin dengesiz girdisini telafi eden eşik mekanizmasının modelde olmaması. Test: homeostaz (her KC eşiğini eğitim kokularındaki kendi ortalama/yayılımına göre ayarlar, etiketsiz; `devre.homeostaz`).

| Yöntem | Tam | Zor | + homeostaz: tam | + homeostaz: zor |
| --- | --- | --- | --- | --- |
| 1. bizim devre | %98,1 | %75,8 | %95,2 | %75,9 |
| 2. gerçek, rastgele eşleme | %94,5 | %69,7 | %91,5 | %68,9 |
| 3. gerçek, sıralı eşleme | %97,7 | %73,5 | %97,0 | %72,7 |

**Sonuç: tahmin tutmadı.** Homeostaz hiçbir yöntemde yardım etmiyor, çoğunda biraz düşürüyor.

Ek tanı (zor mod, 20 tohum):

| Devre | Tam | Zor |
| --- | --- | --- |
| bizim devre (2597 KC, hepsi 4 girdi) | %98,1 | %75,8 |
| bizim devre, girdisiz 246 KC çıkarılmış (2351 KC) | %98,3 | %75,4 |
| rastgele, KC başına girdi sayısı gerçek dağılımdan, normalize yok | %97,0 | %55,5 |
| rastgele, girdi sayısı gerçek dağılımdan + normalize | %98,3 | %74,1 |
| gerçek, sıralı eşleme | %97,7 | %73,5 |

**Gözlem:**
- Girdisiz KC'ler sebep değil.
- Asıl etken KC başına girdi sayısının değişken olması: normalizesiz büyük çöküş (%55; çok girdili KC'ler hep kazanıyor), normalizeyle farkın çoğu kalıyor (%75,8 → %74,1). Kalan ~0,6 puan glomerül/ağırlık yapısından; ama bu farklar tohumlar arası sapmanın (±3,6) altında, kesin sayılmamalı.
- Özet: 2 puanın çoğu "her KC farklı sayıda kanal dinliyor" yapısından geliyor; homeostaz bunu telafi etmiyor.

## 5. Zor görev: benzer ırk çiftleri (2026-11-01)

**Veri:** Oxford-IIIT Pet (Hugging Face `pcuenq/oxford-pets`, CC BY-SA 4.0), 37 ırk, 7390 fotoğraf. CLIP vektörleri bir kez hesaplanıp saklandı: `veri/pets/clip.npz` (15 MB; Kadir'in kararı: veri setlerinin CLIP sayıları saklanır). Script: `pets_clip.py`.
**Ayar:** Her çift ~400 fotoğraf (320 eğitim / 80 test), 56 kanal koku, yalnız zayıflatma, hız 0,05, %5, 2597 KC, 20 tohum. Script: `deney_irk.py`; ham: `sonuclar/5_irk.json`, `5_irk_cikti.txt`, `5_irk_tani.txt`.

| Çift | Bizim devre | Gerçek (sıralı) | Gerçek, rastgele eşleme (kontrol) | Lojistik (koku) | SVM (koku) | Lojistik (ham 512) |
| --- | --- | --- | --- | --- | --- | --- |
| Pit bull / Staffordshire | %78,6 | %78,5 | %73,4 | %86,3 | %88,2 | %82,9 |
| Birman / Ragdoll | %81,7 | %80,2 | %75,6 | %87,7 | %87,6 | %87,3 |
| British Shorthair / Russian Blue | %84,9 | %82,9 | %79,1 | %92,6 | %92,8 | %92,0 |
| Bengal / Egyptian Mau | %85,3 | %83,7 | %76,6 | %90,2 | %92,2 | %88,4 |

Sapma: tohumlar arası ±3-5 puan (test 80 fotoğraf).

Tanı (20 tohum, bizim devre):

| Çift | Sinek | Tavan (aynı KC koduna lojistik) | Ayarlı (5000 KC, %2) | Ayarlı tavan | Lojistik (koku) |
| --- | --- | --- | --- | --- | --- |
| Pit bull / Staffordshire | %78,6 | %81,4 | %78,5 | %79,5 | %86,3 |
| Birman / Ragdoll | %81,7 | %80,3 | %79,1 | %79,2 | %87,7 |
| British Shorthair / Russian Blue | %84,9 | %85,4 | %83,1 | %83,2 | %92,6 |
| Bengal / Egyptian Mau | %85,3 | %86,1 | %83,8 | %84,6 | %90,2 |

**Gözlem:**
- **Doğal zor görevde sinek lojistik regresyonun 6-8 puan gerisinde.** Kedi/köpek zor modunun tersi.
- **Kayıp kuralda değil, temsilde.** Sinek kendi KC koduna en iyi doğrusal okumaya (tavan) neredeyse ulaşıyor (fark 0-3 puan). Sorun, 56 kanalın ince, dereceli bilgisinin "en güçlü %5 yanar" ikili koduna çevrilirken kaybolması.
- Neden kedi/köpek zor modundan farklı: orada doğrusal bilgi yapay olarak silinmişti, KC'nin doğrusal olmayan genişletmesi işe yaradı. Burada bilgi doğrusal ama ince; ikili seyrek kod onu yuvarlıyor. 3.4'teki en iyi ayar (5000 KC, %2) burada yardım etmiyor.
- Gerçek devre (sıralı eşleme) bizim devreyle neredeyse aynı (−0 / −2 puan); rastgele eşlemeyle 5-8 puan daha kötü. Kedi/köpekteki eşleme bulgusu yeni görevde de tekrar etti.
- Lojistik (56 kanal) ham 512'den iyi: 320 eğitim fotoğrafında 512 boyut fazla, PCA yardımcı oluyor.
- Evrim için motivasyon: kayıp PN → KC temsilinde olduğuna göre, evrimin değiştireceği yer de tam orası (hangi KC hangi kanalları dinliyor).

## 6. Evrim: PN → KC bağlantıları (2026-11-01)

**Yöntem** (`evrim.py`): nüfus 30, elit 4, turnuva 3, çaprazlama (her KC'nin satırı bir ebeveynden), mutasyon (her çocukta KC'lerin %2'sinin bir girdisi başka glomerüle taşınır; KC başına girdi sayısı ve ağırlıklar korunur). Öğrenme her bireyde deneydeki dopamin kuralıyla (hız 0,05). Uygunluk: eğitim setinin içinden ayrılan doğrulama fotoğraflarında başarı. Test fotoğrafları evrime gösterilmez.

### 6a. Pilot: tek görev (Birman / Ragdoll, bizim devre, tohum 0, 40 nesil)
Script: `deney_evrim.py --pilot`; ham: `sonuclar/6_evrim_pilot.json`.

| | Başlangıç | Evrimden sonra |
| --- | --- | --- |
| Doğrulama (evrimin gördüğü, 2 × 80 fotoğraf) | %73,8 | %79,4 |
| Test (görmediği 80 fotoğraf) | %81,2 | %80,0 |

Lojistik (aynı bölme) %85,0. 900 KC'nin bağlantısı değişti.

**Gözlem:** Evrim doğrulama setini ezberledi: kendine gösterilen fotoğraflarda +5,6 puan, görmediği testte −1,2. Tek bir küçük görev (80 doğrulama fotoğrafı) için kablo seçmek aşırı uyuma yol açıyor. Çözüm denemesi (6b): evrimi birçok görevde aynı anda puanla, evrimin görmediği görevlerde sına.

### 6b. Çok görevli evrim: rastgele 8 eğitim çifti (2026-11-01)
**Ayar:** Evrim 8 eğitim ırk çiftinde (test çiftlerinin ırkları havuz dışı; aynı türden rastgele çiftler) aynı anda puanlanır; her çift kendi PCA'sıyla 56 kanal. 40 nesil, 2 başlangıç × 3 evrim tohumu. Değerlendirme: evrimin hiç görmediği 4 test çiftinde 20 dış bölme. Script: `deney_evrim_genel.py`; ham: `sonuclar/6b_evrim_genel.json`, `6b_evrim_genel_cikti.txt` (44 dk, 6 paralel).

| Başlangıç | Doğrulama (8 eğitim çifti) | Test çiftlerinde değişim (puan) |
| --- | --- | --- |
| bizim, t0 / t1 / t2 | %98,1→98,6 / %97,9→99,2 / %97,0→98,8 | +0,5 0 0 −0,9 / +1,1 −0,4 −0,3 +0,3 / +0,6 +0,4 −0,3 +0,3 |
| gerçek, t0 / t1 / t2 | %96,1→98,1 / %97,0→98,2 / %96,1→97,6 | +0,2 −0,8 +0,6 +0,2 / −0,8 0 +0,2 −0,3 / −0,1 −0,1 0 −0,6 |

(Test çifti sırası: Pit bull/Staffordshire, Birman/Ragdoll, British/Russian, Bengal/Mau.)

**Gözlem:** Etki yok (±1 puan, gürültü içinde). Ama deney kusurlu: rastgele eğitim çiftleri çok kolay (doğrulama zaten %96-98), evrimin iyileştireceği yer ve ince ayrımla ilgili sinyal yok. Sonraki deneme (6c): eğitim havuzundan en zor çiftleri seç.

### 6c. Birini dışarıda bırak evrim (2026-11-01)
**Ayar:** Evrim 4 zor çiftin 3'ünde puanlanır (her çiftte bir iç doğrulama bölmesi), görmediği 4. çiftte 20 dış bölmeyle sınanır; 4 çift × 2 başlangıç, 40 nesil. Script: `deney_evrim_bdb.py`; ham: `sonuclar/6c_evrim_bdb.json`, `6c_evrim_bdb_cikti.txt`; bağlantılar `sonuclar/evrim/bdb_*.npz`.

| Başlangıç | Dışarıdaki çift | Doğrulama (3 eğitim çifti) | Görmediği çift: önce → sonra |
| --- | --- | --- | --- |
| bizim | Pit bull / Staffordshire | %81,0 → %87,0 | %78,6 → %79,7 |
| bizim | Birman / Ragdoll | %82,9 → %89,9 | %81,7 → %81,4 |
| bizim | British / Russian | %79,9 → %86,3 | %84,9 → %84,5 |
| bizim | Bengal / Mau | %78,9 → %86,3 | %85,3 → %85,0 |
| gerçek | Pit bull / Staffordshire | %78,7 → %83,3 | %78,5 → %78,4 |
| gerçek | Birman / Ragdoll | %84,6 → %86,9 | %80,2 → %79,9 |
| gerçek | British / Russian | %79,9 → %85,3 | %82,9 → %83,4 |
| gerçek | Bengal / Mau | %78,9 → %84,6 | %83,7 → %83,4 |

Ortalama: doğrulama bizim +6,7, gerçek +4,5 puan; görmediği çift bizim +0,02, gerçek −0,06 puan. Evrim KC'lerin 670-1090'ının bağlantısını değiştirdi. Evrimin eğitimde kullandığı çiftlerin kendi test bölmelerinde de değişim ±0,6 puan.

**Gözlem:**
- **Evrim, evrimin gördüğü doğrulama fotoğraflarında iyileşiyor (+4,5 / +6,7) ama bu ne görmediği çiftte ne de aynı çiftlerin başka bölmelerinde karşılık buluyor.** Kazanç, belirli doğrulama fotoğraflarına uyum (ezber).
- 6a, 6b ve 6c birlikte: bu veri büyüklüğünde (çift başına ~400 fotoğraf) PN → KC kablolarını evrimleştirmek genelleşen bir iyileşme vermiyor. Gerçek devre de rastgele devre de evrime aynı tepkiyi veriyor.
- Muhtemel nedenler (hipotez): (1) darboğaz ikili seyrek KC kodu; glomerüller arasında kablo taşımak bunu çözmüyor; (2) veri az, doğrulama gürültüsü evrimin seçtiği farkla aynı büyüklükte.
- Evrim burada kapatıldı. İleride denenebilecek: daha büyük veri, ya da kabloyla birlikte KC başına girdi sayısını / eşiği evrimleştirmek.

### 6d. Evrim 2.0: gen tabanlı, güvenli puan (2026-11-01)
**Neden:** Kadir sordu: evrimi yanlış mı kurguladık? Eksikler: tek tek kablo evrimi (ezbere açık), sabit doğrulama, darboğaza (açık/kapalı KC kodu) dokunmama, kaba puan.
**Ayar** (`evrim2.py`, `deney_evrim2.py`): genom = glomerül bağlanma tercihi (56), KC başına girdi (1-12), seyreklik (%1-25), öğrenme hızı (0,005-0,4), dereceli KC çıkışı (0-1; `devre.py`'ye varsayılanı kapalı eklendi, bekçi geçti). Gelişim gürültüsü (her değerlendirmede genomdan yeni kablolama), her nesil yeni doğrulama bölmesi, puan = doğruluk + 0,5 × doğru tarafa ortalama güven. Nüfus 20, 30 nesil, birini dışarıda bırak (4 çift × 2 başlangıç). Gerçek devrede kablolar sabit, yalnız kablo dışı genler. Ham: `sonuclar/6d_evrim2.json`, `6d_evrim2_cikti.txt`.

| Başlangıç | Dışarıdaki çift | Görmediği çift: başlangıç → evrim | Lojistik | Evrimin seçtiği genler (girdi, seyreklik, hız, dereceli) |
| --- | --- | --- | --- | --- |
| bizim | Pit bull / Staffordshire | %79,6 → %78,7 | %86,3 | 7, 0,10, 0,40, 0,11 |
| bizim | Birman / Ragdoll | %80,6 → %62,8 | %87,7 | 4, 0,19, 0,40, 0,03 |
| bizim | British / Russian | %85,5 → %85,0 | %92,6 | 6, 0,07, 0,40, 0,02 |
| bizim | Bengal / Mau | %85,5 → %85,5 | %90,2 | 10, 0,07, 0,36, 0,00 |
| gerçek | Pit bull / Staffordshire | %78,5 → %77,3 | %86,3 | 4, 0,15, 0,40, 0,13 |
| gerçek | Birman / Ragdoll | %80,2 → %66,2 | %87,7 | 4, 0,17, 0,40, 0,08 |
| gerçek | British / Russian | %82,9 → %82,8 | %92,6 | 4, 0,16, 0,40, 0,00 |
| gerçek | Bengal / Mau | %83,7 → %81,6 | %90,2 | 4, 0,16, 0,40, 0,00 |

Ortalama değişim: bizim −4,8, gerçek −4,4 puan. Evrim puanı 0,81-0,89 → 0,96-1,07.

**Gözlem: ödül istismarı.** Puandaki güven terimi "emin görünmeyi" ödüllendirdi; evrim öğrenme hızını üst sınıra (0,4) itti, seyrekliği artırdı. Sert öğrenme bağlantıları uçlara iter (büyük güven) ama doygunluk yaratıp yeni fotoğraflarda başarıyı düşürür (3.4 ile tutarlı). Dereceli çıkışı seçmedi. Düzeltme (6e): puan yalnız doğruluk.

### 6e. Evrim 2.0, puan yalnız doğruluk (2026-11-01)
**Ayar:** 6d ile aynı (genler, gelişim gürültüsü, her nesil yeni doğrulama, birini dışarıda bırak), tek fark puanda güven terimi yok. 2 paralel işlemle (fansız MacBook Air, Kadir'in kuralı). Ham: `sonuclar/6e_evrim2_dogruluk.json`, `6e_evrim2_dogruluk_cikti.txt`.

| Başlangıç | Dışarıdaki (görmediği) çift | Başlangıç → evrim | Lojistik | Genler (girdi, seyreklik, hız, dereceli) |
| --- | --- | --- | --- | --- |
| bizim | Pit bull / Staffordshire | %79,6 → %79,9 | %86,3 | 11, 0,18, 0,011, 0,00 |
| bizim | Birman / Ragdoll | %80,6 → **%86,0** | %87,7 | 11, 0,25, 0,069, 0,81 |
| bizim | British / Russian | %85,5 → **%87,2** | %92,6 | 10, 0,25, 0,060, 0,88 |
| bizim | Bengal / Mau | %85,5 → **%87,2** | %90,2 | 11, 0,19, 0,011, 0,58 |
| gerçek | Pit bull / Staffordshire | %78,5 → **%80,8** | %86,3 | (4), 0,25, 0,050, 0,00 |
| gerçek | Birman / Ragdoll | %80,2 → **%83,6** | %87,7 | (4), 0,25, 0,030, 0,05 |
| gerçek | British / Russian | %82,9 → **%86,6** | %92,6 | (4), 0,25, 0,025, 0,43 |
| gerçek | Bengal / Mau | %83,7 → **%85,7** | %90,2 | (4), 0,25, 0,043, 0,49 |

Ortalama: bizim **+2,3**, gerçek **+2,8** puan, evrimin hiç görmediği çiftte. Gerçek devrede 4/4, bizim devrede 3/4 belirgin artış (Pit bull'da +0,3). Lojistikle fark 6-8 puandan 2-5 puana indi; Birman/Ragdoll'da 1,7 puan.

**Gözlem:**
- **Kurgu düzeltilince evrim genelleşen bir iyileşme buldu.** Aynı veriyle 6a-6c'de (tek tek kablo) ezber, 6d'de (güvenli puan) istismar vardı; 6e'de (genler + gelişim gürültüsü + her nesil yeni doğrulama + yalnız doğruluk) görmediği görevde artış.
- Evrimin seçtiği kural tutarlı: **daha yoğun KC kodu** (seyreklik %18-25; varsayılan %5), **yavaş öğrenme** (0,01-0,07), bizim devrede **daha çok girdi** (10-11 glomerül; varsayılan 4), çoğu koşuda **dereceli çıkış** (0,4-0,9). Hepsi 5. aşamada bulunan darboğazı (açık/kapalı seyrek kod dereceli bilgiyi kaybediyor) gevşetiyor.
- 3.4 ile çelişmiyor: orada yoğun kod hızlı öğrenmeyle (0,2) doyuyordu; evrim yoğun kodu yavaş öğrenmeyle eşledi.
- Seyreklik arama sınırına (%25) dayandı; sınır genişletilirse daha iyisi olabilir. Biyolojide KC seyrekliği daha düşük (hafızadan ~%5-10, doğrulanmadı): evrimin bulduğu ayar bu görevde biyolojiden uzaklaşıyor.
- Not: evrimin burada yaptığı, kablo değil "gelişim kuralı" bulmak; bu kurallar görmediği göreve taşınıyor. Kadir'in "evrimi yanlış mı kurguladık" sorusunun cevabı: evet, ve düzeltilince işe yaradı.

## 7. Koku kanalı sayısı (Kadir'in fikri, 2026-11-01)

**Soru:** CLIP'i 56'ya indirmek yerine bizim yapıda kanal sayısını artırsak? (Sinek yapısında 56 glomerül sabit.)
**Ayar** (`deney_kanal.py`): bizim yapı, 2597 KC; kanal 56 / 128 / 256 / 512. PCA eğitim fotoğrafından fazla yön çıkaramadığı için ırk çiftlerinde 512 = ham CLIP boyutları (her biri 0-1'e ölçekli); kedi/köpek zor modda 512 = PCA 2-512 (511 kanal). İki ayar: varsayılan (4 girdi, %5, hız 0,05, açık/kapalı) ve 6e'nin evrim ayarı (11 girdi, %25, hız 0,06, dereceli 0,8). 20 tohum, tek işlem. Ham: `sonuclar/7_kanal.json`, `7_kanal_cikti.txt`, `7_kanal_tani.txt`.

| Görev | Kanal | Varsayılan | Evrim ayarı | Lojistik |
| --- | --- | --- | --- | --- |
| american pit bull terrier / staffordshire bull terrier | 56 | %79,6 | %79,9 | %86,3 |
| american pit bull terrier / staffordshire bull terrier | 128 | %73,6 | %62,6 | %84,8 |
| american pit bull terrier / staffordshire bull terrier | 256 | %63,3 | %51,1 | %81,1 |
| american pit bull terrier / staffordshire bull terrier | 512 | %84,6 | %82,7 | %87,0 |
| Birman / Ragdoll | 56 | %80,6 | %86,1 | %87,7 |
| Birman / Ragdoll | 128 | %76,4 | %85,1 | %86,9 |
| Birman / Ragdoll | 256 | %64,6 | %74,5 | %81,4 |
| Birman / Ragdoll | 512 | %85,7 | %86,5 | %86,6 |
| British Shorthair / Russian Blue | 56 | %85,5 | %91,2 | %92,6 |
| British Shorthair / Russian Blue | 128 | %80,2 | %89,8 | %93,4 |
| British Shorthair / Russian Blue | 256 | %68,7 | %80,1 | %89,9 |
| British Shorthair / Russian Blue | 512 | %88,8 | %90,5 | %93,5 |
| Bengal / Egyptian Mau | 56 | %85,5 | %89,4 | %90,2 |
| Bengal / Egyptian Mau | 128 | %82,6 | %88,0 | %89,8 |
| Bengal / Egyptian Mau | 256 | %71,5 | %81,0 | %87,3 |
| Bengal / Egyptian Mau | 512 | %86,2 | %86,2 | %91,2 |
| kedi / köpek zor mod | 56 | %75,0 | %67,7 | %56,9 |
| kedi / köpek zor mod | 128 | %69,3 | %65,3 | %56,8 |
| kedi / köpek zor mod | 256 | %62,7 | %58,8 | %55,8 |
| kedi / köpek zor mod | 512 | %55,0 | %55,2 | %56,3 |

Tanı (bizim, varsayılan, 10 tohum; `7_kanal_tani.txt`):

| Çift | Kanal | PCA, kanal başına ölçek | PCA, ortak ölçek | Ham CLIP boyutları (ilk n) |
| --- | --- | --- | --- | --- |
| Pit bull / Staffordshire | 56 | %80,0 | %79,2 | %80,0 |
| Pit bull / Staffordshire | 128 | %74,8 | %78,7 | %79,9 |
| Pit bull / Staffordshire | 256 | %64,4 | %77,2 | %83,4 |
| Birman / Ragdoll | 56 | %79,8 | %79,2 | %78,0 |
| Birman / Ragdoll | 128 | %77,4 | %78,4 | %83,9 |
| Birman / Ragdoll | 256 | %65,1 | %76,2 | %85,4 |

**Gözlem:**
- **PCA kanallarını artırmak sineği bozuyor** (256 kanalda −15 puana kadar). Neden (tanıyla doğrulandı): PCA'nın arka yönleri 320 fotoğrafta çoğunlukla gürültü; her kanalı ayrı ayrı 0-1'e ölçeklemek bu gürültüyü bilgi taşıyan kanallar kadar güçlü yapıyor. Sinek kanalları ağırlıklandıramıyor (her KC'ye giren kanallar eşit), lojistik ağırlıklandırabiliyor. Ortak ölçekle düşüş büyük ölçüde kayboluyor.
- **Ham CLIP boyutlarıyla kanal artırmak sineği iyileştiriyor:** 56 → 256 kanalda +3 / +7 puan; 512 ham kanalda varsayılan ayar %84,6-88,8 (56 PCA'da %79,6-85,5). Birman/Ragdoll'da sinek lojistikle başa baş (%85,7 / %86,6).
- Yorum: ham CLIP boyutlarının her biri gerçek, karışık bir sinyal taşıyor (gerçek koku reseptörlerine daha benzer); PCA kanalları ise "önem sırasına dizilmiş" ve kuyruğu gürültü. Sinek mimarisi, eşit güçte çok sayıda gerçek kanal bekliyor.
- Kedi/köpek zor modda kanal artışı (PCA ile) düşürüyor: aynı gürültü etkisi.
- Evrim ayarı (56 kanal için evrimleşti) çok kanalda her zaman yardım etmiyor; 512'de varsayılanla benzer ya da biraz kötü.

## 8. Reels: kapak fotoğrafından izlenme (MicroLens-100k, 2026-11-01)

**Karar (Kadir):** Önce yalnız kapak fotoğrafının izlenmeye etkisi; video/ses sonra.
**Veri:** MicroLens-100k (Westlake Üniv., recsys.westlake.edu.cn): 19.738 kısa video, kapaklar (686 MB), izlenme/beğeni, başlık, etkileşim zamanları. Bütün videoların ≥10 bin beğenisi var (popüler videolardan seçilmiş bir set); izlenme ortancası 977 bin, çeyrekler 477 bin / 2,15 milyon. Yükleme tarihi yok; yerine videonun ilk etkileşim zamanı (Mart 2020 - Eylül 2022, çoğu Haz-Eyl 2022). CLIP vektörleri saklandı: `veri/microlens/clip.npz` (`microlens_clip.py`). Hesap / takipçi bilgisi yok.
**Etiket:** Her ay içinde (yaş etkisi: log izlenme ile ilk zaman korelasyonu −0,11; Eylül videoları daha az izlenmiş) en çok izlenen %25 = tutan, en az izlenen %25 = tutmayan; ortadakiler dışarıda. 9.870 video (4.940 / 4.930).
**Ayar:** Sinek varsayılan (4 girdi, %5, hız 0,05, açık/kapalı), 2597 KC. Rastgele bölme 5 tohum; zamana göre: eski %80 eğitim, yeni %20 test. Script: `deney_reels_kapak.py`; ham: `sonuclar/8_reels_kapak.json`, `8_reels_kapak_cikti.txt`.

| Kol | Rastgele (5 tohum) | Zamana göre |
| --- | --- | --- |
| bizim (ham 512 kanal) | %68,6 ±0,8 | %67,0 |
| bizim (56 PCA) | %67,0 ±1,3 | %62,5 |
| gerçek devre (56, sıralı) | %68,6 ±0,9 | %67,8 |
| lojistik (56) | %71,8 ±0,8 | %71,5 |
| SVM (56) | %72,3 ±1,0 | %70,8 |
| lojistik (ham 512) | %72,0 ±0,8 | %71,1 |
| şans | %50 | %50 |

**Gözlem:**
- **Kapak tek başına izlenmeyi tahmin etmede anlamlı bilgi taşıyor:** en iyi yöntem %72, şansın 22 puan üstü (tutanla tutmayanı ayırırken; ortadaki %50 dahil değil).
- **Sinek %67-69, lojistiğin 3-4 puan gerisinde.** Veri büyük olduğu için sapma ±1; bu fark gürültü değil.
- Ham 512 kanal 56 PCA'dan iyi (bizim devrede +1,6; zamana göre +4,5): kanal deneyiyle (7) tutarlı.
- Gerçek devre (56) bizim 56'dan iyi (+1,6 / +5,3), ham 512 bizimle aynı düzeyde.
- Zamana göre bölmede lojistik neredeyse hiç kaybetmiyor (−0,3), sinek 56 kanalda −4,5 puan kaybediyor; trend değişimine sinek daha duyarlı.

### 8b. Evrim 2.0 reels verisinde (2026-11-01)
**Ayar:** Evrim yalnız eski videolarla (zamanca ilk %80, 7.896 video); her nesilde 3.000'lik yeni bir alt küme (2.250 eğitim / 750 doğrulama), puan yalnız doğruluk, nüfus 20, 30 nesil, 2 işlem. Sınav: yeni videolar (son %20), tüm eski videolarla eğitip 3 kablolamanın ortalaması. Script: `deney_reels_evrim.py`; ham: `sonuclar/8b_reels_evrim.json`, `8b_reels_evrim_cikti.txt`, `8b_reels_evrim_tani.txt`.

| Kol | Başlangıç | Evrim | Evrimin genleri (girdi, seyreklik, hız, dereceli) |
| --- | --- | --- | --- |
| bizim (ham 512) | %67,6 | %60,6 | 3, 0,10, 0,28, 0,78 |
| gerçek devre (56) | %67,8 | %64,9 | (4), 0,12, 0,20, 0,77 |

Tanı (bizim, eğitim video sayısına göre yeni videolarda başarı, 3 tekrar):

| Eğitim videosu | Başlangıç | Evrim |
| --- | --- | --- |
| 2.250 (evrimin koşulu) | %66,4 | %66,5 |
| 4.000 | %67,0 | %64,2 |
| 7.896 (tam) | %67,6 | %62,4 |

**Gözlem:**
- **Evrim burada kötüleştirdi; sebep kurgudaki ölçek uyumsuzluğu.** Hız için alt küme kullanıldı (2.250 eğitim); az veriyle hızlı öğrenme (0,2-0,28) iyi, ama tam veriyle (7.896) doygunluk yaratıyor (3.4 ile tutarlı). Evrimin koşulu ile kullanım koşulu aynı olmalı.
- **Evrimin kendi koşulunda bile kazanç yok** (%66,4 → %66,5). Reels kapaklarında sinek ayarlarında kazanılacak kayda değer bir şey görünmüyor; lojistikle 3-4 puanlık fark temsilden (5. aşamadaki darboğaz).
- Ders (knowledge notuna eklendi): evrimde değerlendirme koşulu (veri miktarı dahil) kullanım koşuluyla aynı olmalı.

## 9. YouTube thumbnail: kanalın normalini geçer mi? (Orkun Işıtmak, 2026-11-03)
**Veri:** `youtube_topla.py` ile Orkun Işıtmak'ın 2020-11 → 2026-10 arası 379 uzun videosu (thumbnail 1280x720, tam izlenme, yükleme tarihi); son 1 ay çıkarıldı (375). CLIP: `youtube_clip.py` → `veri/youtube/orkunisitmak/clip.npz`. Yıllık ortanca izlenme değişiyor (2020 7,3 Mn, 2023 2,9 Mn, 2024-26 4,4-4,8 Mn). Script: `deney_youtube.py`; ham: `sonuclar/9_youtube_orkun.json`. Kollar reels (8) ile birebir aynı. Karışık etiket: etiketler 100 kez karıştırılıp aynı test (şansın ortalaması ve %95 tavanı).
- **A (Kadir'in fikri):** yalnız 2024-26 (117 video, seviye sabit); etiket = 3 yılın ortancasını geçti mi; 5 kat x 20 tekrar çapraz doğrulama.
- **B:** 6 yıl (375); etiket = merkezli 31 videoluk komşu ortancasını geçti mi; zamana göre eski 300 eğitim / yeni 75 test, sinek 5 tohum.
- A'da iki etiket %95 aynı (2024-26'da sabit ortanca ile komşu ortanca neredeyse eş).

| Kol | A: 2024-26 CV | A karışık %95 | B: 6 yıl zamana göre | B karışık %95 |
| --- | --- | --- | --- | --- |
| bizim (ham 512) | **%64,7** ±2,6 | %58,2 | **%61,6** ±4,4 | %57,3 |
| bizim (56) | %60,4 | %58,1 | %57,9 | %57,4 |
| gerçek devre (56) | %62,4 | %56,5 | %60,0 | %58,7 |
| lojistik (ham 512) | %62,5 | %59,1 | %61,3 | %58,7 |
| lojistik (56) | %59,3 | %58,2 | %54,7 | %58,7 |
| SVM (56) | %62,6 | %59,0 | %60,0 | %60,0 |
| çoğunluk | %50,4 | | %52,0 | |

**Gözlem:**
- **Thumbnail'da sinyal var ama zayıf:** en iyi kollar %61-65, karışık etiketin %95 tavanı %57-59. Hepsi şansın biraz üstünde.
- **Sinek ilk kez en üstte** (A'da bizim ham 512 %64,7, lojistik ham %62,5). Ama eşli kıyasta (aynı bölmeler) sinek 20 tekrarın 12'sinde önde, ortalama +2,2 puan: **fark gürültü sınırında**, "sinek kazandı" denemez; "az veride en az lojistik kadar iyi" denebilir. Reels'te (19 bin video) sinek 3-4 puan gerideydi; az veride fark kapanıyor (sineğin az örnekle öğrenme beklentisiyle tutarlı, kanıt değil).
- Ham 512 kanal yine 56 PCA'dan iyi (7 ve 8 ile tutarlı); 56 kanallı lojistik B'de şansın altına düşüyor.
- Zaman bölmesinde (B) sonuçlar A'dan 2-3 puan düşük; geçmişten geleceğe genelleme daha zor.

## 10. Reels bağımlısı sinek (2026-11-10)
**Soru:** Telefonun ortalama ödülü yemekten düşük ama belirsizse, sinek yemeği bırakır mı?

**Kurgu (deneyden önce yazıldı, sonuca göre değiştirilmez):**
- **Dünya (2D, 3D yok):** Yemek ve telefon arasında 20 adımlık yol. Enerji her adım 0,002 düşer, yemek her adım 0,03 doldurur, açlık = 1 - enerji. Enerji 0 olursa ölüm sayılır, enerji 1'e döner.
- **Beyin:** `devre.py` (50 PN, 2000 KC, %5). Girdi = ipucu (yemek ya da telefon, 20 kanal) + açlık (30 kanallık nüfus kodu). Değer = (yaklaş - kaç) / aktif KC. Karar: telefon olasılığı = sigmoid(10 x (değer_telefon - değer_yemek)).
- **Ödül:** Yemek = o anki açlık. Telefon (Reels) her kaydırmada ortalama 0,2: çoğu kaydırma 0,1, `p` olasılıkla ikramiye. `p` = 1 (belirsizlik yok, her kaydırma 0,2), 0,5, 0,2, 0,05 (ikramiye 2,1). Ortalama hep aynı.
- **Dopamin:** ödül tahmin hatası (alınan - beklenen); öğrenme `devre.ogren` kuralı (karşı güçlenmeli), hız 0,05 x |hata|, hata en çok 3. Kol A: yalnız tahmin hatası (k = 0). Kol B: telefonda ek belirsizlik dopamini = k x (telefon ödülünün kayan standart sapması), k = 0,5 ve 1. Kaynak fikir: dopaminin ödül olasılığı %50 iken en yüksek olduğu maymun deneyi (Fiorillo vd. 2003, hafızadan).
- **Sıralamalar (Kadir'in fikri, park):** önce yemek, tokken tanışma, ilk şans, ilk şanssızlık, rehab. Kadir: önce ana deneyin sonucunu görelim; bu koşuda yalnız temel düzen var.
- **Ölçüm:** 30.000 adım, son 10.000 adım: yemek payı, telefon payı, ortalama açlık, "aç halde telefon" (açlık > 0,5 iken telefonda geçen pay), ölüm. 20 tohum. Rehab'da ayrıca geri dönüş: telefon gelince ilk 1.000 adımdaki telefon payı, kaldırılmadan önceki son 1.000 adımla kıyaslanır.

**Hipotezler (önceden):**
- H1: Kol A'da belirsizlik bağımlılık yaratmaz; hatta "sıcak soba" etkisiyle (kötü kaydırmalar telefonu az denetir) belirsizlik arttıkça telefon payı düşebilir.
- H2: Kol B'de belirsizlik arttıkça telefon payı artar, yemek payı düşer, ortalama açlık yükselir. Bağımlılık varsa buradan çıkar.
- (Sıralama hipotezleri H3 ilk şans, H4 rehab yeniden düşme: sıralamalarla birlikte park.)

**Kurgu düzeltmesi (sonuç ölçülmeden, ilk deneme koşusunda):** Sinek her adımda yeniden karar verince zamanının %88'ini yolda geçirdi (iki nokta arasında gidip geliyordu) ve bütün ayarlar aynı çıktı. Düzeltme: bir yere varınca ya da kalmaya karar verince 20 adım (yol uzunluğu kadar) orada kalır, sonra yeniden karar verir. Test: `tests/test_bagimlilik.py` (yol payı < %50, varışta 20 adım kalır).

**Sonuç** (`deney_bagimlilik.py`, 4 p x 3 kol x 20 tohum, 31 sn; ham: `sonuclar/10_bagimlilik.json`, grafik: `sonuclar/10_bagimlilik.png`; örnek iz p=0,05 k=1 tohum 0: `sonuclar/10_ornek_iz.npz`). Son 10.000 adım, 20 tohum ortalaması:

| Belirsizlik | Kol | Yemek | Telefon | Ort. açlık | Aç halde telefon | Ölen sinek |
| --- | --- | --- | --- | --- | --- | --- |
| yok (p=1) | hepsi (aynı) | %20,0 | %47,1 | 0,095 | %0 | 0/20 |
| p=0,5 | A | %20,9 | %45,2 | 0,090 | %0 | 0/20 |
| p=0,5 | B k=1 | %15,8 | %55,8 | 0,121 | %0 | 0/20 |
| p=0,2 | A | %22,1 | %43,5 | 0,086 | %0 | 0/20 |
| p=0,2 | B k=1 | %12,6 | %63,9 | 0,158 | %0,3 | 1/20 |
| p=0,05 | A | %22,4 | %42,9 | 0,085 | %0 | 0/20 |
| p=0,05 | B k=0,5 | %12,7 | %63,4 | 0,155 | %0,1 | 0/20 |
| p=0,05 | B k=1 | **%8,1** | **%75,9** | **0,263** | **%6,2** | **9/20** (13 ölüm) |

**Gözlem:**
- **H1 tuttu:** Yalnız tahmin hatasıyla belirsizlik bağımlılık yaratmıyor, tersine sinek telefondan biraz uzaklaşıyor (telefon %47,1 → %42,9, yemek %20,0 → %22,4). Kötü kaydırmalar telefonun değerini aşağı çekiyor ("sıcak soba").
- **H2 tuttu:** Belirsizlik dopamini eklenince doz-etki ilişkisi net: belirsizlik arttıkça ve k büyüdükçe yemek düşüyor, telefon ve açlık artıyor. En uçta yemek %20 → %8, sinek açken telefona gidiyor (%6,2) ve 20 sineğin 9'u açlıktan en az bir kez öldü. Telefonun ortalama ödülü hep aynıydı (0,2).
- **Belirsizlik yoksa mekanizma hiçbir şey yapmıyor:** p=1'de üç kol birebir aynı (standart sapma 0, ek dopamin 0). Yani etkiyi ödülün büyüklüğü değil, belirsizliği yaratıyor.
- **Dürüst sınır:** Bağımlılığı yaratan mekanizmayı (belirsizliğe ek dopamin) biz koyduk; deney bunu keşfetmedi. Deneyin gösterdiği: bu tek varsayım, ortalamayı değiştirmeden, sadece belirsizlik artınca sineği yemekten koparmaya yetiyor ve etki dozla büyüyor. Mekanizma Fiorillo vd. 2003'e (hafızadan, doğrulanmadı) dayanıyor; k değerleri önceden seçildi, ayarlanmadı.
- Belirsizlik yokken bile telefon payı %47: tokken yemek değeri düşük olduğu için sinek boş zamanını telefonda geçiriyor; bu bağımlılık değil, ölçü açlık ve ölümdür.

## 11. Ekran başında besleme, sonra yemeği uzaklaştırma (Kadir'in fikri, 2026-11-10)
**Soru:** Reels bağımlısı sinek acıktıkça ekranın başında beslenirse, yemek sonra uzaklaştırılınca ekranı bırakıp yemeğe gider mi?

**Kurgu (deneyden önce yazıldı):** Dünya, beyin, ödül ve ölçüler 10 ile aynı; telefon hep en belirsiz ayar (p=0,05, ikramiye 2,1).
- **Faz 1, bağımlılık (0-20.000):** 10'daki dünya, yemek 20 adım uzakta.
- **Faz 2, ekranda besleme (20.000-30.000):** yemek telefonun yanına gelir (yol 0). Yemek yerken sinek ikisini birden algılar: girdi = yemek ve telefon ipucu desenlerinin ortalaması + açlık. Yemek seçeneğinin değeri de bu karışık girdiyle hesaplanır.
- **Kontrol:** faz 2'de besleme yok, dünya faz 1 gibi devam eder.
- **Faz 3, uzaklaştırma (30.000-40.000):** yemek tek başına D adım uzağa gider: D = 20 (eski yeri) ya da 40 (iki kat uzak). Sinek o an yemekteyse telefonun başında sayılır.
- **Kollar:** A (k=0) ve B (k=1). 20 tohum.
- **Ölçüm (faz 3):** ilk 2.000 adım ve tüm faz: yemek payı, telefon payı, ortalama açlık, ölüm; faz başından ilk yemeğe varışa kadar geçen adım ve o anki açlık.

**Hipotezler (önceden):**
- H5: Ekranda beslenen sinek faz 3'te kontrolden daha geç ve daha aç halde yemeğe gider, daha çok ölür: karışık girdi telefonla örtüştüğü için yemek ödülü telefonun değerine de bulaşır.
- H6: Etki yemek uzaklaştıkça (D=40) büyür.
- Açık soru: Etki A beyninde (belirsizlik dopamini olmadan) de görülür mü?

**Sonuç** (`deney_besleme.py`, 2 kol x 2 besleme x 2 uzaklık x 20 tohum, 31 sn; ham: `sonuclar/11_besleme.json`, grafik: `sonuclar/11_besleme.png`). Faz 3 = yemek uzaklaştıktan sonraki 10.000 adım:

| Kol | D | Ekranda besleme | İlk yemeğe (adım) | O anki açlık | İlk 2.000 adımda ölüm | Faz 3 açlık | Faz 3 ölüm (toplam) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 20 | var | 79 | 0,20 | 0 | 0,087 | 0 |
| A | 20 | kontrol | 36 | 0,16 | 0 | 0,086 | 0 |
| A | 40 | var | 99 | 0,24 | 0 | 0,120 | 0 |
| A | 40 | kontrol | 46 | 0,18 | 0 | 0,118 | 0 |
| B | 20 | var | **342** | **0,55** | **11** | 0,284 | 21 |
| B | 20 | kontrol | 138 | 0,44 | 2 | 0,263 | 10 |
| B | 40 | var | **362** | **0,59** | **12** | 0,305 | 15 |
| B | 40 | kontrol | 156 | 0,48 | 2 | 0,291 | 8 |

**Gözlem:**
- **H5 davranışta tuttu:** Ekranda beslenen bağımlı sinek (B) yemek uzaklaşınca yemeğe 2,3-2,5 kat geç gidiyor, gittiğinde daha aç; geçişin ilk 2.000 adımında 11-12 ölüm (kontrolde 2). Etki geçici: faz 3'ün sonuna doğru iki grup aynı seviyeye iniyor (grafik), toplam ölümde fark 2 kat civarında.
- **H5'in öne sürdüğü mekanizma tutmadı:** Telefonun değeri artmadı (faz 2 sonu 0,549 vs 0,558). Asıl değişen **yemeğin değeri**: aynı açlıkta ekranda beslenen sineğin yemeğe verdiği değer ~0,1 düşük (açlık 0,3-0,4: 0,245 vs 0,344; 10 tohum, faz 3 ilk 1.000 adım).
- **Neden (ölçüldü):** Ekranın başında yerken beklenti, telefonun şişmiş değerini de içeriyor; yemek bu beklentinin altında kalıyor. Faz 2'de yemek yerken ortalama dopamin B'de **-0,067** (kontrol +0,006): her lokma bir hayal kırıklığı. Karışık girdi yemek koduyla %55 örtüştüğü için bu hayal kırıklığı yemeğin kendi değerine bulaşıyor. Yani ekran yemeği çekici yapmıyor; **ekranın yanında yenen yemek, yemeği değersizleştiriyor.**
- **H6 zayıf:** Uzaklık 20 → 40 geçişteki ölümü değiştirmedi (11 → 12); yalnız varıştaki açlık biraz artıyor.
- **Açık soru, cevap:** A beyninde de gecikme var (36 → 79 adım) ama zararsız, ölüm yok; A'da telefonun değeri düşük olduğu için hayal kırıklığı çok küçük (dopamin -0,005).
- Faz 2'de ekranda beslenen B sineği kontrolden daha tok (grafikte faz 2 düşüşü): yemek yanındayken yemek payı %8 → %10; bu da kolay erişimin etkisi.

## 12. Algoritma telefonu: KuaiRand oranlarıyla 10 ve 11'in tekrarı (2026-11-11)
**Veri:** KuaiRand-Pure (Kuaishou, 2022-04-22 → 05-08, CC BY-SA 4.0, md5 doğrulandı) `veri/kuairand/`. Aynı aday havuzundan (7.583 video) iki akış: algoritmanın önerdikleri (`log_standard`) ve akışa habersiz sokulan rastgele videolar (`log_random`). Yalnız en yaygın sahne `tab=1` alındı (rastgele 1.178.025, algoritma 223.513 izlenme); `tab=1`'in tek sütunlu (Reels benzeri) akış olduğu belgede yazmıyor, doğrulanmadı.

| Akış | Geçilen (geçerli izleme yok) | Geçerli izleme | Uzun izleme | Beğeni/takip/yorum/paylaşım | İzlenme oranı ort. (medyan) |
| --- | --- | --- | --- | --- | --- |
| Rastgele | %82,1 | %17,7 | %8,5 | %0,56 | 0,227 (0,037) |
| Algoritma | %49,8 | %49,8 | %35,2 | %2,39 | 0,420 (0,136) |

**Kurgu (deneyden önce yazıldı):**
- **Kaydırma ödülü = izlenme oranı** (izlenen süre / video süresi, en çok 3), yani veriden doğrudan, el yapımı eşleme yok. Ölçek: videoyu sonuna kadar izlemek (1) = tam açken yemek yemek. Ödül, ilgili akıştaki gerçek izlenmelerden rastgele çekilir (sıra korunmaz: Pure'da akış ardışık değil, yalnız havuzdaki videolar kalmış).
- **Telefonlar:** kumar makinesi (10'daki p=0,05, ort. 0,2); rastgele akış (ort. 0,227); algoritma akışı (ort. 0,420); iki kontrol: sabit 0,227 ve sabit 0,420 (aynı ortalama, belirsizlik yok).
- **12a (10'un tekrarı):** 5 telefon x A (k=0) / B (k=1) x 20 tohum, 30.000 adım, son 10.000 ölçülür.
- **12b (11'in tekrarı):** 5 telefon x A / B x ekranda besleme var / kontrol x 20 tohum, yemek faz 3'te 20 adım uzakta (11'de uzaklığın etkisi zayıftı).

**Hipotezler (önceden):**
- H7: Algoritma akışında sinek telefona daha çok zaman verir; A beyninde bu yalnız yüksek ortalamadan gelir (sabit 0,420 kontrolüyle aynı).
- H8: B beyninde algoritma akışı kendi sabit kontrolünden daha çok bağımlılık yapar (belirsizliğin etkisi gerçek akışta da var).
- H9: B beyninde algoritma akışı kumar makinesinden daha tehlikelidir (daha çok ölüm), çünkü hem ortalama hem belirsizlik yüksek.
- H10: Ekranda beslemenin zararı (11) algoritma telefonunda daha büyüktür: telefonun değeri daha şişik, yemekteki hayal kırıklığı daha büyük.

**Sonuç 12a** (`deney_algoritma.py`, ham ve özet: `sonuclar/12_algoritma.json`, grafik: `sonuclar/12_algoritma.png`). Son 10.000 adım, 20 tohum:

| Telefon | Kol | Yemek | Telefon | Ort. açlık | Aç halde telefon | Ölen sinek | Ölüm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kumar makinesi (ort. 0,2) | A | %22,4 | %42,9 | 0,085 | %0 | 0/20 | 0 |
| kumar makinesi | B | %8,1 | %75,9 | 0,263 | %6,2 | 9/20 | 13 |
| rastgele akış (0,227) | A | %21,9 | %43,4 | 0,086 | %0 | 0/20 | 0 |
| rastgele akış | B | %6,9 | %79,4 | 0,336 | %15,8 | 14/20 | 34 |
| algoritma akışı (0,420) | A | %14,8 | %57,9 | 0,131 | %0,1 | 0/20 | 0 |
| algoritma akışı | B | **%4,7** | **%85,9** | **0,420** | **%30,6** | **19/20** | **137** |
| sabit 0,227 | A ve B (aynı) | %18,3 | %50,3 | 0,104 | %0 | 0/20 | 0 |
| sabit 0,420 | A ve B (aynı) | %10,7 | %68,4 | 0,185 | %0,6 | 0/20 | 0 |

**Sonuç 12b** (11'in tekrarı, yemek faz 3'te 20 adım uzakta):

| Telefon | Kol | Ekranda besleme | İlk yemeğe (adım) | O anki açlık | Geçişte ölüm (ilk 2.000) | Faz 3 ölüm |
| --- | --- | --- | --- | --- | --- | --- |
| kumar makinesi | B | var / kontrol | 342 / 138 | 0,55 / 0,44 | 11 / 2 | 21 / 10 |
| rastgele akış | B | var / kontrol | 634 / 120 | 0,66 / 0,59 | 26 / 7 | 65 / 32 |
| algoritma akışı | B | var / kontrol | **1.562 / 334** | 0,71 / 0,63 | **53 / 20** | **158 / 75** |
| sabit 0,420 | A ve B | var / kontrol | 142 / 106 | 0,48 / 0,33 | 0 / 1 | 0 / 2 |
| (A beyni, üç değişken telefon) | A | var / kontrol | 69-126 / 36-59 | | 0 / 0 | 0 / 0 |

**Gözlem:**
- **Gerçek akışın şekli:** Algoritma akışının ortalaması rastgele akışın ~2 katı (0,420 / 0,227), ama belirsizliği (standart sapma) neredeyse aynı (0,58 / 0,57). Algoritma belirsizliği azaltmıyor, ortalamayı yükseltiyor. Kumar makinesinin belirsizliği (0,44) gerçek akışlardan düşük.
- **H7 kısmen:** A beyninde algoritma akışı telefon payını artırıyor (%43 → %58) ama aynı ortalamalı sabit telefondan **az** (%68): A beyni için belirsizlik yine itici (10'daki H1 ile tutarlı). Ölüm yok.
- **H8 tuttu:** B beyninde algoritma akışı, aynı ortalamalı sabit telefona göre yemek %10,7 → %4,7, açlık 0,19 → 0,42, ölüm 0 → 137 (20 sineğin 19'u). Belirsizliğin etkisi gerçek akış verisinde de var ve kumar makinesinden büyük.
- **H9 tuttu:** B beyninde algoritma akışı kumar makinesinden çok daha tehlikeli: ölüm 13 → 137, aç halde telefon %6 → %31. Rastgele akış bile kumar makinesinden kötü (34 ölüm), çünkü gerçek videoların ödül dağılımı daha geniş.
- **H10 tuttu:** Ekranda beslemenin zararı algoritma telefonunda en büyük: yemek uzaklaşınca ilk yemeğe 334 → 1.562 adım (4,7 kat), geçişte ölüm 20 → 53. Sabit telefonlarda (B dahil) hayal kırıklığı küçük, ölüm yok denecek kadar az.
- **Sınırlar:** (1) Bağımlılık mekanizması (belirsizlik dopamini) yine bizim varsayımımız; A beyninde hiçbir telefonda ölüm yok. (2) Ödül ölçeği seçimi (tam izlenen video = tam açken yemek) keyfi; farklı ölçek sonuçların büyüklüğünü değiştirir. (3) Ödüller bağımsız çekildi, akışın sırası korunmadı. (4) `tab=1`'in Reels benzeri akış olduğu doğrulanmadı.

### 12c. Ödül ölçeği duyarlılığı (deneyden önce yazıldı, 2026-11-11)
12'de "tam izlenen video = tam açken yemek" ölçeği keyfi seçildi. Kontrol: gerçek akış ödülleri (ve aynı ortalamalı sabit kontroller) x0,5 ve x2 ile çarpılıp 12a tekrarlanır (A/B x 20 tohum). Beklenti: sıralama korunur (B'de algoritma > rastgele > sabit; sabitlerde ölüm yok); büyüklük ölçekle değişir. Sıralama bozulursa 12'nin ana iddiası ölçeğe bağlıdır.

**Sonuç 12c** (`deney_olcek.py`, `sonuclar/12c_olcek.json`; x1,0 satırları 12a ile birebir). B beyni, son 10.000 adım:

| Ölçek | Rastgele akış: yemek / ölüm | Sabit, aynı ort.: yemek / ölüm | Algoritma akışı: yemek / ölüm | Sabit, aynı ort.: yemek / ölüm |
| --- | --- | --- | --- | --- |
| x0,5 | %12,7 / 1 | %26,3 / 0 | %10,7 / 2 | %19,3 / 0 |
| x1 | %6,9 / 34 | %18,3 / 0 | %4,7 / 137 | %10,7 / 0 |
| x2 | %0,2 / 396 | %9,9 / 1 | %0,2 / 394 | %1,2 / **335** |

**Gözlem (sıralama kısmen korundu, büyüklük ölçeğe çok bağlı):**
- **Sağlam olan:** B beyninde belirsizlik, aynı ortalamalı sabit telefona göre yemeği her ölçekte yaklaşık yarıya indiriyor (x0,5: %26 → %13 ve %19 → %11; x1: %18 → %7 ve %11 → %5). A beyninde bu etki yok. Ana bulgu "belirsizlik B beyninde yemeği keser" ölçeğe dayanıklı.
- **Ölçeğe bağlı olan:** Ölüm sayıları. x0,5'te algoritma akışında 20 sinekten yalnız 2'si ölüyor (x1'de 19). "20 sinekten 19'u öldü" cümlesi seçilen ölçeğin sonucu, videoda tek başına kullanılmamalı.
- **x2'de ayrım kayboluyor:** Algoritma ortalaması 0,84'e çıkınca belirsizlik olmadan bile telefon yemekten değerli, sabit telefon da öldürüyor (335). Bu ölçekte "belirsizlik mi, yüksek ortalama mı" ayrılamıyor.
- **12'deki H9 düzeltmesi:** "Algoritma kumar makinesinden tehlikeli" ölçeğe bağlı. x0,5'te algoritma ortalaması (0,21) kumar makinesiyle (0,20) neredeyse aynı ve kumar makinesi daha zararlı (B: yemek %8,1 vs %10,7; ölüm 13 vs 2). Algoritmayı x1'de daha tehlikeli yapan şey, aynı ölçekte ortalamasının yüksek olması. Sağlam cümle: "belirsizlik, yüksek ortalamayla birleşince en zararlı"; "algoritma kumardan kötü" değil.

## 13. Kişisel sinek: Kadir'in Reels'i, ilk sahneden "izler mi?" (2026-11-15)
**Soru:** Bir Reels'in ilk sahnesinden Kadir'in onu izleyip izlemeyeceği tahmin edilebilir mi?

**Veri:** Kadir'in telefonunda Reels izlerken aldığı iki ekran kaydı (1. kayıt: çoğu Reels sekmesi; 2. kayıt: tamamı Keşfet'ten açılmış tekil görünüm), `veri/kisisel/` (bkz. `OKU.md`). 233 Reels bölümünden 228'i deneyde: kayıt başında/sonunda kesik 4 bölüm (süre ve ilk kare eksik) ve gözle bulunan 1 Reels olmayan bölüm (2. kayıt 47, "önerilen hesaplar" kartı) dışarıda. 1. kayıt 85, 2. kayıt 143 Reels.
- **Paylaşılan sürüm (2026-12-02):** repodaki sayısal sette kayıtlar `kayit_1` (1. kayıt, aşağıda "9") ve `kayit_2` (2. kayıt, "11") olarak adlandırıldı; kare yolları, saat ve notlar çıkarıldı (`veri/kisisel/OKU.md`). `13_kisisel.json` ve `13_kisisel_cikti.txt`'deki `09` / `11` anahtarları buna göre `kayit_1` / `kayit_2` yapıldı; sayılar değişmedi.
- **CLIP** (`kisisel_clip.py`, 976 karenin hepsi, 44 sn, CPU 2 iş parçacığı): `veri/kisisel/clip.npz`, iki sürüm. `kirpik`: yalnız video alanı, kutu (0,50)-(450,800) (durum çubuğu, sağ ikon sütunu, hesap adı/açıklama, reklam düğmesi, "Sponsorlu", 2x yazısı, ilerleme çubuğu, alt çubuklar dışarıda); "← Keşfet" başlığı ve geri oku her karede siyaha boyanır; kutu siyahla kareye tamamlanır (CLIP ortadan kare kestiği için). `tam_ekran`: ekranın tamamı. Deneyde `kirpik`.
- **Girdi:** yalnız her Reels'te bulunan ilk kare `a0.3` (oturmadan 0,3 sn sonra). Kare sayısı izleme süresiyle arttığı için başka kare kullanılmadı.
- **Reklam işareti** (`kisisel_isaret.py`, yalnız kontrol için, CLIP'e girmez): arayüzdeki "Sponsorlu" yazısı, şablon eşleme (NCC) ilk ve son karede. Puanlar iki tepeli (< 0,53 / > 0,72); arada kalan 6 kare gözle "Sponsorlu" doğrulandı. **55 reklam** (1. kayıt 11, 2. kayıt 44).

**Etiket:** içerik süresi = izleme_sn + hiz2_sn (basılı 2x'te geçen saniye iki kat) ≥ eşik → izledi. Ana eşik 3 sn; 1 / 5 / 10 sn de. İzledi sayısı (228'de): 1 sn 164, 3 sn 102, 5 sn 77, 10 sn 46. Kayıtlar çok farklı: 10 sn'de 1. kayıt 2/85, 2. kayıt 44/143.

**Ayar** (`deney_kisisel.py`; ham: `sonuclar/13_kisisel.json`, `13_kisisel_cikti.txt`; grafik: `sonuclar/13_kisisel.png`):
- Kollar: **sinek** (bizim devre, ham 512 kanal, 2597 KC, hız 0,05; 8. deneydeki kurulumla aynı), **sinek (dengeli)** (aynı devre, eğitim dizisinde azınlık sınıfı rastgele tekrarlanıp sınıflar eşitlenir; aşağıya bakın), **lojistik** (ham 512, C=0,1), **çoğunluk**. Referans kollar (modellere verilmeyen bilgi): **kayıt çoğunluğu** (yalnız hangi kayıt), **reklam kuralı** (yalnız "Sponsorlu" işareti).
- 5 katlı katmanlı **gruplu** çapraz doğrulama x 20 tekrar; aynı Reels'e dönüşler (5 çift, hepsi 2. kayıt) aynı grupta. Ölçüler: başarı ve AUC (sinek için puan = yaklaş - kaç). ± = tekrarlar arası std; katlar arası std ayrıca JSON'da (eşik 3: sinek 3,9, dengeli 7,1, lojistik 6,2 puan).
- **Karışık etiket:** etiketler **kayıt içinde** karıştırılır (kayıtların taban oranı korunur), aynı test, 100 kez. Bu yüzden AUC'nin şans tavanı 50 değil, %57-63: "hangi kayıt" bilgisi tek başına AUC'yi şansın üstüne çıkarır. Her sayı bu tavana göre okunmalı.
- Ek: reklamsız alt küme (173), tam ekran CLIP, kayıt içi, kayıtlar arası, zamana göre (eski 182 eğitim / yeni 46 test, hepsi 2. kayıt'ın sonu; sinek 10 tohum), öğrenme eğrisi, izlenen oran yan kontrolü. 2 süreç, `nice -n 15`.

**Ana sonuç (tüm veri, 228 Reels, 5 kat x 20 tekrar):**

| Eşik | Çoğunluk | Sinek | Sinek (dengeli) | Lojistik | Karışık %95 (lojistik başarı) | Sinek AUC | Dengeli AUC | Lojistik AUC | Karışık AUC %95 | Reklam kuralı |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 sn | %71,9 | %71,9 ±0,0 | %83,6 ±0,8 | **%86,6** ±0,6 | %72,4 | %86,2 ±0,9 | %86,0 ±1,0 | %86,0 ±0,8 | %60,2 | %91,7 |
| **3 sn** | %55,3 | %56,5 ±1,7 | **%63,8** ±1,6 | **%63,6** ±1,2 | %57,0 | %68,3 ±1,9 | %68,4 ±1,9 | **%70,7** ±1,1 | %57,3 | %68,9 |
| 5 sn | %66,2 | %66,2 ±0,0 | %60,0 ±2,7 | %63,9 ±1,4 | %67,1 | %62,9 ±2,0 | %65,0 ±2,3 | %66,5 ±1,7 | %59,8 | %66,2 |
| 10 sn | %79,8 | %79,8 ±0,0 | %69,5 ±2,0 | %79,8 ±0,2 | %80,3 | %60,1 ±3,5 | %69,9 ±3,0 | %72,0 ±1,6 | %62,6 | %79,8 |

**Reklamlar çıkarılınca (173 Reels):**

| Eşik | İzledi | Çoğunluk | Sinek | Dengeli | Lojistik | Sinek AUC | Dengeli AUC | Lojistik AUC | Karışık AUC %95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 sn | 159 | %91,9 | %91,9 | %88,7 | %91,9 | %52,9 ±4,4 | %50,3 ±7,3 | %47,8 ±3,9 | %64,8 |
| 3 sn | 102 | %59,0 | %59,0 | %51,8 | %57,8 | %50,3 ±3,1 | %48,5 ±3,2 | %51,5 ±2,8 | %60,2 |
| 5 sn | 77 | %55,5 | %55,3 | %49,6 | %50,9 | %46,8 ±2,4 | %48,2 ±2,5 | %49,9 ±2,6 | %61,4 |
| 10 sn | 46 | %73,4 | %73,4 | %63,4 | %73,1 | %56,2 ±3,8 | %59,3 ±4,5 | %62,2 ±2,2 | %65,9 |

**Kayıt içi, kayıtlar arası, zamana göre (eşik 3 sn; AUC, sinek / dengeli / lojistik; karışık %95):**

| Kurgu | n test (izledi) | Çoğunluk başarı | En iyi başarı | AUC | Karışık AUC %95 | Reklamsız AUC (karışık %95) |
| --- | --- | --- | --- | --- | --- | --- |
| 1. kayıt içinde (CV) | 85 (34) | %60,0 | lojistik %62,1 | %53,9 / %55,7 / %61,3 | %65,9 | %48,3 / %49,0 / %55,2 (%61,1) |
| 2. kayıt içinde (CV) | 143 (68) | %52,4 | dengeli %71,3 | %77,1 / %77,1 / %77,4 | %60,8 | %54,1 / %51,2 / %53,3 (%64,2) |
| 9 → 2. kayıt | 143 (68) | %52,4 | dengeli %56,4 | %58,9 / %62,8 / %64,1 | %56,1 | %43,6 / %43,7 / %44,4 (%61,3) |
| 11 → 1. kayıt | 85 (34) | %60,0 | lojistik %55,3 | %55,4 / %55,4 / %54,9 | %58,7 | %49,8 / %45,4 / %45,4 (%62,6) |
| Zamana göre (eski 182 / yeni 46) | 46 (22) | %52,2 | dengeli %65,0 | %68,4 / %67,8 / %66,1 | %63,1 | %49,9 / %50,1 / %52,1 (%70,5; test 35) |

Reklam kuralı aynı kurgularda: 2. kayıt içi %78,3, zamana göre %73,9, 1. kayıt içi %60,0 (1. kayıt'da reklam az ve 4'ü 1 sn'yi geçmiş).

**Öğrenme eğrisi** (eşik 3, AUC, 10 tekrar; eğitim katı alt örneklendi):

| Eğitim Reels | 20 | 40 | 80 | 120 | 160 | 182 |
| --- | --- | --- | --- | --- | --- | --- |
| Lojistik, tüm veri | %63,4 | %65,2 | %68,0 | %69,1 | %70,3 | %70,7 |
| Sinek (dengeli), tüm veri | %59,0 | %60,6 | %65,1 | %67,4 | %68,0 | %68,4 |
| Lojistik, reklamsız | %52,3 | %51,8 | %51,1 | %52,0 | (138) %51,6 | |
| Sinek (dengeli), reklamsız | %50,0 | %48,8 | %50,3 | %49,1 | (138) %48,2 | |

**Eşli kıyas (aynı bölmeler, eşik 3, tüm veri):** sinek - lojistik: başarı -7,1 ±1,8 (sinek 0/20 tekrarda önde), AUC -2,5 ±2,0 (2/20). Sinek (dengeli) - lojistik: başarı +0,2 ±2,0 (11/20 önde, 1 eşit), AUC -2,3 ±2,0 (4/20). Diğer eşiklerde AUC farkı dengeli sinekte -2,1 ile +0,0 arası; dengesiz sinek 10 sn'de -11,9 (0/20).

**Gözlem:**
- **Tüm veride sinyal var, ama neredeyse tamamı "bu bir reklam mı":** Eşik 3'te lojistik AUC %70,7, karışık tavanının (%57,3) 13 puan üstü; başarı %63,6, çoğunluğun 8 puan üstü. Ama yalnız "Sponsorlu" işaretine bakan kural (%68,9) bundan iyi. 55 reklamın **hiçbiri** 3 sn izlenmedi (en uzun 1,33 sn, ortanca 0,53 sn; reklam olmayanlarda ortanca 4,07 sn); 1 sn'den kısa izlenen 64 Reels'in 50'si reklam. Kırpılmış ilk kareden reklam %95,2 başarıyla okunuyor (çoğunluk %75,9): ürün çekimi, fiyat, indirim yazısı içeriğin kendisinde.
- **Reklamlar çıkarılınca sinyal yok.** 173 Reels'te bütün eşiklerde bütün kollar karışık etiket tavanının altında (eşik 3: AUC %48-52, tavan %60,2), başarılar çoğunluk düzeyinde ya da altında. Kayıt içinde, kayıtlar arasında ve zamana göre bölmede de aynı. Bu veriyle, ilk sahneden Kadir'in reklam dışı içerikteki zevkine dair bir şey öğrenilemedi.
- **Daha çok veri:** Tüm veride eğri yavaş yükseliyor (lojistik 20 Reels'te %63, 182'de %71); bu yükselişi reklam tanıma taşıyor. Reklamsız eğri 20'den 138'e kadar düz, %50 civarı. Mevcut veri, "aynı türden daha çok Reels toplamak zevk sinyalini ortaya çıkarır" için kanıt vermiyor; bunu dışlamıyor da (138 eğitim örneği küçük, ilk kare tek bir an).
- **Sinek ve lojistik:** Dengesiz sınıflarda (izledi %45, %34, %20) bizim devrenin kararı çoğunluk sınıfına çöküyor: eşik 3'te başarı %56,5 (çoğunluk %55,3), ama AUC %68,3, yani sıralama bilgisi var, eşik kayıyor. Sebep: azınlık sınıfı daha az dopamin olayı alır, çoğunluk sınıfının MBON'u toplamda daha çok zayıflar. Eğitim dizisi dengelenince (devre aynı) başarı %63,8, lojistikle eşit (+0,2 ±2,0). AUC'de sinek lojistiğin 1-2 puan gerisinde (eşik 3: 20 tekrarın 4'ünde önde); 9. deneydeki "az veride en az lojistik kadar iyi" burada tutmadı, fark küçük ama tutarlı. Önceki deneylerde sınıflar dengeliydi, bu sorun görünmüyordu.
- **Eşik:** 1 sn'de iş en kolay (AUC %86) çünkü 1 sn eşiği neredeyse tam olarak "reklam mı" ayrımı; 3-10 sn arası reklamlar zaten hepsi "geçti" tarafında kaldığı için ayrım zorlaşıyor.
- **Yan kontrol, izlenen oran** (video uzunluğu bilinen 81 Reels, etiket = oran ≥ ortanca 0,30): sinyal yok (lojistik AUC %57,0 ±3,7, karışık tavan %67,4; sinek %52,4). Sayı az. Bu 81 Reels'in %85'i zaten 3 sn'den uzun izlenmiş; çubuk yalnız uzun izlenende okunabiliyor.

**Sızıntı kontrolleri:**
- **Kare sayısı:** Yalnız `a0.3` kullanıldı (233 Reels'in hepsinde var). 0,3 sn'den kısa izlenen 4 Reels'te bu kare kaydırmadan hemen önceki kare; 1 sn'den kısa izlenen 67 Reels'in kırpılmış ilk karesi gözle tarandı: hepsi Reels içeriği gösteriyor (2. kayıt 47 hariç, o Reels değil, dışarıda).
- **Arayüz:** Kırpma 2x yazısını, ikon sütununu (beğeni kalbi), yorum panelinin alt kısmını, ilerleme çubuğunu, "Sponsorlu"yu dışarıda bırakıyor. Kanıt: kırpılmış vektörden kayıt %66,7 okunuyor (çoğunluk %62,7), tam ekrandan %88,1. Tam ekranla eşik 3 sonucu kırpılmışla aynı (lojistik AUC %70,4 / %70,7): arayüz bu etikete reklam dışında bilgi katmıyor. Kırpmanın içinde kalan ve bırakılamayanlar: "2 kat hızda kilitlendi" bildirimi (ilk karede 2 kez görüldü: 11/129 0,47 sn, 11/130 4,53 sn izlenmiş), otomatik yorum vurgusu (11/91, 11/111), çift dokunma kalbi (yalnız beğeniden sonra; 2 beğeni, 3,8 ve 4,3. sn'de, ilk karede yok).
- **Dokunma dairesi (bulunan yeni tuzak):** Kayıtlarda "dokunmaları göster" açık; parmak ekrandayken ~26 px yarı saydam beyaz daire çıkıyor. İlk karede daire, kaydırmanın ya da 2x basışının başladığını ele verebilir. Otomatik bulunamadı (kenar ve renk tabanlı iki deneme yazılara/düz alanlara takıldı). Gözle: 1 sn'den kısa izlenen 67 ve 2x basılan 35 Reels'in kırpılmış ilk karesinde daire görülmedi; görülen tek ilk kare dairesi (9/85, 0,33 sn) kırpma kutusunun dışında. Geri kalan ~125 Reels'in ilk karesi tek tek denetlenmedi.
- **İki kayıt:** Karışık etiket kayıt içinde; "kayıt çoğunluğu" kolu eşik 3'te çoğunluğu geçmiyor (%54,7); kayıt içi ve kayıtlar arası sonuçlar ayrı. 2. kayıt'daki güçlü sonuç (AUC %77) reklamlar çıkınca kayboluyor (%51-54); 1. kayıt'da zaten yok.
- **Geri dönüşler:** 5 çift (2. kayıt 31/33, 92/94, 93/95, 107/109, 108/110) gruplu bölmeyle hep aynı tarafta; zaman bölmesinde ikiye bölünen grup çıkmadı.
- **Reklam:** CSV'de işaretli değildi; "Sponsorlu" yazısıyla işaretlendi ve sonucun ana açıklaması oldu.

**Sınırlar:**
- Tek kişi, iki gün, 228 Reels; reklamsız 173. Tek bir %20'lik kat ±4-7 puan oynuyor (katlar arası std); tek bölmeli sonuçlar (kayıtlar arası, zamana göre) bu yüzden zayıf kanıt.
- Reklam işareti yalnız "Sponsorlu" yazısına dayanıyor: ücretli ortaklık, marka hesabı ya da yazısız reklamlar reklamsız kümede kalmış olabilir; 55 işaretin 6'sı tek tek gözle doğrulandı, kalanı iki tepeli puan dağılımına güvenildi.
- Kilitli 2x ölçülmüyor; o sırada izlenen Reels'in içerik süresi eksik sayılıyor (kilit bildirimi ilk karede 2 kez görüldü).
- İlk kare tek bir an: bazı karelerde içerik daha yüklenmemiş olabilir (örn. 9/2 düz yeşil ekran); sistematik sayılmadı.
- Sinek AUC'si yaklaş - kaç farkından; devrenin kendi kararı değil, sıralama gücünü ölçer.
