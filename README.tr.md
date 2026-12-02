# Sinek beyni: görüntü vektörleriyle beslenen bir mushroom body öğrenme modeli

[English](README.md) · **Türkçe**

## Özet

*Drosophila* mushroom body devresinin küçük bir modelini kurduk (projeksiyon nöronları → Kenyon hücreleri → iki çıkış
havuzu; APL benzeri "en güçlüler ateşler" seyrekliği ve dopaminle tetiklenen, yalnız zayıflatan bir öğrenme kuralı) ve
onu görüntüler için ikili sınıflandırıcı olarak kullandık. Görüntüler 512 boyutlu CLIP vektörlerine çevrildi, 50-56
"koku kanalına" indirildi (ya da 512 ham boyut olarak bırakıldı) ve ödül ya da ceza sinyaliyle sırayla, bir kez
koklatıldı. 13 deneyde modeli lojistik regresyon, doğrusal SVM ve modelin kendi Kenyon hücresi koduna en iyi doğrusal
okumayla, 20 rastgele tohum ve karışık etiket kontrolleriyle karşılaştırdık. Devre kolay görevi öğreniyor (kedi /
köpek, %98,1 ± 1,1) ve baskın doğrusal yön silinince aynı kanallarda lojistik regresyonu geçiyor (%71,7 ± 3,8'e karşı
%56,8 ± 2,8). Doğal olarak ince görevlerde (benzer ırk çiftleri) lojistik regresyonun 6-8 puan gerisinde kalıyor ama
kendi doğrusal tavanına 0-3 puan yakın; kayıp öğrenme kuralında değil, seyrek ikili kodda. Rastgele PN→KC bağlantılarını
FlyWire bağlantı haritasındaki sağ yarımküre mushroom body'siyle değiştirmek öğrenmeyi iyileştirmedi; görüntü
kanallarının glomerüllere nasıl verildiği daha belirleyiciydi (sıralı %97,7, ters %65,9). Devrenin gelişim
parametrelerini evrimleştirmek görülmemiş görevlere genelleşti (+2,3 / +2,8 puan); tek tek kabloları evrimleştirmek
doğrulama setini ezberledi. Ayrı bir yiyecek arama simülasyonunda, varsayım olarak eklediğimiz "belirsizlik dopamini"
terimi, ortalama ödülü sabit tutulan bir "telefon" için sineğin yemeği ihmal etmesine yol açtı; ödüller gerçek bir kısa
video kaydından (KuaiRand) çekildiğinde belirsizlik, aynı ortalamalı sabit telefona göre yemeği yaklaşık yarıya
indirdi. 228 Reels'lik kişisel bir sette izleme kararı ilk kareden yalnız reklam tanıma yoluyla tahmin edilebildi. Bu
bir hobi projesi; sinek beyni simülasyonu değil ve hakemli değil.

## 1. Arka plan

**Mushroom body devresi.** Sineğin koku sisteminde anten lobu glomerüllerinden gelen projeksiyon nöronları (PN) çok
sayıda Kenyon hücresine (KC) bağlanır. PN→KC bağlantıları rastgele yakınsamayla uyumludur; her KC birkaç glomerülü
örnekler (Caron et al. 2013). Anterior paired lateral (APL) nöronundan gelen inhibisyon KC koku tepkilerini seyrek ve
ilintisiz tutar; bu da öğrenilmiş koku ayrımını iyileştirir (Lin et al. 2014). Loblardaki KC aksonları bölmelere
ayrılır; her bölmede mushroom body çıkış nöronları (MBON) ile dopaminerjik nöronlar (DAN) eşleşir (Aso et al. 2014a);
MBON aktivitesi değeri (valence) kodlar ve yaklaşma ya da kaçmayı yönlendirir (Aso et al. 2014b). KC aktivitesi
dopaminle eşleşince ilgili KC→MBON sinapsları zayıflar (Hige et al. 2015): cezalandırılan koku yaklaşmayı destekleyen
MBON'lar üzerindeki etkisini, ödüllendirilen koku kaçmayı destekleyenler üzerindekini kaybeder.

**Ödül tahmini ve belirsizlik.** Primatlarda fazik dopamin ödül tahmin hatasını taşır (Schultz et al. 1997); daha yavaş,
sürekli bir dopamin bileşeni ödül belirsizliğiyle artar ve ödül olasılığı 0,5 iken en yüksektir (Fiorillo et al.
2003). Bunu yalnız bir model varsayımının gerekçesi olarak kullandık (Bölüm 2.3); sınamadık.

**Sinekten esinlenen algoritmalar.** Seyrek rastgele genişletme ve ardından "en güçlüler kazanır" adımı, benzerlik
aramasında yere duyarlı karma (locality-sensitive hash) olarak kullanıldı ("fly hash", Dasgupta et al. 2017). Bizim
sınıflandırıcımız bu fikir artı dopamin benzeri bir okuma; mimarinin yeni olduğunu iddia etmiyoruz.

## 2. Model

### 2.1 Devre (`devre.py`)

- **Girdi.** Koku vektörü x ∈ [0, 1]^P, kanal (glomerül) başına bir değer: P = 50 (Deney 1, 3), 56 (FlyWire glomerül
  sayısı) ya da 512 (ham CLIP boyutları).
- **PN → KC.** Uyarım h = W x. *Rastgele devrede* W'nin her KC satırında rastgele yerlerde tam k tane 1 var (Deney 1 ve
  3'te k = 7; diğerlerinde k = 4, FlyWire ortalamasının yuvarlanmışı). *FlyWire devresinde* W, sağ yarımkürenin
  glomerülden KC'ye sinaps sayısı matrisi (2.597 × 56); her satır toplamı 1 olacak şekilde normalize.
- **APL seyrekliği.** Uyarımı en yüksek %5 KC ateşler (z_i = 1), diğerleri susar (z_i = 0).
- **KC → MBON.** İki havuz: yaklaş a = Σ_i w_yak,i z_i ve kaç v = Σ_i w_kaç,i z_i; bütün ağırlıklar 1'den başlar.
  Karar: a − v > 0 ise yaklaş (etiket 1).
- **Öğrenme.** Ödül (etiket 1, PAM benzeri): w_kaç,i ← w_kaç,i (1 − η z_i). Ceza (etiket 0, PPL1 benzeri):
  w_yak,i ← w_yak,i (1 − η z_i). Kural yalnız zayıflatır. Eğitim seti rastgele sırada bir kez koklatılır. Deney 1 ve
  3'te η = 0,2, Deney 4'ten sonra η = 0,05.
- **İsteğe bağlı eklentiler** (varsayılan kapalı; önceki sonuçlar değişmez): dereceli KC çıkışı, KC başına homeostatik
  eşik, iki toparlanma kuralı (bütün ağırlıkların 1'e doğru geri dönmesi; aktif KC'nin karşı ağırlığının güçlenmesi).

FlyWire'da sağ yarımkürenin 48 MBON'u baskın dopamin girdisine göre havuzlandı: PAM girdisi baskın 16 MBON "kaç",
PPL1 girdisi baskın 27 MBON "yaklaş" havuzu; DAN girdisi olmayan 5 MBON karara katılmadı. Havuz başına tek dopamin
çarpanı olduğu için bu doğrusal okumada havuzlama kayıpsız.

### 2.2 Görüntüden kokuya (`koku.py`, `kollar.py`)

Görüntüler OpenCLIP ViT-B-32 (`laion2b_s34b_b79k`) ile vektöre çevrildi ve birim uzunluğa getirildi. PCA yalnız eğitim
bölmesinde öğrenildi; her bileşen %1-%99 aralığı [0, 1]'e gelecek şekilde ölçeklenip kırpıldı. "Ham 512" sürümünde her
CLIP boyutu aynı şekilde ölçeklendi. FlyWire devresinde görüntü kanallarının glomerüllere verilmesi gerekir; varsayılan
"sıralı" eşleme en bilgili bileşeni en çok temsil edilen glomerüle verir (Deney 4.2). İki standart kol: rastgele devre
(2.597 KC, her biri 4 girdi, 56 kanal) ve sıralı eşlemeli FlyWire devresi.

### 2.3 Yiyecek arayan ajan (`bagimlilik.py`, Deney 10-12)

Yemek ile "telefon" arasında 20 adımlık bir yol var. Enerji her adımda 0,002 düşer, yemek yerken her adımda 0,03
artar; açlık = 1 − enerji; enerjinin sıfıra inmesi ölüm sayılır ve enerji 1'e döner. Beyin aynı devre (50 PN, 2.000
KC, %5); girdi = ipucu (yemek ya da telefon, 20 kanal) + açlık (30 kanallık nüfus kodu). Değer = (a − v) / aktif KC;
P(telefon) = sigmoid(10 (değer_telefon − değer_yemek)). Ajan vardığı yerde 20 adım kalır. Yemek ödülü = o anki açlık.
Telefon kaydırma başına ortalama 0,2 verir: çoğunlukla 0,1, p olasılıkla ikramiye (p = 1, 0,5, 0,2, 0,05; p = 0,05'te
ikramiye 2,1). Dopamin = ödül tahmin hatası (en çok 3); öğrenme hızı 0,05 × |hata|, karşı ağırlık güçlenmeli. **A
beyni** (k = 0): yalnız tahmin hatası. **B beyni**: yalnız telefonda ek "belirsizlik dopamini" k × (telefon ödüllerinin
kayan standart sapması), k = 0,5 ya da 1. Bu terim bizim varsayımımız; gerekçesi Fiorillo et al. (2003). Hipotezler her
koşudan önce yazıldı.

## 3. Yöntem

**Veri setleri.** `microsoft/cats_vs_dogs` (500 + 500 fotoğraf, tohum 0); Oxford-IIIT Pet (37 ırk, 7.390 fotoğraf;
~400'er fotoğraflık dört benzer çift); FlyWire FAFB v783 (sağ mushroom body); MicroLens-100k (aylık en çok / en az
izlenen çeyrek olarak etiketlenmiş 9.870 kapak); tek bir YouTube kanalının thumbnail'ları (2024-26'dan 117, 2020-26'dan
375 video); KuaiRand-Pure (`tab=1` izlenme oranları: rastgele akış 1.178.025, algoritma akışı 223.513 izlenme); bir
kişinin iki ekran kaydından 228 Reels. Sürümler, lisanslar ve indirme: `VERI.md`.

**Kontroller ve kıyaslar.** Eğitimsiz devre; karışık etiket (dopamin işareti rastgele); aynı koku kanallarında lojistik
regresyon (LR) ve doğrusal SVM; ham 512 boyutlu CLIP'te LR; "tavan" = devrenin kendi KC koduna LR (temsilin en iyi
doğrusal okuması). Koku dönüşümü hep yalnız eğitim bölmesinde öğrenildi.

**Tohumlar ve bölmeler.** Aksi yazılmadıkça 20 tohum; her tohumda yeni katmanlı %80/%20 bölme, yeni koku dönüşümü ve
yeni rastgele devre; ± tohumlar arası standart sapma. Deney 8: 5 rastgele bölme ve bir zamana göre bölme (en eski %80
eğitim). Deney 9 A: 5 katlı çapraz doğrulama × 20 tekrar; 100 etiket karıştırması karışık etiket ortalamasını ve %95
değerini verir. Deney 13: katmanlı *gruplu* 5 katlı çapraz doğrulama × 20 tekrar (aynı Reels'e dönüşler aynı katta),
etiketler kayıt içinde karıştırılır, 100 karıştırma. Simülasyonlar: 20 tohum, 30.000 adım, ölçüler son 10.000 adımda.

**Ölçüler.** Ayrılmış veride başarı; sınıflar dengesizse AUC (Deney 13; sineğin puanı a − v). Simülasyonlarda: yemekte
ve telefonda geçen zaman payı, ortalama açlık, açlık > 0,5 iken telefonda geçen pay, en az bir kez ölen sinek sayısı ve
toplam ölüm.

## 4. Sonuçlar

Aksi yazılmadıkça sayılar yüzde; `SONUCLAR.md` ya da `sonuclar/*.json`'dan alındı ve bir ondalığa yuvarlandı. Bölüm
numaraları `SONUCLAR.md` ile aynı (2. bölüm yok).

### Deney 1. Sahte veri (`deney_sahte.py`)

50 PN → 2.000 KC (7 girdi), η = 0,2, iki prototip koku + gürültü, 600 örnek, 20 tohum (yalnız ortalamalar yazdırıldı).

| Gürültü | Eğitimsiz | Karışık etiket | Eğitilmiş |
| --- | --- | --- | --- |
| 0,1 | 50,1 | 48,1 | 100,0 |
| 0,3 | 50,1 | 46,9 | 100,0 |
| 0,5 | 50,1 | 46,1 | 98,7 |
| 0,8 | 50,1 | 47,4 | 91,6 |
| 1,2 | 50,1 | 47,0 | 80,4 |

Öğrenmeyi dopamin kuralı sağlıyor; iki kontrol de şans düzeyinde.

### Deney 3. Kedi / köpek

Yalnız ilk PCA kanalı sınıfları neredeyse ayırıyor (`sonuclar/3_2_koku_haritasi.png`). CLIP sıfır atış "kafeste ya
da barınakta" olasılığı > 0,5 olan fotoğraf kedilerde %17, köpeklerde %16: arka plan karıştırıcı değil.

**3.3 Tam ve "zor" mod** (zor = en bilgili PCA kanalları çıkarılmış; 2.000 KC, k = 7, η = 0,2):

| Mod | Eğitimsiz | Karışık | Sinek | Tavan (KC koduna LR) | LR (koku) | SVM (koku) | LR (ham 512) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tam (50 kanal) | 50,0 | 48,4 ± 7,0 | **98,1 ± 1,1** | 98,9 ± 0,8 | 99,6 ± 0,4 | 99,2 ± 0,5 | 99,6 ± 0,4 |
| PCA 1 yok | 50,0 | 50,5 ± 4,6 | **71,7 ± 3,8** | 84,2 ± 2,0 | 56,8 ± 2,8 | 93,6 ± 1,9 | 99,6 ± 0,4 |
| PCA 1-5 yok | 50,0 | 50,1 ± 4,3 | **69,2 ± 4,1** | 80,2 ± 3,0 | 55,1 ± 3,2 | 90,9 ± 2,4 | 99,6 ± 0,4 |

PCA 1 yokken kalan bilgi doğrusal değil (SVM %93,6): KC genişletmesi sineğin aynı kanallarda LR'yi ~15 puan geçmesini
sağlıyor; aynı KC koduna en iyi doğrusal okuma %84,2.

**3.4 12 puanlık kaybın kaynağı** (sinek / tavan):

| Ayar | Tam | Zor (PCA 1 yok) |
| --- | --- | --- |
| varsayılan (η 0,2, 1 tur, %5, 2.000 KC) | 98,1 ± 1,1 / 98,9 | 71,7 ± 3,8 / 84,2 |
| η 0,05 | 98,4 ± 1,0 / 98,9 | 79,3 ± 3,5 / 84,2 |
| η 0,5 | 77,9 ± 7,2 / 98,9 | 62,9 ± 3,4 / 84,2 |
| 3 tur | 78,3 ± 7,2 / 98,9 | 63,1 ± 3,6 / 84,2 |
| seyreklik %10 | 72,7 ± 9,3 / 99,2 | 60,9 ± 3,6 / 84,9 |
| 5.000 KC | 98,6 ± 0,9 / 99,0 | 72,8 ± 4,1 / 89,2 |
| η 0,05 + %2 + 5.000 KC | 98,6 ± 0,9 / 98,7 | **82,2 ± 3,5** / 86,8 |

Kural yalnız zayıflattığı için sık yanan KC'lerin iki çıkış ağırlığı da sıfıra iniyor (doygunluk); sert öğrenme tam
modu bile bozuyor. Nazik öğrenme kaybın çoğunu kapatıyor; en iyi ayar biyolojik KC sayılarından uzaklaşıyor.

**3.5 Toparlanma kuralları.** 1'e doğru geri dönüş ya da karşı ağırlığın güçlenmesi tam modda tekrarlı eğitimi sağlam
yaptı (η 0,2, 3 tur: geri dönüş 0,001 ile %78,3 → %99,0) ama zor modda yalnız zayıflatan kuralı hiç geçmedi (η 0,05,
1 tur: %79,3).

### Deney 4. FlyWire bağlantıları

**4.1 Sağ mushroom body (v783).** 2.597 KC (KCg-m 1.120, KCab 799, KCapbp 466, KCg-d 148, KCab-p 61); 56 glomerülden
139 uniglomerüler PN; 48 MBON (35 tip); 165 DAN (PAM 153, PPL1 8, PPL2 4); 1 APL. PN→KC: 158.898 sinaps, KC başına
ortalama 3,9 glomerül, koku girdisi olmayan 246 KC. KC→MBON: 72.674 sinaps.

**4.2 Gerçek ve rastgele bağlantı** (56 kanal, η 0,05, %5, kanal→glomerül eşlemesi her tohumda rastgele):

| Koşul | Tam (PCA 1-56) | Zor (PCA 2-57) |
| --- | --- | --- |
| rastgele, eşdeğer boyut (2.597 KC, 4 girdi) | 97,9 ± 1,1 | **75,4 ± 3,4** |
| gerçek, her KC'de glomerüller karıştırılmış | 97,3 ± 1,1 | 71,2 ± 2,6 |
| **gerçek** (satır normalize girdi, MBON ağırlığı 1) | 94,9 ± 5,7 | 69,5 ± 4,1 |
| gerçek, eğitimsiz | 50,0 | 50,0 |
| gerçek, tavan (KC kodu + LR) | 95,9 ± 5,2 | 76,2 ± 3,4 |
| gerçek, ham sinaps sayısı | 87,2 ± 14,4 | 56,8 ± 2,6 |
| gerçek + gerçek KC→MBON ağırlıkları | 87,4 ± 8,1 | 59,2 ± 4,4 |
| LR (koku) | 99,6 ± 0,4 | 56,9 ± 2,8 |

Gerçek devrede glomerül temsili çok eşitsiz (medyan 38,8; DP1m 128,5; VP1l+ hiçbir KC'ye bağlanmıyor). Görüntü
kanallarının glomerüllere eşlenmesi belirleyici (tam / zor): rastgele 94,5 / 69,7, **sıralı 97,7 / 73,5**, ters
65,9 / 64,5. Tam modda başarı, PCA 1'in düştüğü glomerülün temsiliyle ilişkili (r = 0,56).

**4.3 Homeostaz kalan farkı kapatmıyor** (tahmin testten önce yazıldı; tutmadı):

| Kol | Tam | Zor | + homeostaz, tam | + homeostaz, zor |
| --- | --- | --- | --- | --- |
| rastgele devre | 98,1 ± 0,9 | 75,8 ± 3,8 | 95,2 ± 1,7 | 75,9 ± 3,5 |
| gerçek, rastgele eşleme | 94,5 ± 6,1 | 69,7 ± 3,6 | 91,5 ± 5,5 | 68,9 ± 4,3 |
| gerçek, sıralı eşleme | 97,7 ± 1,1 | 73,5 ± 3,6 | 97,0 ± 1,3 | 72,7 ± 3,6 |

Zor moddaki kalan farkın çoğu KC başına girdi sayısının değişken olmasından (girdi sayısı gerçek dağılımdan gelen
rastgele devre: normalizesiz %55,5, normalizeyle %74,1); geri kalanı tohum sapmasının (±3,6) altında.

### Deney 5. Benzer ırk çiftleri (Oxford-IIIT Pet)

Çift başına ~400 fotoğraf (320 eğitim / 80 test), 56 kanal, η 0,05, %5, 2.597 KC.

| Çift | Rastgele devre | FlyWire (sıralı) | FlyWire (rastgele eşleme) | LR (koku) | SVM (koku) | LR (ham 512) |
| --- | --- | --- | --- | --- | --- | --- |
| Pit bull / Staffordshire | 78,6 ± 3,9 | 78,5 ± 5,0 | 73,4 ± 5,6 | 86,3 ± 2,9 | 88,2 ± 3,5 | 82,9 ± 2,8 |
| Birman / Ragdoll | 81,7 ± 4,7 | 80,2 ± 3,1 | 75,6 ± 4,9 | 87,7 ± 3,9 | 87,6 ± 2,8 | 87,3 ± 3,4 |
| British Shorthair / Russian Blue | 84,9 ± 4,7 | 82,9 ± 4,5 | 79,1 ± 5,9 | 92,6 ± 3,4 | 92,8 ± 3,0 | 92,0 ± 2,9 |
| Bengal / Egyptian Mau | 85,3 ± 3,9 | 83,7 ± 3,0 | 76,6 ± 4,6 | 90,2 ± 3,1 | 92,2 ± 3,0 | 88,4 ± 3,4 |

Sinek LR'nin 6-8 puan gerisinde ama kendi tavanına 0-3 puan yakın (81,4, 80,3, 85,4, 86,1): kayıp öğrenme kuralında
değil, seyrek ikili kodda. 3.4'ün en iyi ayarı burada yardım etmedi.

### Deney 6. PN→KC katmanını evrimleştirmek

- **6a-6c, kablo düzeyinde evrim** (nüfus 30, 40 nesil; uygunluk = doğrulama başarısı). Doğrulama başarısı arttı (6c:
  rastgele +6,7, FlyWire +4,5) ama dışarıda bırakılan çiftte değişim +0,02 / −0,06 puan: ezber. 6a pilotunda doğrulama
  73,8 → 79,4 çıkarken test 81,2 → 80,0 düştü.
- **6d, güven ödüllü gen düzeyinde evrim** (genler: glomerül tercihi, KC başına girdi, seyreklik, η, dereceli çıkış;
  gelişim gürültüsü; her nesil yeni doğrulama bölmesi). Evrim η'yı üst sınıra (0,40) itti; dışarıdaki çiftte −4,8 /
  −4,4 puan: ödül istismarı.
- **6e, gen düzeyinde evrim, yalnız doğruluk** (birini dışarıda bırak; 20 dış bölmenin ortalaması):

| Başlangıç | Dışarıdaki çift | Önce → sonra | LR | Genler (girdi, seyreklik, η, dereceli) |
| --- | --- | --- | --- | --- |
| rastgele | Pit bull / Staffordshire | 79,6 → 79,9 | 86,3 | 11, 0,18, 0,011, 0,00 |
| rastgele | Birman / Ragdoll | 80,6 → 86,0 | 87,7 | 11, 0,25, 0,069, 0,81 |
| rastgele | British / Russian | 85,5 → 87,2 | 92,6 | 10, 0,25, 0,060, 0,88 |
| rastgele | Bengal / Mau | 85,5 → 87,2 | 90,2 | 11, 0,19, 0,011, 0,58 |
| FlyWire | Pit bull / Staffordshire | 78,5 → 80,8 | 86,3 | (4), 0,25, 0,050, 0,00 |
| FlyWire | Birman / Ragdoll | 80,2 → 83,6 | 87,7 | (4), 0,25, 0,030, 0,05 |
| FlyWire | British / Russian | 82,9 → 86,6 | 92,6 | (4), 0,25, 0,025, 0,43 |
| FlyWire | Bengal / Mau | 83,7 → 85,7 | 90,2 | (4), 0,25, 0,043, 0,49 |

Hiç görülmeyen çiftte ortalama değişim: **+2,3** (rastgele) ve **+2,8** (FlyWire). Evrim tutarlı olarak daha yoğun kod
(%18-25, arama sınırında), yavaş öğrenme (0,01-0,07), rastgele devrede KC başına daha çok girdi (10-11) ve çoğu koşuda
dereceli çıkış (0,4-0,9) seçti; hepsi Deney 5'teki ikili kod darboğazını gevşetiyor.

### Deney 7. Kanal sayısı (rastgele devre, varsayılan ayar)

| Görev | 56 PCA | 128 PCA | 256 PCA | 512 (çiftlerde ham CLIP) | LR (56) |
| --- | --- | --- | --- | --- | --- |
| Pit bull / Staffordshire | 79,6 | 73,6 | 63,3 | 84,6 | 86,3 |
| Birman / Ragdoll | 80,6 | 76,4 | 64,6 | 85,7 | 87,7 |
| British / Russian | 85,5 | 80,2 | 68,7 | 88,8 | 92,6 |
| Bengal / Mau | 85,5 | 82,6 | 71,5 | 86,2 | 90,2 |
| Kedi / köpek, zor (PCA 2..N+1) | 75,0 | 69,3 | 62,7 | 55,0 | 56,9 |

PCA kanalı artırmak bozuyor: arka bileşenler çoğunlukla gürültü ama aynı aralığa ölçekleniyor ve her KC girdilerini
eşit tartıyor; ortak ölçekle düşüşün çoğu kayboldu. Ham CLIP boyutları iyileştirdi.

### Deney 8. Kısa video kapakları (MicroLens-100k)

9.870 video; etiket = ay içinde en çok / en az izlenen çeyrek (4.940 / 4.930).

| Kol | Rastgele bölme (5 tohum) | Zamana göre bölme |
| --- | --- | --- |
| rastgele devre (ham 512) | 68,6 ± 0,8 | 67,0 |
| rastgele devre (56 PCA) | 67,0 ± 1,3 | 62,5 |
| FlyWire (56, sıralı) | 68,6 ± 0,9 | 67,8 |
| LR (56) | 71,8 ± 0,8 | 71,5 |
| SVM (56) | 72,3 ± 1,0 | 70,8 |
| LR (ham 512) | 72,0 ± 0,8 | 71,1 |

**8b.** Eski %80'de gen düzeyinde evrim yeni videolarda sonucu kötüleştirdi (rastgele 512: 67,6 → 60,6; FlyWire 56:
67,8 → 64,9). Evrim 2.250 fotoğraflık alt kümelerde koşuldu; orada hızlı öğrenme (η 0,20-0,28) iyi, 7.896 fotoğrafın
tamamında aynı η doygunluk yaratıyor.

### Deney 9. Tek bir kanalın YouTube thumbnail'ları

A: yalnız 2024-26 (117 video), etiket = 3 yılın ortancasının üstü, 5 katlı çapraz doğrulama × 20. B: 2020-26 (375
video), etiket = merkezli 31 videoluk kayan ortancanın üstü, en eski 300 eğitim / en yeni 75 test.

| Kol | A | A, karışık %95 | B | B, karışık %95 |
| --- | --- | --- | --- | --- |
| rastgele devre (ham 512) | **64,7 ± 2,6** | 58,2 | **61,6 ± 4,4** | 57,3 |
| rastgele devre (56) | 60,4 ± 3,3 | 58,1 | 57,9 ± 3,4 | 57,4 |
| FlyWire (56) | 62,4 ± 2,7 | 56,5 | 60,0 | 58,7 |
| LR (ham 512) | 62,5 ± 1,9 | 59,1 | 61,3 | 58,7 |
| LR (56) | 59,3 ± 2,2 | 58,2 | 54,7 | 58,7 |
| SVM (56) | 62,6 ± 2,7 | 59,0 | 60,0 | 60,0 |
| çoğunluk | 50,4 | | 52,0 | |

Aynı bölmelerde sinek 20 tekrarın 12'sinde LR'nin önünde (ortalama +2,2 puan): gürültü sınırında.

### Deney 10. "Bağımlı sinek" (telefonun ortalama ödülü 0,2'de sabit)

Son 10.000 adım, 20 tohum:

| Belirsizlik | Beyin | Yemek | Telefon | Ort. açlık | Aç halde telefon | Ölen sinek |
| --- | --- | --- | --- | --- | --- | --- |
| yok (p = 1) | hepsi aynı | 20,0 ± 0,9 | 47,1 ± 2,0 | 0,095 ± 0,006 | 0,0 | 0/20 |
| p = 0,5 | A | 20,9 ± 0,7 | 45,2 ± 1,0 | 0,090 ± 0,003 | 0,0 | 0/20 |
| p = 0,5 | B, k = 1 | 15,8 ± 0,7 | 55,8 ± 1,4 | 0,121 ± 0,006 | 0,0 | 0/20 |
| p = 0,2 | A | 22,1 ± 1,0 | 43,5 ± 1,3 | 0,086 ± 0,004 | 0,0 | 0/20 |
| p = 0,2 | B, k = 1 | 12,6 ± 0,7 | 63,9 ± 1,9 | 0,158 ± 0,011 | 0,3 ± 0,6 | 1/20 |
| p = 0,05 | A | 22,4 ± 1,0 | 42,9 ± 1,3 | 0,085 ± 0,004 | 0,0 | 0/20 |
| p = 0,05 | B, k = 0,5 | 12,7 ± 0,7 | 63,4 ± 1,8 | 0,155 ± 0,007 | 0,1 ± 0,1 | 0/20 |
| p = 0,05 | B, k = 1 | **8,1 ± 0,5** | **75,9 ± 1,3** | **0,263 ± 0,018** | **6,2 ± 2,8** | **9/20** (13 ölüm) |

H1 (yalnız tahmin hatası bağımlılık yaratmaz) ve H2 (belirsizlik dopaminiyle yemek, belirsizlikle doza bağlı düşer)
tuttu. Belirsizlik yoksa üç beyin aynı. Etkiyi yaratan mekanizmayı biz koyduk.

### Deney 11. Ekran başında besleme, sonra yemeği uzaklaştırma

Faz 1 (0-20 bin adım) Deney 10 gibi, p = 0,05; faz 2 (20-30 bin) yemek telefonun yanında, yerken karışık ipucu; faz 3
(30-40 bin) yemek D adım uzakta. 20 tohum (yalnız ortalamalar saklandı). Değerler: ekranda beslenen / kontrol.

| Beyin | D | İlk yemeğe adım | O anki açlık | İlk 2.000 adımda ölüm | Faz 3 açlık | Faz 3 ölüm |
| --- | --- | --- | --- | --- | --- | --- |
| A | 20 | 79 / 36 | 0,20 / 0,16 | 0 / 0 | 0,087 / 0,086 | 0 / 0 |
| A | 40 | 99 / 46 | 0,24 / 0,18 | 0 / 0 | 0,120 / 0,118 | 0 / 0 |
| B | 20 | **342** / 138 | 0,55 / 0,44 | **11** / 2 | 0,284 / 0,263 | 21 / 10 |
| B | 40 | **362** / 156 | 0,59 / 0,48 | **12** / 2 | 0,305 / 0,291 | 15 / 8 |

Önceden yazılan mekanizma (telefonun değeri artar) tutmadı: faz 2 sonunda telefonun değeri 0,549'a karşı 0,558. Bunun
yerine yemeğin değeri düştü: faz 2'de yemek yerken ortalama dopamin B beyninde −0,067 (kontrol +0,006).

### Deney 12. Telefon ödülleri gerçek akıştan (KuaiRand)

| Akış (`tab=1`) | Geçilen | Geçerli izleme | Uzun izleme | Beğeni/takip/yorum/paylaşım | İzlenme oranı ort. (medyan) |
| --- | --- | --- | --- | --- | --- |
| rastgele | 82,1 | 17,7 | 8,5 | 0,56 | 0,227 (0,037) |
| algoritma | 49,8 | 49,8 | 35,2 | 2,39 | 0,420 (0,136) |

Kaydırma başına telefon ödülü = ilgili akıştan çekilen bir izlenme oranı (en çok 3). Algoritma akışı ortalamayı
yaklaşık iki katına çıkarıyor (0,420 / 0,227), standart sapma neredeyse aynı (0,58 / 0,57).

**12a** (son 10.000 adım, 20 tohum, ortalamalar):

| Telefon | Beyin | Yemek | Telefon | Ort. açlık | Aç halde telefon | Ölen sinek | Ölüm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| kumar makinesi (ort. 0,2) | A | 22,4 | 42,9 | 0,085 | 0 | 0/20 | 0 |
| kumar makinesi | B | 8,1 | 75,9 | 0,263 | 6,2 | 9/20 | 13 |
| rastgele akış (0,227) | A | 21,9 | 43,4 | 0,086 | 0 | 0/20 | 0 |
| rastgele akış | B | 6,9 | 79,4 | 0,336 | 15,8 | 14/20 | 34 |
| algoritma akışı (0,420) | A | 14,8 | 57,9 | 0,131 | 0,1 | 0/20 | 0 |
| algoritma akışı | B | **4,7** | **85,9** | **0,420** | **30,6** | **19/20** | **137** |
| sabit 0,227 | A ve B | 18,3 | 50,3 | 0,104 | 0 | 0/20 | 0 |
| sabit 0,420 | A ve B | 10,7 | 68,4 | 0,185 | 0,6 | 0/20 | 0 |

**12b** (Deney 11'in tekrarı, B beyni, yemek 20 adım uzakta; ekranda beslenen / kontrol): ilk yemeğe adım 342 / 138
(kumar makinesi), 634 / 120 (rastgele akış), 1.562 / 334 (algoritma akışı), 142 / 106 (sabit 0,420); ilk 2.000 adımda
ölüm 11 / 2, 26 / 7, 53 / 20, 0 / 1.

**12c, ödül ölçeği** (B beyni; yemek payı / ölüm):

| Ölçek | Rastgele akış | Sabit, aynı ort. | Algoritma akışı | Sabit, aynı ort. |
| --- | --- | --- | --- | --- |
| ×0,5 | 12,7 / 1 | 26,3 / 0 | 10,7 / 2 | 19,3 / 0 |
| ×1 | 6,9 / 34 | 18,3 / 0 | 4,7 / 137 | 10,7 / 0 |
| ×2 | 0,2 / 396 | 9,9 / 1 | 0,2 / 394 | 1,2 / 335 |

×0,5 ve ×1'de sağlam: B beyninde belirsizlik, aynı ortalamalı sabit telefona göre yemeği yaklaşık yarıya indiriyor.
Sağlam olmayan: ölüm sayıları ve algoritma akışının kumar makinesine göre sıralaması (Bölüm 5). ×2'de belirsizlik ile
yüksek ortalama artık ayrılamıyor.

### Deney 13. Kişisel "izler miyim?" sineği

Bir kişinin Instagram Reels kaydırırken aldığı iki ekran kaydı; kesik 4 bölüm ve Reels olmayan 1 kart çıkınca 228 Reels
(85 + 143). Girdi: kaydırma oturduktan 0,3 sn sonraki kırpılmış karenin CLIP vektörü. Etiket: içerik süresi (2x hızda
geçen süre iki kat) ≥ eşik. 55 Reels'te "Sponsorlu" işareti var; şablon eşlemeyle bulundu, modellere hiç verilmedi.
Gruplu 5 katlı çapraz doğrulama × 20; etiketler kayıt içinde karıştırıldığı için karışık AUC tavanı 50 değil, %57-63.

| Eşik | Çoğunluk | Sinek | Sinek (dengeli) | LR | Karışık %95 (LR başarı) | Sinek AUC | Dengeli AUC | LR AUC | Karışık AUC %95 | Reklam kuralı |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 sn | 71,9 | 71,9 ± 0,0 | 83,6 ± 0,8 | **86,6 ± 0,6** | 72,4 | 86,2 ± 0,9 | 86,0 ± 1,0 | 86,0 ± 0,8 | 60,2 | 91,7 |
| **3 sn** | 55,3 | 56,5 ± 1,7 | **63,8 ± 1,6** | **63,6 ± 1,2** | 57,0 | 68,3 ± 1,9 | 68,4 ± 1,9 | **70,7 ± 1,1** | 57,3 | 68,9 |
| 5 sn | 66,2 | 66,2 ± 0,0 | 60,0 ± 2,7 | 63,9 ± 1,4 | 67,1 | 62,9 ± 2,0 | 65,0 ± 2,3 | 66,5 ± 1,7 | 59,8 | 66,2 |
| 10 sn | 79,8 | 79,8 ± 0,0 | 69,5 ± 2,0 | 79,8 ± 0,2 | 80,3 | 60,1 ± 3,5 | 69,9 ± 3,0 | 72,0 ± 1,6 | 62,6 | 79,8 |

Yalnız "Sponsorlu" işaretine bakan kural (3 sn'de %68,9) bütün modellerden iyi. 55 reklamın hiçbiri 3 sn izlenmedi ve
reklam kırpılmış ilk kareden okunabiliyor (LR %95,2, çoğunluk %75,9). Reklamlar çıkınca (173 Reels) her eşikte her kol
karışık etiket tavanının altında kaldı (3 sn: AUC sinek 50,3 ± 3,1, dengeli sinek 48,5 ± 3,2, LR 51,5 ± 2,8; tavan
60,2) ve öğrenme eğrileri 20'den 138 eğitim Reels'ine kadar %50 civarında düz kaldı. Sınıflar dengesizken sineğin kararı
çoğunluk sınıfına kayıyor, sıralama bilgisi (AUC) kalıyor; aynı devreye sınıfları dengelenmiş bir eğitim dizisi
verilince başarı LR'ye eşit (+0,2 ± 2,0 puan), AUC 1-2 puan geride.

## 5. Sınırlar ve geri çekilen iddialar

- **Sinek beyni değil.** Devre birkaç yüz satır; yalnız zayıflatan kural, havuzlanmış MBON'lar ve "en güçlüler kazanır"
  APL dahil her mekanizmayı biz seçtik. Görüntü vektörleri koku değil; her FlyWire sonucu görüntü kanallarının
  glomerüllere nasıl verildiğine bağlı.
- **Bağımlılık varsayıldı, keşfedilmedi.** B beynindeki belirsizlik terimi bizim varsayımımız; A beyninde bu davranış
  hiç çıkmadı. Dünya, ödül ölçeği (tam izlenen video = tam açken yemek) ve k değerleri koşulardan önce seçilmiş keyfi
  kararlar. KuaiRand ödülleri bağımsız çekildi (akışın sırası korunmadı); `tab=1`'in Reels benzeri tek sütunlu akış
  olduğu belgede yazmıyor (doğrulanmadı).
- **Küçük etkiler.** Farkların çoğu tohum sapmasının içinde; tek bölmeli sonuçlar (zamana göre, kayıtlar arası) zayıf
  kanıt. Deney 13 tek kişi, iki gün, 228 Reels.
- **Geri çekilen ya da zayıflatılan iddialar:**
  - "Algoritma akışı kumar makinesinden tehlikeli" (12, H9): ödül ölçeği ×0,5'te tersine döndü (12c).
  - "20 sinekten 19'u öldü": yalnız ×1 ölçekte; ×0,5'te 20'de 2 (12c).
  - "Az veride sinek en az lojistik regresyon kadar iyi" (9): Deney 13'te tutmadı.
  - "Evrim devreyi iyileştiriyor" (6a-6c): doğrulama setinin ezberi; 6d ödül istismarıydı. Yalnız 6e genelleşti.
  - FlyWire farkını homeostaz açıklar (4.3): tutmadı.
  - Ekran başında beslemek telefonu değerli yapar (11, H5'in mekanizması): tutmadı; onun yerine yemeğin değeri düştü.
    Uzaklığın etkisi (H6): zayıf.
  - "Kedilerin çoğu kafeste" (3.1): 8 fotoğraftan izlenim; ölçüm doğrulamadı.
- `*_tani.txt` dosyaları, betikleri repoda olmayan ek tanı koşularının çıktıları.

## 6. Yeniden üretilebilirlik

**Kurulum** (Python 3.12.15 ile denendi):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # çekirdek: deneyler, testler, gösterim, indir.py
pip install -r requirements-clip.txt     # isteğe bağlı: CLIP (torch, open_clip_torch), yt-dlp, pygame
python -m pytest                         # depo kökünden
```

Yalnız `requirements.txt` ile, indirme yapmadan: 177 geçti, 16 atlandı (~16 sn). Atlanan testler eksik dosyayı ya da paketi yazar (kedi/köpek
bekçi testleri ve gösterim kontrolleri, MicroLens gösterim görevi, `yt-dlp`, `pygame`).

**İndirmesiz çalışanlar**

| Deney | Komut | Veri | Süre | Temiz kopyada yeniden koşu |
| --- | --- | --- | --- | --- |
| 1 | `python deney_sahte.py` | yok | 31 sn | tablo `SONUCLAR.md` 1 ile aynı |
| 5 | `python deney_irk.py` | Oxford-IIIT Pet + FlyWire (repoda) | 34 sn | `5_irk.json` bayt bayt aynı |
| 6a-6e | `deney_evrim.py --pilot`, `deney_evrim_genel.py`, `deney_evrim_bdb.py`, `deney_evrim2.py [--sadece-dogruluk]` | aynı | uzun (6b: 6 paralel işlemle 44 dk) | koşulmadı |
| 10 | `python deney_bagimlilik.py` | yok | 37 sn | `10_bagimlilik.json`, `.png`, `10_ornek_iz.npz` bayt bayt aynı |
| 11 | `python deney_besleme.py` | yok | ~31 sn (özgün koşu) | koşulmadı |
| 12 | `python deney_algoritma.py` | KuaiRand (repoda) | 110 sn | `12_algoritma.json`, `.png` bayt bayt aynı |
| 12c | `python deney_olcek.py` | KuaiRand (repoda) | ölçülmedi | koşulmadı |
| 13 | `python deney_kisisel.py`, sonra `python kisisel_grafik.py` | kişisel set (repoda) | birkaç saat (ilk bölüm, 4 eşik: 33 dk) | `13_kisisel.json` ilk bölümü aynı (kalanı koşulmadı); `13_kisisel.png` bayt bayt aynı |
| gösterim | `python -m gosterim.sunucu` → http://127.0.0.1:8765 | Oxford-IIIT Pet + FlyWire (repoda) | ~3 sn'de hazır | — |

Her deney betiği `sonuclar/` altındaki kendi dosyasının üzerine yazar; `git diff sonuclar/` farkı gösterir. Süreler
fansız bir dizüstünde ölçüldü; betikler en fazla 2 işlem kullanır.

**İndirme isteyenler** (`indir.py`; ayrıntı `VERI.md`)

| Deney | Komut |
| --- | --- |
| 3.2-3.5, 4.2, 4.3, 7, `simulasyon.py`, gösterimde kedi/köpek görevi | `python indir.py kedi-kopek` (722 MB, sonra CLIP) |
| gösterimdeki ırk görevlerinin fotoğrafları | `python indir.py pets` (234 MB) |
| `veri/kuairand/oduller.npz`'yi yeniden üretmek | `python indir.py kuairand` (47 MB), sonra `python kuairand_oduller.py` |
| `veri/flywire/mb_sag.npz`'yi yeniden üretmek | FlyWire girişi gerekir; `python indir.py flywire` adımları yazar |
| 8, 8b | MicroLens-100k, elle (`VERI.md` 4) |
| 9 | YouTube toplama, elle (`VERI.md` 6) |

2026-12-02'de temiz bir kopyada denendi: `python indir.py kuairand` ve ardından `python kuairand_oduller.py`,
`veri/kuairand/oduller.npz` dizilerini birebir yeniden üretti. Hugging Face indirmeleri uçtan uca koşulmadı;
sabitlenen sürümlerin deneyde kullanılan dosyalarla aynı SHA-256'lı dosyaları verdiği denetlendi.

**Gösterim** (`gosterim/`, kanıt olarak kullanılmadı): tarayıcıda 3D FlyWire mushroom body'si, rastgele ve FlyWire
devreleri ile evrimli sürümleri arasında geçiş ve ayrılmış test fotoğraflarıyla "kendin dene". İndirme yapmadan ırk
çifti görevleri yer tutucu küçük resimlerle çalışır; kedi/köpek ve Reels görevleri, onları açan komutla birlikte
"veri yok" diye listelenir. Kendi fotoğrafını yüklemek `requirements-clip.txt` ister (ilk yüklemede ~605 MB CLIP
ağırlığı iner); kurulu değilse sayfa kurulum komutunu gösterir.

**Kendi Reels setin.** `reels_*.py` ve `kisisel_*.py` bir telefon ekran kaydını Deney 13 setine çevirir; bkz.
`veri/kisisel/OKU.md`. Boru hattı 540 × 1206 çözünürlükte Türkçe Instagram arayüzüne göre ayarlı ve `ffmpeg` ister.

## 7. Veri ve lisanslar

- **Kod** (`*.py`, `tests/`, `gosterim/`): MIT (`LICENSE`).
- **Metinler ve bizim sonuç dosyalarımız** (`README*.md`, `SONUCLAR.md`, `VERI.md`, FlyWire türevleri dışında
  `sonuclar/`): CC BY 4.0, atıf "Kadir Aktaş, sinek-beyni".
- **Repodaki veri türevleri** (`veri/LICENSE-DATA.md`): Oxford-IIIT Pet vektörleri ve KuaiRand izlenme oranları CC BY-SA
  4.0; FlyWire türevleri CC BY-NC 4.0 (FlyWire kılavuzu ile Zenodo kaydı çelişiyor; katı olan uygulandı: ticari
  olmayan kullanım, atıfla); kişisel Reels sayıları CC BY 4.0.
- **Dağıtılmayanlar:** kedi/köpek fotoğrafları ve vektörleri (lisans "unknown"), MicroLens'ten hiçbir şey (ikinci
  dağıtım yasak), YouTube thumbnail'ları, ham FlyWire / Oxford-IIIT Pet / KuaiRand dosyaları ve kişisel kayıtların hiçbir
  karesi ya da videosu.

## 8. Dosya haritası

| Yol | İçerik |
| --- | --- |
| `devre.py`, `koku.py`, `kollar.py` | devre ve öğrenme kuralı; CLIP → koku; iki standart kol |
| `flywire.py`, `gercek_devre.py` | FlyWire tabloları → sağ mushroom body devresi |
| `evrim.py`, `evrim2.py` | kablo düzeyinde ve gen düzeyinde evrim |
| `bagimlilik.py` | yiyecek arama dünyası (Deney 10-12) |
| `deney_*.py` | her deneyin betiği |
| `indir.py`, `veri_hazirla.py`, `clip_cikar.py`, `pets_clip.py`, `microlens_clip.py`, `kuairand_oduller.py`, `youtube_topla.py`, `youtube_clip.py` | veri indirme ve hazırlama |
| `reels_*.py`, `kisisel_*.py` | ekran kaydı → kişisel set ve Deney 13 |
| `gosterim/` | tarayıcı gösterimi (deney kodunu okur, sonuç yazmaz) |
| `veri/` | paylaşılan sayısal türevler (`veri/LICENSE-DATA.md`) |
| `sonuclar/` | sonuçlar: `*.json` ham, `*_cikti.txt` ekran çıktısı, `*_tani.txt` tanı koşuları, `*.png` grafikler |
| `SONUCLAR.md` | laboratuvar defteri: her ayar, sayı, gözlem ve geri çekilen iddia |
| `VERI.md` | veri setleri, sürümler, lisanslar, indirme |
| `tests/` | birim testleri ve bekçi testleri |

Kodun ve analizlerin büyük kısmı bir yapay zekâ kod asistanıyla birlikte yazıldı; kararlar ve yorumlar `SONUCLAR.md`'de
kayıtlı.

## 9. Kaynaklar

Biyoloji ve kuram

- Aso, Y., Hattori, D., Yu, Y., et al. (2014a). The neuronal architecture of the mushroom body provides a logic for associative learning. *eLife* 3, e04577. https://doi.org/10.7554/eLife.04577
- Aso, Y., Sitaraman, D., Ichinose, T., et al. (2014b). Mushroom body output neurons encode valence and guide memory-based action selection in *Drosophila*. *eLife* 3, e04580. https://doi.org/10.7554/eLife.04580
- Caron, S. J. C., Ruta, V., Abbott, L. F., Axel, R. (2013). Random convergence of olfactory inputs in the *Drosophila* mushroom body. *Nature* 497, 113-117. https://doi.org/10.1038/nature12063
- Dasgupta, S., Stevens, C. F., Navlakha, S. (2017). A neural algorithm for a fundamental computing problem. *Science* 358, 793-796. https://doi.org/10.1126/science.aam9868
- Fiorillo, C. D., Tobler, P. N., Schultz, W. (2003). Discrete coding of reward probability and uncertainty by dopamine neurons. *Science* 299, 1898-1902. https://doi.org/10.1126/science.1077349
- Hige, T., Aso, Y., Modi, M. N., Rubin, G. M., Turner, G. C. (2015). Heterosynaptic plasticity underlies aversive olfactory learning in *Drosophila*. *Neuron* 88, 985-998. https://doi.org/10.1016/j.neuron.2015.11.003
- Lin, A. C., Bygrave, A. M., de Calignon, A., Lee, T., Miesenböck, G. (2014). Sparse, decorrelated odor coding in the mushroom body enhances learned odor discrimination. *Nature Neuroscience* 17, 559-568. https://doi.org/10.1038/nn.3660
- Schultz, W., Dayan, P., Montague, P. R. (1997). A neural substrate of prediction and reward. *Science* 275, 1593-1599. https://doi.org/10.1126/science.275.5306.1593

Bağlantı haritası

- Dorkenwald, S., et al. (2024). Neuronal wiring diagram of an adult brain. *Nature* 634, 124-138. https://doi.org/10.1038/s41586-024-07558-y
- Schlegel, P., et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature* 634, 139-152. https://doi.org/10.1038/s41586-024-07686-5
- Zheng, Z., et al. (2018). A complete electron microscopy volume of the brain of adult *Drosophila melanogaster*. *Cell* 174, 730-743.e22. https://doi.org/10.1016/j.cell.2018.06.019
- FlyWire Codex: https://codex.flywire.ai ; http://dx.doi.org/10.13140/RG.2.2.35928.67844

Veri setleri ve modeller

- Elson, J., Douceur, J. R., Howell, J., Saul, J. (2007). Asirra: a CAPTCHA that exploits interest-aligned manual image categorization. *Proc. 14th ACM CCS*, 366-374. https://doi.org/10.1145/1315245.1315291
- Parkhi, O. M., Vedaldi, A., Zisserman, A., Jawahar, C. V. (2012). Cats and dogs. *IEEE CVPR 2012*, 3498-3505. https://doi.org/10.1109/CVPR.2012.6248092
- Ni, Y., Cheng, Y., Liu, X., Fu, J., Li, Y., He, X., Zhang, Y., Yuan, F. (2023). A content-driven micro-video recommendation dataset at scale. arXiv:2309.15379.
- Gao, C., Li, S., Zhang, Y., Chen, J., Li, B., Lei, W., Jiang, P., He, X. (2022). KuaiRand: an unbiased sequential recommendation dataset with randomly exposed videos. *CIKM '22*, 3953-3957. https://doi.org/10.1145/3511808.3557624
- Ilharco, G., et al. (2021). OpenCLIP. Zenodo. https://doi.org/10.5281/zenodo.5143773
- Cherti, M., et al. (2023). Reproducible scaling laws for contrastive language-image learning. *CVPR 2023*, 2818-2829. https://doi.org/10.1109/CVPR52729.2023.00276

## Teşekkür

FlyWire ekibine ve topluluğuna; KuaiRand, MicroLens, Oxford-IIIT Pet ve Asirra setlerini hazırlayanlara; OpenCLIP ve
LAION ekiplerine.

Video: https://youtu.be/1jTs3VNdQcA
