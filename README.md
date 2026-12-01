# Sinek beyni

**English summary.** This is a hobby project that builds a small Python model of the fruit fly's olfactory learning circuit (the mushroom body: projection neurons → Kenyon cells → output neurons, with a dopamine-like reward/punishment rule) and feeds it images instead of odors. Images are turned into 512 numbers with CLIP and the "fly" smells those numbers. We compared it with logistic regression and SVM on cats vs. dogs, similar breed pairs, short-video covers (MicroLens-100k) and YouTube thumbnails, plugged in the real right-hemisphere wiring from the FlyWire connectome, tried evolving the wiring, and ran a toy 2D "addicted fly" simulation with reward statistics taken from a real short-video feed (KuaiRand).

It is not a fly brain simulation. We chose the mechanisms ourselves (including the extra "uncertainty dopamine" that makes the fly addicted), image features are not real odors, and many differences are within noise. Every number below comes from `SONUCLAR.md`, which also lists the claims we later retracted. Code comments and documents are in Turkish.

Video: "Bir Sineğin Beynini Reels Bağımlısı Yaptım" (YouTube, Kadir Aktaş kanalı). Bağlantı video yayımlanınca buraya eklenecek. Bu repo o videoda anlatılan deneylerin kodu ve sonuçlarıdır.

## Bu proje ne, ne değil

**Ne:** Meyve sineğinin koku öğrenme devresinin (mushroom body) küçük bir Python modeli. Ona koku yerine görüntü verdik: fotoğraflar CLIP ile 512 sayıya çevrildi, sinek bu sayıları koku gibi "kokladı" ve dopamin benzeri bir ödül/ceza kuralıyla öğrendi. Sonra aynı devreyle basit bir 2D dünyada "Reels bağımlısı sinek" simülasyonu yaptık. 2026 Kasım'ında iki haftada yapılmış bir hobi deneyi.

**Ne değil:**
- Bir sinek beyni simülasyonu değil. Devre birkaç yüz satırlık bir basitleştirme; mekanizmaları biz seçtik.
- Bağımlılık "keşfedilmedi". Belirsizliğe ek dopamin veren mekanizmayı modele biz koyduk; deney yalnız bu varsayımın sonucunu gösteriyor.
- Görüntü kanalları gerçek koku değil. Gerçek FlyWire haritasıyla ilgili her sonuç bu yapay girdiye bağlı.
- Hakemli bir çalışma değil. Küçük farkların çoğu tohumlar arası sapmanın içinde; tablolarda ± ile verdik.

## Devre

`devre.py`, varsayılan ayarlar:

1. **Girdi (PN):** bir "koku" vektörü; her eleman bir kanal, 0-1 arası. Görüntü deneylerinde CLIP vektörü ya PCA ile 50-56 kanala indirilir ya da ham 512 boyut kullanılır.
2. **PN → Kenyon hücresi (KC):** her KC rastgele birkaç kanalı dinler (görüntü deneylerinde 4, ilk deneylerde 7). "Gerçek devre" kolunda bu bağlantılar FlyWire'dan: sağ yarımküre, 2.597 KC, 56 glomerül.
3. **APL / seyreklik:** en güçlü %5 KC ateşler, kalanı susar. Sonuç ikili, seyrek bir kod.
4. **KC → çıkış (MBON):** iki havuz, "yaklaş" ve "kaç". Karar: yaklaş − kaç > 0.
5. **Öğrenme:** ödülde o an ateşleyen KC'lerin "kaç" bağı, cezada "yaklaş" bağı `× (1 − hız)` zayıflar. Kural yalnız zayıflatır. Sinek eğitim setini bir kez koklar.

Her görevde sineğin yanında aynı veriyle eğitimsiz devre, karışık etiket, lojistik regresyon, SVM ve "tavan" (sineğin kendi KC koduna en iyi doğrusal okuma) koşuldu. Koku dönüşümü (PCA, ölçek) yalnız eğitim setinden öğrenildi.

## Deneyler

Sayılar yüzde başarı, aksi yazılmadıkça 20 tohum ortalaması; "±" tohumlar arası standart sapma. Ayrıntılı tablolar, tanı koşuları ve sınırlar için `SONUCLAR.md` (bölüm numaraları aynı; 2. bölüm yok).

**1. Mini devre, sahte veri.** Soru: dopamin kuralı tek başına iki kokuyu ayırmayı öğretir mi? 50 kanal, 2.000 KC, iki prototip koku + gürültü. Eğitilmiş devre %100 (gürültü 0,1) ile %80,4 (gürültü 1,2) arası; eğitimsiz %50,1, karışık etiket %46-48. Betik `deney_sahte.py` (yalnız ekrana yazar).

**3. Kedi / köpek** (`microsoft/cats_vs_dogs`, 500 + 500 fotoğraf).
- 3.2: tek bir kanal (PCA 1) kedi ile köpeği neredeyse tamamen ayırıyor. Grafik `sonuclar/3_2_koku_haritasi.png`; betik `clip_cikar.py`, `koku_haritasi.py`.
- 3.3: sinek %98,1 ±1,1, lojistik %99,6. En bilgili kanal silinince ("zor mod") sinek %71,7 ±3,8, lojistik %56,8, sineğin KC koduna lojistik %84,2, SVM %93,6. Betik `deney_kedi_kopek.py`; `sonuclar/3_3_kedi_kopek.json`.
- 3.4: kaybın kaynağı doygunluk (kural yalnız zayıflattığı için sık yanan hücrelerin iki bağı da sıfıra iniyor). Hız 0,05 + %2 seyreklik + 5.000 KC ile zor mod %82,2 ±3,5. Betik `deney_ayar.py`; `sonuclar/3_4_*`.
- 3.5: biyolojiden esinli iki toparlanma kuralı çok turda sağlamlık getirdi (tam mod %78 → %99) ama zor modda en iyi hâlâ eski kural (%79,3). Betik `deney_toparlanma.py`; `sonuclar/3_5_*`.

**4. Gerçek FlyWire bağlantıları.** Soru: gerçek bağlantı haritası rastgele devreden iyi öğrenir mi? Zor modda rastgele devre %75,4, gerçek harita %69,5. Farkın büyük kısmı CLIP kanallarının glomerüllere nasıl verildiğinden: en bilgili kanalı en çok temsil edilen glomerüle vermek ("sıralı eşleme") tam modda %97,7, tersi %65,9. KC eşiklerini ayarlayan homeostaz tahmini tutmadı. Betik `flywire.py`, `deney_flywire.py`, `deney_uc_yontem.py`; `sonuclar/4_2_*`, `sonuclar/uc_yontem*`.

**5. Benzer ırk çiftleri** (Oxford-IIIT Pet, 4 çift, çift başına ~400 fotoğraf). Sinek %78,6-85,3, lojistik %86,3-92,6: doğal zor görevde sinek 6-8 puan geride. Sinek kendi tavanına 0-3 puan yakın; kayıp öğrenme kuralında değil, seyrek ikili KC kodunda. Betik `deney_irk.py`; `sonuclar/5_irk*`.

**6. Evrim (PN → KC bağlantıları).** Tek tek kablo evrimi doğrulama fotoğraflarında +4,5 / +6,7 puan verdi ama görmediği çiftte +0,02 / −0,06 (ezber, 6a-6c). Güven puanı eklenince evrim öğrenme hızını üst sınıra itti, görmediği çiftte −4,8 / −4,4 (ödül istismarı, 6d). Gen tabanlı evrim, yalnız doğrulukla: görmediği çiftte bizim devre +2,3, gerçek devre +2,8 puan (6e); evrim daha yoğun kod (%18-25) ve yavaş öğrenme seçti. Betik `evrim.py`, `evrim2.py`, `deney_evrim*.py`; `sonuclar/6*`, `sonuclar/evrim/`.

**7. Kanal sayısı.** PCA kanallarını 56'dan 256'ya çıkarmak sineği 15 puana kadar bozuyor (kuyruktaki gürültü eşit ölçekleniyor); ham 512 CLIP boyutu iyileştiriyor (ırk çiftlerinde %84,6-88,8). Betik `deney_kanal.py`; `sonuclar/7_kanal*`.

**8. Reels kapağından izlenme** (MicroLens-100k, 9.870 video, ay içinde en çok / en az izlenen çeyrek). Lojistik %71,8, SVM %72,3, sinek %67,0-68,6 (±1). Reels verisinde evrim kötüleştirdi (%67,6 → %60,6, 8b). Betik `deney_reels_kapak.py`, `deney_reels_evrim.py`; `sonuclar/8_*`, `sonuclar/8b_*`.

**9. YouTube thumbnail'ı kanalın normalini geçer mi** (tek kanal, 117 / 375 video). Sinek %64,7 ±2,6, lojistik %62,5, karışık etiket tavanı %58,2. Sinek 20 tekrarın 12'sinde önde: fark gürültü sınırında. Betik `youtube_topla.py`, `youtube_clip.py`, `deney_youtube.py`; `sonuclar/9_youtube_orkun.json`.

**10. Reels bağımlısı sinek** (2D dünya, yemek ile telefon arası 20 adım). Telefonun ortalama ödülü hep 0,2; değişen yalnız belirsizlik. A beyni (dopamin = yalnız tahmin hatası): belirsizlik bağımlılık yapmıyor. B beyni (telefona ek "belirsizlik dopamini"): en belirsiz telefonda yemek payı %20,0 → %8,1, aç halde telefon %6,2, 20 sineğin 9'u en az bir kez açlıktan öldü. Hipotezler deneyden önce yazıldı. Betik `bagimlilik.py`, `deney_bagimlilik.py`; grafik `sonuclar/10_bagimlilik.png`.

**11. Ekran başında besleme.** Bağımlı sinek bir süre telefonun yanında beslenip sonra yemek uzaklaştırılınca yemeğe 2,3-2,5 kat geç ve daha aç gidiyor (B beyni, 342 / 138 adım); geçişin ilk 2.000 adımında 11-12 ölüm (kontrolde 2). Önceden yazılan mekanizma tutmadı: telefonun değeri artmadı, yemeğin değeri düştü. Betik `deney_besleme.py`; grafik `sonuclar/11_besleme.png`.

**12. Algoritma telefonu** (KuaiRand-Pure izlenme oranları). Gerçek akışta algoritmanın ortalaması rastgele akışın ~2 katı (0,420 / 0,227), belirsizliği neredeyse aynı (0,58 / 0,57). B beyninde algoritma akışı aynı ortalamalı sabit telefona göre yemeği %10,7 → %4,7'ye indirdi. 12c: ödül ölçeği ×0,5 ve ×2 ile tekrarlandı; "belirsizlik yemeği yaklaşık yarıya indiriyor" ×0,5 ve ×1'de korundu, ölüm sayıları ölçeğe çok bağlı çıktı. Betik `kuairand_oduller.py`, `deney_algoritma.py`, `deney_olcek.py`; grafik `sonuclar/12_algoritma.png`, `sonuclar/12c_olcek.json`.

**13. Kişisel sinek** (bir kişinin iki Reels ekran kaydı, 228 Reels; veri ve kod paylaşılmıyor). İlk kareden "3 sn izler mi" tahmininde lojistik AUC %70,7 (karışık etiket tavanı %57,3), ama yalnız "Sponsorlu" yazısına bakan kural %68,9 başarı veriyor: sinyalin neredeyse tamamı reklam tanıma. Reklamlar çıkınca (173 Reels) bütün kollar AUC %48-52, tavanın altında. Sınıflar dengesizken sinek kararı çoğunluğa kayıyor; eğitim dizisi dengelenince başarı lojistikle eşit, AUC 1-2 puan geride. Toplu sonuç: `sonuclar/13_kisisel.*`.

## Öne çıkan bulgular

| Bulgu | Sayı | Deney |
| --- | --- | --- |
| Dopamin kuralı öğreniyor, kontroller şansta | eğitilmiş %98,1; eğitimsiz %50,0; karışık %48,4 | 3.3 |
| KC genişletmesi doğrusal olmayan özellik üretiyor | zor modda sinek %71,7, lojistik %56,8 | 3.3 |
| Tek yönlü kural doygunluğa açık; nazik öğrenme kapatıyor | zor mod %71,7 → %82,2 | 3.4 |
| Doğal ince görevde kayıp temsilde | sinek lojistiğin 6-8 puan gerisinde, tavanına 0-3 puan yakın | 5 |
| Gerçek harita rastgeleden iyi değil; eşleme belirleyici | sıralı eşleme %97,7, ters %65,9 | 4.2 |
| Ham CLIP kanalları PCA'dan iyi | ırk çiftlerinde 512 ham %84,6-88,8, 56 PCA %79,6-85,5 | 7 |
| Kapak izlenme hakkında bilgi taşıyor | en iyi %72,3, sinek %67-69 | 8 |
| Doğru kurgulanan evrim görmediği göreve genelleşiyor | +2,3 / +2,8 puan | 6e |
| B beyninde belirsizlik yemeği yaklaşık yarıya indiriyor | ×1: %18,3 → %6,9 ve %10,7 → %4,7 | 12, 12c |
| Kişisel veride sinyal reklamdan | reklamsız AUC %48-52, tavan %60,2 | 13 |

**Geri çektiklerimiz** (ayrıntı `SONUCLAR.md`): "algoritma kumar makinesinden tehlikeli" (×0,5 ölçekte tersi), "20 sinekten 19'u öldü" (×0,5'te 20'de 2), "sinek az veride en az lojistik kadar iyi" (13'te tutmadı), evrimin 6a-6c'deki "iyileşmesi" (ezber).

## Nasıl çalıştırılır

**Kurulum** (Python 3.12 ile denendi):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`torch` ve `open_clip_torch` yalnız CLIP vektörlerini hazırlamak için gerekir; Deney 1, 10, 11 ve testler onlarsız da çalışır.

**Veri:** repoda üçüncü taraf veri yok. Her setin adresi, lisansı, konacağı klasör ve hazırlayan betik `VERI.md`'de. Deney 1, 10 ve 11 veri istemez.

**Testler** (depo kökünden):

```bash
python -m pytest
```

Veri yokken: 106 test geçer, 19 test "veri yok: veri/... (bkz. VERI.md)" mesajıyla atlanır (yaklaşık 10 sn). Atlananlar bekçi testleri (kayıtlı deney sonuçlarını sabit değerlerle karşılaştırır), gösterim sunucusu ve KuaiRand ödülleri. Gösterim testlerinin hepsi için kedi/köpek fotoğrafları ve Oxford-IIIT Pet parquet dosyası da gerekir.

**Tek deney:**

```bash
python deney_sahte.py            # Deney 1, veri yok, ~30 sn
python deney_bagimlilik.py       # Deney 10, veri yok, ~35 sn; sonuclar/10_bagimlilik.json yeniden yazılır
python deney_kedi_kopek.py       # Deney 3.3, veri/clip.npz gerekir, ~45 sn
python deney_evrim2.py --sadece-dogruluk   # Deney 6e
```

Süreler deneylerin koşulduğu Mac'te ölçüldü; evrim deneyleri en fazla 2 paralel işlemle koşar ve çok daha uzun sürer (6b: 6 paralel işlemle 44 dk). Bu üç deneyin bu repodaki kopyası yeniden koşuldu: Deney 1'in tablosu `SONUCLAR.md` ile aynı, Deney 3.3 ve 10'un JSON çıktıları kayıtlı dosyalarla bayt bayt aynı.

**Gösterim** (isteğe bağlı, deneyin parçası değil): `python -m gosterim.sunucu` → http://127.0.0.1:8765. Tarayıcıda 3D sinek beyni, iki devre arasında geçiş, test fotoğraflarıyla "kendin dene". FlyWire ve fotoğraf verisi gerekir. Gösterimdeki sayılar kanıt olarak kullanılmadı.

## Dosya haritası

| Yol | Ne |
| --- | --- |
| `devre.py` | Mushroom body devresi ve öğrenme kuralı |
| `koku.py`, `kollar.py` | CLIP → koku dönüşümü; iki standart kol (bizim devre, gerçek devre sıralı eşleme) |
| `flywire.py`, `gercek_devre.py` | FlyWire tablolarından sağ mushroom body devresi |
| `evrim.py`, `evrim2.py` | Kablo evrimi ve gen tabanlı evrim |
| `bagimlilik.py` | 2D dünya ve bağımlılık simülasyonu (Deney 10-12) |
| `deney_*.py` | Her deneyin betiği (numaralar yukarıda) |
| `veri_hazirla.py`, `clip_cikar.py`, `pets_clip.py`, `microlens_clip.py`, `kuairand_oduller.py`, `youtube_topla.py`, `youtube_clip.py` | Veri hazırlama (bkz. `VERI.md`) |
| `simulasyon.py`, `koku_haritasi.py`, `sahte_veri.py` | Tek koşuluk görsel simülasyon, koku haritası, sahte veri |
| `gosterim/` | Tarayıcıda 3D gösterim (deneyden ayrı; deney dosyalarını yalnız okur) |
| `sonuclar/` | Deney çıktıları: `<deney>_*.json` ham sonuç, `*_cikti.txt` ekran çıktısı, `*_tani.txt` ek tanı koşuları (bunların ayrı betiği repoda yok), `*.png` grafikler, `evrim/` bizim devrenin evrimleşmiş bağlantıları |
| `tests/` | Birim testleri ve bekçi testleri |
| `SONUCLAR.md` | Bütün sayıların kaynağı; deney deney sonuçlar, sınırlar, geri çekilenler |
| `VERI.md` | Veri setleri, lisanslar, indirme ve hazırlama |

## Kaynaklar ve atıflar

Veri ve modeller (lisanslar ve indirme için `VERI.md`):

- Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain. *Nature* 634, 124-138. https://doi.org/10.1038/s41586-024-07558-y
- Schlegel, P. et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature* 634, 139-152. https://doi.org/10.1038/s41586-024-07686-5
- Zheng, Z. et al. (2018). A Complete Electron Microscopy Volume of the Brain of Adult *Drosophila melanogaster*. *Cell* 174(3), 730-743.e22. https://doi.org/10.1016/j.cell.2018.06.019
- FlyWire Codex: https://codex.flywire.ai , http://dx.doi.org/10.13140/RG.2.2.35928.67844
- Gao, C. et al. (2022). KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos. *CIKM '22*, 3953-3957. https://doi.org/10.1145/3511808.3557624
- Ni, Y. et al. (2023). A Content-Driven Micro-Video Recommendation Dataset at Scale (MicroLens). arXiv:2309.15379
- Parkhi, O. M., Vedaldi, A., Zisserman, A., Jawahar, C. V. (2012). Cats and Dogs. *CVPR 2012*. (Oxford-IIIT Pet)
- Elson, J. et al. (2007). Asirra: A CAPTCHA that Exploits Interest-Aligned Manual Image Categorization. *ACM CCS 2007*. (`microsoft/cats_vs_dogs`)
- Ilharco, G. et al. (2021). OpenCLIP. Zenodo. https://doi.org/10.5281/zenodo.5143773
- Cherti, M. et al. (2023). Reproducible scaling laws for contrastive language-image learning. *CVPR 2023*. arXiv:2212.07143

Fikir kaynakları:

- Fiorillo, C. D., Tobler, P. N., Schultz, W. (2003). Discrete Coding of Reward Probability and Uncertainty by Dopamine Neurons. *Science* 299(5614), 1898-1902. https://doi.org/10.1126/science.1077349 (Deney 10-12'deki "belirsizlik dopamini" fikrinin kaynağı)
- Dasgupta, S., Stevens, C. F., Navlakha, S. (2017). A neural algorithm for a fundamental computing problem. *Science* 358(6364), 793-796. https://doi.org/10.1126/science.aam9868 (sinek koku devresinin seyrek genişletmesini benzerlik aramasında kullanan önceki bir çalışma, "fly hash"; bu fikrin yeni olmadığına örnek)

## Teşekkür

FlyWire ekibine ve topluluğuna, KuaiRand, MicroLens, Oxford-IIIT Pet ve Asirra setlerini hazırlayanlara, OpenCLIP ve LAION ekiplerine. Kodun ve analizlerin büyük kısmı bir yapay zekâ kod asistanıyla birlikte yazıldı; deney kararları ve yorumlar `SONUCLAR.md`'de kayıtlı.

## Lisans

- Kod (`*.py`, `tests/`, `gosterim/`): MIT, bkz. `LICENSE`.
- Metinler ve bizim ürettiğimiz sonuç dosyaları (`README.md`, `SONUCLAR.md`, `VERI.md`, `sonuclar/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.tr). Atıf: "Kadir Aktaş, sinek-beyni".
- Üçüncü taraf veri setleri bu repoda yoktur ve kendi lisanslarına tabidir (bkz. `VERI.md`).
