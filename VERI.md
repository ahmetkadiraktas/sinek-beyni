# Veri

Repoda yalnız paylaşılabilen **sayısal türevler** var; ham veri (fotoğraflar, bağlantı tabloları, izleme kayıtları,
ekran kayıtları) yok. Türevlerin lisansı kodun MIT lisansından ayrıdır: `veri/LICENSE-DATA.md`. Paylaşılamayan veri
resmî kaynağından indirilip hazırlanır; bunun için tek komut `indir.py`.

Bütün komutlar depo kökünden çalıştırılır. Lisans ve adres bilgileri 2026-12-02'de resmî sayfalardan kontrol edildi;
kontrol edilemeyenler "doğrulanmadı" diye işaretli.

## Repoda olan türevler

| Dosya | Boyut | Kaynak | Lisans | Nasıl yeniden üretilir |
| --- | --- | --- | --- | --- |
| `veri/pets/clip.npz` | 15 MB | Oxford-IIIT Pet | CC BY-SA 4.0 | `python indir.py pets` + `python pets_clip.py` |
| `veri/kuairand/oduller.npz` | 5 MB | KuaiRand-Pure | CC BY-SA 4.0 | `python indir.py kuairand` + `python kuairand_oduller.py` |
| `veri/flywire/mb_sag.npz` | 1,2 MB | FlyWire FAFB v783 | CC BY-NC 4.0 | FlyWire tabloları (giriş gerekir) + `python flywire.py` |
| `gosterim/onbellek/yapi_gercek.json`, `yapi_bizim.json`, `kc_sinaps.npz` | 1,8 MB | FlyWire | CC BY-NC 4.0 | `coordinates.csv.gz` varken gösterim ilk açılışta yazar; `python -m gosterim.kc_sekli` |
| `sonuclar/evrim/*gercek*.npz` | 0,3 MB | FlyWire (Deney 6 evrim çıktısı) | CC BY-NC 4.0 | `deney_evrim_genel.py`, `deney_evrim_bdb.py` |
| `veri/kisisel/clip.npz`, `reels.csv`, `dislananlar.csv`, `sablon/*.png`; `sonuclar/13_isaretler.csv` | 4,1 MB | yazarın iki ekran kaydı (Deney 13) | CC BY 4.0 | yeniden üretilemez (ham kayıt paylaşılmıyor); kendi kaydınla: `veri/kisisel/OKU.md` |

## Hangi deney hangi veriyle çalışır

| Deney | Betik | Gereken | İndirme |
| --- | --- | --- | --- |
| 1 | `deney_sahte.py` | yok | yok |
| 3.2-3.5 | `koku_haritasi.py`, `deney_kedi_kopek.py`, `deney_ayar.py`, `deney_toparlanma.py`, `simulasyon.py` | `veri/clip.npz` | `python indir.py kedi-kopek` |
| 4.2, 4.3 | `deney_flywire.py`, `deney_uc_yontem.py` | `veri/clip.npz` + `mb_sag.npz` (repoda) | `python indir.py kedi-kopek` |
| 5 | `deney_irk.py` | `veri/pets/clip.npz` + `mb_sag.npz` (repoda) | yok |
| 6a-6e | `deney_evrim.py`, `deney_evrim_genel.py`, `deney_evrim_bdb.py`, `deney_evrim2.py` | aynı (repoda) | yok (uzun sürer) |
| 7 | `deney_kanal.py` | ırk çiftleri + `veri/clip.npz` | `python indir.py kedi-kopek` |
| 8, 8b | `deney_reels_kapak.py`, `deney_reels_evrim.py` | `veri/microlens/clip.npz` | elle (aşağıda 4) |
| 9 | `deney_youtube.py` | `veri/youtube/orkunisitmak/clip.npz` | elle (aşağıda 6) |
| 10, 11 | `deney_bagimlilik.py`, `deney_besleme.py` | yok | yok |
| 12, 12c | `deney_algoritma.py`, `deney_olcek.py` | `veri/kuairand/oduller.npz` (repoda) | yok |
| 13 | `deney_kisisel.py`, `kisisel_grafik.py` | `veri/kisisel/` (repoda) | yok |
| gösterim | `python -m gosterim.sunucu` | ırk çiftleri ve FlyWire yapısı repoda | kedi/köpek görevi: `indir.py kedi-kopek`; ırk fotoğrafları: `indir.py pets`; Reels görevi: MicroLens elle |

CLIP vektörü hesaplayan betikler (`clip_cikar.py`, `pets_clip.py`, `microlens_clip.py`, `youtube_clip.py`,
`kisisel_clip.py`) ve gösterimde kendi fotoğrafını yükleme `pip install -r requirements-clip.txt` ister; model
ağırlıkları (~605 MB) ilk çalıştırmada otomatik iner.

## `indir.py`

```bash
python indir.py kedi-kopek   # cats_vs_dogs parquet (~722 MB) -> veri/kedi, veri/kopek, veri/clip.npz (CLIP gerekir)
python indir.py pets         # Oxford-IIIT Pet parquet (~234 MB) -> veri/pets/data (gösterimdeki fotoğraflar)
python indir.py kuairand     # KuaiRand-Pure.tar.gz (~47 MB) -> veri/kuairand/KuaiRand-Pure
python indir.py flywire      # giriş gerektirir: yalnız adımları yazar
```

Hugging Face dosyaları deneyde kullanılan sürüme sabitlenir ve SHA-256 ile denetlenir (özetler deneyde kullanılan yerel
dosyalardan hesaplandı ve Hugging Face'teki LFS özetleriyle aynı); KuaiRand MD5 ile. Repodaki türevlerin üzerine
yazılmaz; yeniden üretmek için ekrana yazılan komut elle çalıştırılır.

Denendi (2026-12-02, temiz kopya): `python indir.py kuairand` (53 sn) + `python kuairand_oduller.py` repodaki
`oduller.npz` dizilerini birebir verdi. `kedi-kopek` ve `pets` indirmeleri uçtan uca koşulmadı (doğrulanmadı); sabitlenen
sürümdeki dosyaların SHA-256'sı deneyde kullanılan dosyalarla aynı (Hugging Face üst verisinden denetlendi).

## 1. Kedi / köpek: `microsoft/cats_vs_dogs` (repoda yok)

- **Ne:** 23.410 kedi ve köpek fotoğrafı (Asirra CAPTCHA setinden). Deney tohum 0 ile 500 kedi + 500 köpek kullanır.
- **Adres:** https://huggingface.co/datasets/microsoft/cats_vs_dogs (sürüm `b5ae3589…`,
  `data/train-0000{0,1}-of-00002.parquet`)
- **Lisans:** Hugging Face kartında "unknown". Bu yüzden ne fotoğraflar, ne CLIP vektörleri (`veri/clip.npz`), ne de
  fotoğraf içeren grafikler repoda.
- **Atıf:** Elson, J., Douceur, J. R., Howell, J., Saul, J. (2007). Asirra: a CAPTCHA that exploits interest-aligned
  manual image categorization. *Proc. 14th ACM CCS*, 366-374. https://doi.org/10.1145/1315245.1315291
- **Hazırlama:** `python indir.py kedi-kopek` = indirme + `python veri_hazirla.py` (→ `veri/kedi/`, `veri/kopek/`,
  `veri/ornekler.jpg`) + `python clip_cikar.py` (→ `veri/clip.npz`). Grafik için ayrıca `python koku_haritasi.py`.

## 2. Oxford-IIIT Pet (vektörler repoda)

- **Ne:** 37 kedi/köpek ırkı, 7.390 fotoğraf. Deney 5-7'deki benzer ırk çiftleri.
- **Adres:** resmî sayfa https://www.robots.ox.ac.uk/~vgg/data/pets/ ; deneyde kullanılan kopya Hugging Face
  `pcuenq/oxford-pets` (şimdi `enterprise-explorers/oxford-pets`'e yönlendiriyor; aynı dosya, aynı SHA-256).
- **Lisans:** CC BY-SA 4.0 (resmî sayfa; görüntülerin telif hakkı sahiplerinde kalır). `veri/pets/clip.npz` aynı
  lisansla paylaşılıyor.
- **Atıf:** Parkhi, O. M., Vedaldi, A., Zisserman, A., Jawahar, C. V. (2012). Cats and dogs. *IEEE CVPR 2012*,
  3498-3505. https://doi.org/10.1109/CVPR.2012.6248092
- **Repodaki dosya:** `vektorler` (7390, 512) float32, `irklar`, `irk_adlari`, `kopek_mi`, `satir` (parquet satırı).
- **Yeniden üretme:** `python indir.py pets` → `python pets_clip.py`.

## 3. FlyWire, FAFB v783 (türevler repoda, ham tablolar yok)

- **Ne:** Yetişkin meyve sineği beyninin bağlantı haritası (139.255 hücre). Deney yalnız sağ yarımkürenin mushroom
  body devresini kullanır (2.597 Kenyon hücresi, 56 glomerül, 48 MBON).
- **Adres:** https://codex.flywire.ai (Download; giriş ve kullanım şartlarının kabulü gerekir). Statik bağlantı verisi
  ayrıca Zenodo'da: https://zenodo.org/records/10676866
- **Gereken ham dosyalar (`veri/flywire/`):** `classification.csv.gz`, `consolidated_cell_types.csv.gz`,
  `connections_princeton.csv.gz` (deney); `coordinates.csv.gz` (3D gösterim yapısı); `synapse_coordinates.csv.gz`
  (317 MB, yalnız gösterimdeki KC şekli; eski bir kimlik sürümündeydi, v783 ile tam eşleşmedi).
- **Lisans: çelişkili, katı olan uygulandı.** FlyWire atıf kılavuzu (https://flywire.ai/guidelines): "FlyWire's public
  release data is made available under license CC BY-NC 4.0". Zenodo 10676866: CC BY 4.0. Repodaki FlyWire türevleri
  **CC BY-NC 4.0** ile paylaşılıyor: yalnız ticari olmayan kullanım, atıfla.
- **Atıf:**
  - Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain. *Nature* 634, 124-138. https://doi.org/10.1038/s41586-024-07558-y
  - Schlegel, P. et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature* 634, 139-152. https://doi.org/10.1038/s41586-024-07686-5
  - Zheng, Z. et al. (2018). A complete electron microscopy volume of the brain of adult *Drosophila melanogaster*. *Cell* 174(3), 730-743.e22. https://doi.org/10.1016/j.cell.2018.06.019
  - Codex: http://dx.doi.org/10.13140/RG.2.2.35928.67844

  Codex sayfası sinaps tespiti ve nörotransmitter tahmini için ayrıca yöntem makaleleri listeliyor; bunların bu
  projeye uygulanıp uygulanmadığı kontrol edilmedi.
- **Repodaki dosyalar:** `mb_sag.npz`: `pn_kc` (2597×56, glomerül başına sinaps), `kc_mbon` (2597×48), `mbon_grup`,
  `mbon_tip`, `kc_tip`, `glomeruller`. `yapi_gercek.json`: hücre gövdesi konumları ve bağlantı listeleri (görsel).
  `kc_sinaps.npz`: KC başına örneklenmiş sinaps konumları (görsel; şu an hiçbir kod okumuyor).
  `sonuclar/evrim/*gercek*.npz`: evrim sonrası 2597×56 PN→KC matrisleri (hiçbir betik okumuyor; kayıt için).
- **Yeniden üretme:** `python indir.py flywire` adımları yazar; sonra `python flywire.py`.

## 4. MicroLens-100k (repoda hiçbir şey yok)

- **Ne:** 19.738 kısa video; Deney 8 ve 8b yalnız kapak fotoğrafı, izlenme sayısı ve ilk etkileşim zamanını kullanır.
- **Adres:** https://github.com/westlake-repl/MicroLens ; veri sayfası https://recsys.westlake.edu.cn/
- **Lisans:** belirtilmemiş; sayfadaki kural: "It's prohibited to privately modify the dataset and then offer secondary
  downloads." Bu yüzden kapaklar, vektörler ve indirme betiği yok.
- **Gereken dosyalar (`veri/microlens/`):** `MicroLens-100k_covers.zip`, `MicroLens-100k_likes_and_views.txt`,
  `MicroLens-100k_pairs.csv` (sütunlar `user,item,timestamp`), `MicroLens-100k_title_en.csv`; sonra
  `python microlens_clip.py`. `pairs.csv`'nin resmî dosya mı dönüştürülmüş mü olduğu kayıtlı değil (doğrulanmadı).
- **Atıf:** Ni, Y. et al. (2023). A content-driven micro-video recommendation dataset at scale. arXiv:2309.15379.

## 5. KuaiRand-Pure (türev repoda)

- **Ne:** Kuaishou kısa video uygulamasının 2022 Nisan-Mayıs izleme kayıtları; algoritmanın önerdiği akış
  (`log_standard`) ve akışa rastgele sokulan videolar (`log_random`). Deney 12 yalnız `tab=1` izlenmelerinin izlenme
  oranını kullanır.
- **Adres:** https://kuairand.com/ ; dosya https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz
  (47.432.272 bayt, md5 `0820331067a3784d9691136f772b35a7`, Zenodo kaydıyla denetlendi).
- **Lisans:** arşivdeki `LICENSE` CC BY-SA 4.0; Zenodo kaydının üst verisi CC BY 4.0. Katı olan (CC BY-SA 4.0)
  uygulandı; `oduller.npz` aynı lisansla.
- **Atıf:** Gao, C. et al. (2022). KuaiRand: an unbiased sequential recommendation dataset with randomly exposed
  videos. *CIKM '22*, 3953-3957. https://doi.org/10.1145/3511808.3557624
- **Repodaki dosya:** `oduller.npz`: `rastgele` (1.178.025), `algoritma` (223.513) izlenme oranı (izlenen / süre,
  en çok 3), float32.
- **Yeniden üretme:** `python indir.py kuairand` → `python kuairand_oduller.py`.

## 6. YouTube thumbnail'ları, Deney 9 (repoda hiçbir şey yok)

Tek bir kanalın 2020-11 → 2026-10 uzun videoları (thumbnail, izlenme, yükleme tarihi). Thumbnail ve istatistikler
kanal sahibine ve YouTube'a ait; yeniden dağıtılmaz. Toplama: `python youtube_topla.py @orkunisitmak --tarih
--baslangic 2020-11-03` (giriş yapmaz, istekler arasında 3-7 sn bekler; YouTube kullanım şartlarına tabidir), sonra
`python youtube_clip.py orkunisitmak`. İzlenmeler zamanla değiştiği için yeniden toplanan veri birebir aynı olmaz.

## 7. CLIP modeli

- **Model:** OpenCLIP `ViT-B-32`, ağırlık `laion2b_s34b_b79k` (`open_clip_model.safetensors`, 605 MB); `open_clip`
  ilk çalıştırmada indirir.
- **Lisans:** OpenCLIP kodu MIT. Ağırlıkların lisansı ayrıca kontrol edilmedi (doğrulanmadı).
- **Atıf:** Ilharco, G. et al. (2021). OpenCLIP. Zenodo. https://doi.org/10.5281/zenodo.5143773 ; Cherti, M. et al.
  (2023). Reproducible scaling laws for contrastive language-image learning. *CVPR 2023*, 2818-2829.
  https://doi.org/10.1109/CVPR52729.2023.00276

## 8. Kişisel veri, Deney 13 (sayılar repoda)

Bir kişinin iki Reels ekran kaydından çıkarılan 228 Reels'lik set. Repoda yalnız sayılar var (CLIP vektörleri, bölüm
süreleri ve arayüz sinyalleri, reklam işareti puanları); kare, video, hesap adı, açıklama, saat ve dosya yolu yok;
kayıtlar `kayit_1` / `kayit_2`. Ayrıntı, sütunlar ve kendi kaydınla set kurma: `veri/kisisel/OKU.md`.
`SONUCLAR.md` 13'teki "1. kayıt" / "9/…" = `kayit_1`, "2. kayıt" / "11/…" = `kayit_2`.
