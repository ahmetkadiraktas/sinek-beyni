# Veri

Bu repoda üçüncü taraf veri yok. Fotoğraflar, bağlantı haritası, izlenme kayıtları ve bunlardan hesaplanan CLIP vektörleri (`*.npz`) yeniden dağıtılmıyor; her biri resmî kaynağından indirilip aşağıdaki klasöre konur, sonra hazırlama betiği çalıştırılır. `veri/` klasörü `.gitignore`'da.

Bütün komutlar depo kökünden çalıştırılır. Lisans ve adres bilgileri 2026-12-01'de resmî sayfalardan kontrol edildi; kontrol edilemeyenler "doğrulanmadı" diye işaretli.

## Hangi deney hangi veriyi istiyor

| Deney | Gereken dosya | Nasıl oluşur |
| --- | --- | --- |
| 1, 10, 11 | yok | veri gerektirmez |
| 3, 4, 7 (kedi/köpek), `simulasyon.py` | `veri/clip.npz` | cats_vs_dogs → `veri_hazirla.py` → `clip_cikar.py` |
| 4, 5, 6, 8, 8b, 9 ("gerçek devre" kolu), gösterim | `veri/flywire/mb_sag.npz` | FlyWire → `flywire.py` |
| 5, 6, 7 (ırk çiftleri) | `veri/pets/clip.npz` | Oxford-IIIT Pet → `pets_clip.py` |
| 8, 8b | `veri/microlens/clip.npz` | MicroLens-100k → `microlens_clip.py` |
| 9 | `veri/youtube/orkunisitmak/clip.npz` | YouTube → `youtube_topla.py` → `youtube_clip.py` |
| 12, 12c | `veri/kuairand/oduller.npz` | KuaiRand-Pure → `kuairand_oduller.py` |
| 13 | kişisel veri | paylaşılmıyor (aşağıda) |

CLIP vektörü çıkaran betikler (`clip_cikar.py`, `pets_clip.py`, `microlens_clip.py`, `youtube_clip.py`) `torch` ve `open_clip_torch` ister; model ağırlıkları ilk çalıştırmada otomatik iner.

## 1. Kedi / köpek: `microsoft/cats_vs_dogs`

- **Ne:** 23.410 kedi ve köpek fotoğrafı (Asirra CAPTCHA setinden). Deney rastgele (tohum 0) 500 kedi + 500 köpek kullanır.
- **Adres:** https://huggingface.co/datasets/microsoft/cats_vs_dogs
- **Lisans:** Hugging Face kartında "unknown". Fotoğraflar bu yüzden repoya konmadı; aynı nedenle fotoğraf içeren grafikler (`simulasyon.py` çıktıları, `veri/ornekler.jpg`) de konmadı.
- **Atıf (kartta verilen):** Elson, J., Douceur, J. R., Howell, J., Saul, J. (2007). Asirra: A CAPTCHA that Exploits Interest-Aligned Manual Image Categorization. *Proceedings of the 14th ACM Conference on Computer and Communications Security (CCS)*.
- **Klasör:** parquet dosyaları `veri/hf/data/*.parquet`.
- **İndirme (önerilen komut; deneyde kullanılan komut kayıtlı değil, doğrulanmadı):**
  `hf download microsoft/cats_vs_dogs --repo-type dataset --local-dir veri/hf`
- **Hazırlama:** `python veri_hazirla.py` → `veri/kedi/`, `veri/kopek/`; `python clip_cikar.py` → `veri/clip.npz`; `python koku_haritasi.py` → `sonuclar/3_2_koku_haritasi.png`.

## 2. Oxford-IIIT Pet

- **Ne:** 37 kedi/köpek ırkı, 7.390 fotoğraf. Deney 5-7'deki benzer ırk çiftleri buradan.
- **Adres:** resmî sayfa https://www.robots.ox.ac.uk/~vgg/data/pets/ ; deneyde kullanılan kopya https://huggingface.co/datasets/pcuenq/oxford-pets
- **Lisans:** CC BY-SA 4.0 (resmî sayfa; görüntülerin telif hakkı sahiplerinde kalır).
- **Atıf:** Parkhi, O. M., Vedaldi, A., Zisserman, A., Jawahar, C. V. (2012). Cats and Dogs. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
- **Klasör:** `veri/pets/data/*.parquet`.
- **İndirme (önerilen komut, doğrulanmadı):** `hf download pcuenq/oxford-pets --repo-type dataset --local-dir veri/pets`
- **Hazırlama:** `python pets_clip.py` → `veri/pets/clip.npz`.

## 3. FlyWire, FAFB v783

- **Ne:** Bir yetişkin meyve sineği beyninin tam bağlantı haritası (139.255 hücre). Deney yalnız sağ yarımkürenin mushroom body devresini çıkarır (2.597 Kenyon hücresi, 56 glomerül).
- **Adres:** https://codex.flywire.ai (Download bölümü; giriş ve kullanım şartlarının kabulü gerekir). Statik bağlantı verisi ayrıca Zenodo'da: https://zenodo.org/records/10676866
- **Gereken dosyalar (`veri/flywire/`):**
  - `classification.csv.gz`, `consolidated_cell_types.csv.gz`, `connections_princeton.csv.gz`: deney için.
  - `coordinates.csv.gz`: yalnız 3D gösterim (`gosterim/yapi.py`).
  - `synapse_coordinates.csv.gz` (317 MB): yalnız gösterimdeki KC şekli (`gosterim/kc_sekli.py`), isteğe bağlı. Bu dosya eski bir kimlik sürümündeydi; v783 ile tam eşleşmedi.
- **Lisans: çelişkili, doğrulanmadı.** FlyWire'ın atıf kılavuzu (https://flywire.ai/guidelines) "FlyWire's public release data is made available under license CC BY-NC 4.0" diyor; Zenodo kaydı 10676866 "Creative Commons Attribution 4.0 International" gösteriyor. Codex'ten indirilen dosyaların kesin lisansı kontrol edilemedi. Bu yüzden ne ham dosyalar ne de onlardan türeyen `mb_sag.npz` ve gerçek devreden evrimleşmiş bağlantılar (`sonuclar/evrim/*gercek*.npz`) repoda.
- **Atıf:** FlyWire, kullanılan veriye göre atıf tablosuna yönlendiriyor (https://flywire.ai/guidelines). Bu projede kullanılan bağlantı ve hücre tipi verisi için:
  - Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain. *Nature* 634, 124-138. https://doi.org/10.1038/s41586-024-07558-y
  - Schlegel, P. et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature* 634, 139-152. https://doi.org/10.1038/s41586-024-07686-5
  - Zheng, Z. et al. (2018). A Complete Electron Microscopy Volume of the Brain of Adult *Drosophila melanogaster*. *Cell* 174(3), 730-743.e22. https://doi.org/10.1016/j.cell.2018.06.019
  - Codex: http://dx.doi.org/10.13140/RG.2.2.35928.67844
  Codex sayfası sinaps tespiti ve nörotransmitter tahmini için ayrıca yöntem makaleleri listeliyor (Buhmann et al., Heinrich et al., Eckstein et al.); bunların bu projeye uygulanıp uygulanmadığı kontrol edilmedi.
- **Hazırlama:** `python flywire.py` → `veri/flywire/mb_sag.npz`.

## 4. MicroLens-100k

- **Ne:** 19.738 kısa video: kapak fotoğrafları, izlenme/beğeni, kullanıcı etkileşim zamanları. Deney 8 ve 8b yalnız kapağı kullanır.
- **Adres:** https://github.com/westlake-repl/MicroLens ; veri sayfası https://recsys.westlake.edu.cn/
- **Gereken dosyalar (`veri/microlens/`):** `MicroLens-100k_covers.zip`, `MicroLens-100k_likes_and_views.txt`, `MicroLens-100k_pairs.csv` (sütunlar `user,item,timestamp`), `MicroLens-100k_title_en.csv`.
- **Lisans: belirtilmemiş, doğrulanmadı.** GitHub sayfasında lisans yok; veri sayfası otomatik erişime 403 verdi. Sayfadaki tek açık kural: "It's prohibited to privately modify the dataset and then offer secondary downloads." Bu yüzden kapaklar ve onlardan hesaplanan vektörler (`clip.npz`, 92 MB) repoda yok.
- **Atıf:** Ni, Y., Cheng, Y., Liu, X., Fu, J., Li, Y., He, X., Zhang, Y., Yuan, F. (2023). A Content-Driven Micro-Video Recommendation Dataset at Scale. arXiv:2309.15379.
- **Hazırlama:** `python microlens_clip.py` → `veri/microlens/clip.npz`.

## 5. KuaiRand-Pure

- **Ne:** Kuaishou kısa video uygulamasının 2022 Nisan-Mayıs izleme kayıtları; aynı aday havuzundan algoritmanın önerdiği akış (`log_standard`) ve akışa rastgele sokulan videolar (`log_random`). Deney 12 yalnız `tab=1` izlenmelerinin izlenme oranını kullanır.
- **Adres:** https://kuairand.com/ ; dosya https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz (md5 `0820331067a3784d9691136f772b35a7`)
- **Lisans:** CC BY-SA 4.0 (resmî sayfa ve arşivdeki `LICENSE`).
- **Atıf:** Gao, C., Li, S., Zhang, Y., Chen, J., Li, B., Lei, W., Jiang, P., He, X. (2022). KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos. *CIKM '22*, 3953-3957. https://doi.org/10.1145/3511808.3557624
- **Klasör:** arşiv `veri/kuairand/` içine açılır → `veri/kuairand/KuaiRand-Pure/data/*.csv`.
- **Hazırlama:** `python kuairand_oduller.py` → `veri/kuairand/oduller.npz`.

## 6. YouTube thumbnail'ları (Deney 9)

- **Ne:** Orkun Işıtmak kanalının 2020-11-03 sonrası uzun videoları: thumbnail, izlenme, yükleme tarihi (379 video, 2026-11-03'te toplandı).
- **Lisans:** thumbnail'lar ve istatistikler kanal sahibine ve YouTube'a ait; yeniden dağıtılmaz. Toplama YouTube'un kullanım şartlarına tabidir.
- **Toplama:** `python youtube_topla.py @orkunisitmak --tarih --baslangic 2020-11-03` (giriş yapmaz; istekler arasında 3-7 sn bekler), sonra `python youtube_clip.py orkunisitmak` → `veri/youtube/orkunisitmak/clip.npz`.
- **Not:** İzlenme sayıları zamanla değiştiği için yeniden toplanan veri birebir aynı olmaz; sonuçlar biraz farklı çıkabilir.

## 7. CLIP modeli

- **Model:** OpenCLIP `ViT-B-32`, ağırlık `laion2b_s34b_b79k`; `open_clip` ilk çalıştırmada indirir.
- **Lisans:** OpenCLIP kodu MIT (repodaki `LICENSE`). Ağırlıkların lisansı ayrıca kontrol edilmedi, doğrulanmadı.
- **Atıf:** Ilharco, G. et al. (2021). OpenCLIP. Zenodo. https://doi.org/10.5281/zenodo.5143773 ; Cherti, M. et al. (2023). Reproducible scaling laws for contrastive language-image learning. *CVPR 2023*. arXiv:2212.07143 ; eğitim verisi LAION: Schuhmann, C. et al. (2022). LAION-5B: An open large-scale dataset for training next generation image-text models. *NeurIPS 2022 Datasets and Benchmarks* (https://openreview.net/forum?id=M3Y74vmsMcY).

## 8. Kişisel veri (Deney 13)

Deney 13, bir kişinin kendi telefonundaki iki Reels ekran kaydından çıkarılan 228 Reels'lik bir setle yapıldı. Ham kayıt, kareler, CLIP vektörleri, Reels tablosu ve bunları hazırlayan kod gizlilik nedeniyle paylaşılmıyor. Repoda yalnız toplu sonuçlar var: `sonuclar/13_kisisel.json`, `sonuclar/13_kisisel_cikti.txt`, `sonuclar/13_kisisel.png`.
