# Kişisel Reels seti (Deney 13), paylaşılan sayısal sürüm

Bir kişinin telefonunda Instagram Reels izlerken aldığı iki ekran kaydından çıkarıldı. Repoda **yalnız sayılar** var:
kare, video, hesap adı, açıklama, saat, dosya yolu yok. Kayıtlar zaman sırasıyla `kayit_1` ve `kayit_2` diye
adlandırıldı. Lisans: CC BY 4.0 (bkz. `veri/LICENSE-DATA.md`).

| Dosya | İçerik |
| --- | --- |
| `reels.csv` | 234 bölüm (Reels ya da Reels dışı ekran), sütunlar aşağıda |
| `clip.npz` | 976 karenin CLIP vektörleri (ViT-B-32 / laion2b_s34b_b79k), birim uzunlukta float32 |
| `dislananlar.csv` | gözle bulunan, Reels sanılmış bölüm (`kayit_2`, 47: "önerilen hesaplar" kartı) |
| `../../sonuclar/13_isaretler.csv` | Reels başına "Sponsorlu" yazısı şablon eşleme puanı (ilk ve son kare) |
| `sablon/*.png` | boru hattının kullandığı iki ikili arayüz maskesi ("2 kat hızda..." yazısı, beğeni kalbi) |

## `clip.npz`

- `kirpik` (976, 512): yalnız video alanı. Kutu (0,50)-(450,800) (540x1206 ekranda): durum çubuğu, sağ ikon sütunu
  (beğeni kalbi dahil), hesap adı ve açıklama, reklam düğmesi ve "Sponsorlu", 2x yazısı, ilerleme çubuğu, alt
  çubuklar dışarıda. Sol üstteki "← Keşfet" başlığı (0,75)-(180,115) ve geri oku (0,120)-(100,225) siyaha boyanır;
  kutu siyahla kareye tamamlanır (CLIP ortadan kare kestiği için).
- `tam_ekran` (976, 512): ekranın tamamı, arayüz dahil, siyahla kareye tamamlanmış.
- `kayit`, `sira`: `reels.csv` ile eşleşir. `kare_etiketi`: `a0.3`, `a1`, `a2` = oturmadan 0,3 / 1 / 2 sn sonra;
  `s5`, `s10`, ... = 5 sn'de bir; `son` = sonraki kaydırmadan hemen önce.
- `model`, `kirp_kutu`, `maske_kutulari`: üretim ayarları.
- Dikkat: bölüm başına kare sayısı izleme süresiyle artar; izlemeyi tahmin eden modelde yalnız her bölümde olan
  `a0.3` kullanılmalı (`kisisel_veri.py` böyle yapar).

Okuma: `d = np.load("veri/kisisel/clip.npz"); v = d["kirpik"][d["kare_etiketi"] == "a0.3"]`

## `reels.csv` sütunları

Süreler saniye, kayıt başından. `baslangic_sn` kaydırmanın başladığı an, `oturma_sn` kaydırmanın bittiği an,
`bitis_sn` sonraki kaydırmanın başladığı an; `sure_sn` = bitis - baslangic, `izleme_sn` = bitis - oturma.
`bolum_turu` reels / kesfet_izgara; `ekran_tipi` reels_sekmesi (alt gezinme çubuklu akış), reels_tekil ("Yorum
Ekle..." çubuklu, Keşfet'ten açılmış akış), kesfet_izgara. `sinir_turu` ileri / geri (önceki Reels'e dönüş) /
ekran_degisimi / elle / kayit_basi; `sinir_emin` 0 ise sınır otomatik bulunurken belirsiz işaretlendi (hepsi gözle
denetlendi). `kesik` kaydın başında/sonunda yarım kalan bölüm. `ayni_reels_sira` aynı Reels daha önce görüldüyse o
satırın sırası. `hiz2_sn` basılı 2x hızda geçen süre (kilitli 2x ölçülmez); `yorum_acik_sn` yorum paneli açık süre;
`diger_ekran_sn` alt çubuğu tanınmayan süre. `begeni` 1 = dolu kalp görüldü, 0 = arayüz göründü ama kalp yok,
boş = arayüz hiç görünmedi; `begeni_ani_sn` oturmadan sonra. İlerleme çubuğundan: `cubuk_oran` çubuğun okunduğu kare
oranı, `video_suresi_sn` çubuk eğiminden video uzunluğu, `izlenen_icerik_sn` 2x'i iki kat sayan izleme süresi,
`izlenen_oran` = izlenen_icerik / video_suresi (döngüyle 1'i aşabilir), `dongu_sayisi`, `ilk_oran` / `son_oran` ilk
ve son okunan çubuk oranı. `yarim_kaydirma` geri bırakılmış kaydırma sayısı.

Orijinal tablodaki `saat` (saat damgası), `notlar` ve `kareler` (kare dosya yolları) sütunları paylaşılmadı.

## Deneyi yeniden üretmek

```bash
python deney_kisisel.py     # sonuclar/13_kisisel.json ve 13_kisisel_cikti.txt yeniden yazılır
python kisisel_grafik.py    # sonuclar/13_kisisel.png
```

## Kendi ekran kaydınla kendi setini kurmak

Boru hattı Instagram'ın Türkçe arayüzüne ve 540x1206 proxy çözünürlüğüne göre ayarlandı (kutular, şablonlar,
eşikler); başka telefon, dil ya da uygulama sürümünde koordinatların ve maskelerin yeniden ayarlanması gerekir.
`ffmpeg` / `ffprobe` gerekir (macOS'te `-hwaccel videotoolbox` kullanılır; başka sistemde bu bayrağı kaldırın).
Kendi ham verin (`proxy/`, `ara/`, `kareler/`, `kontrol*.html`, `duzeltmeler.csv`, `sablon_araliklari.csv`)
`.gitignore`'da; yanlışlıkla paylaşılmaz.

1. Ekran kaydını 540 px genişliğe, 15 fps'e indir: `veri/kisisel/proxy/<kayit>.mp4`. Orijinal deneydeki komut:
   ```
   nice -n 15 ffmpeg -threads 2 -hwaccel videotoolbox -i <kayit>.mp4 -map 0:v:0 -map 0:a:0 -map_metadata 0 \
     -vf "fps=15,scale=540:-2:flags=lanczos" -filter_threads 1 -c:v hevc_videotoolbox -b:v 1200k -g 60 -tag:v hvc1 \
     -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv -c:a aac_at -b:a 64k -ac 1 \
     -movflags +faststart veri/kisisel/proxy/<kayit>.mp4
   ```
2. `python reels_ozellik.py veri/kisisel/proxy/<kayit>.mp4` (her kayıt için) → `ara/<kayit>_ozellik.npz`.
3. `veri/kisisel/sablon_araliklari.csv` yaz: her ekran tipi (`reels_sekmesi`, `kesfet_izgara`, `reels_tekil`,
   `yorumlar`) için yalnız o tipin göründüğü bir aralık: `tip,kayit,baslangic_sn,bitis_sn`.
4. `python reels_hazirla.py` → `reels.csv`, `kareler/`, `kontrol.html`. `kontrol.html`'de sınırları gözle denetle;
   hatalı sınırları `duzeltmeler.csv`'ye yaz (`kayit,zaman_sn,islem,oturma_kare,aciklama`; `islem` = sinir_sil /
   sinir_ekle), Reels olmayan bölümleri `dislananlar.csv`'ye yaz, adımı tekrarla.
5. `python kisisel_clip.py` → `clip.npz` (CLIP gerekir: `pip install -r requirements-clip.txt`).
6. `python kisisel_isaret.py --sablon-kare kareler/<klasor>/<sira>_a0.3.jpg --sablon-kutu SOL UST SAG ALT`
   ("Sponsorlu" yazısının açıkça göründüğü bir reklam karesi ve yazının kutusu) → `sonuclar/13_isaretler.csv`.
7. `python deney_kisisel.py`, `python kisisel_grafik.py`. Kayıt adları ada göre sıralanır ve bu sıra zaman sırası
   sayılır; adlandırmayı buna göre yap.

Yöntemin ayrıntısı: `reels_bol.py` (kaydırma: içerik ve arayüz birlikte dikey kayar, toplam ~1 ekran boyu),
`reels_sinyal.py`, `reels_bolum.py`; sonuç ve sınırlar `SONUCLAR.md` 13.
