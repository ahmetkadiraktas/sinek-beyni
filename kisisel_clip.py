"""Aşama 13a: kişisel Reels karelerinin CLIP vektörleri (iki sürüm). Bir kez hesaplanır, sonra hep buradan okunur.

Kareler telefon ekran görüntüsü (540x1206). İki sürüm saklanır:
- kirpik: yalnız video alanı. KIRP_KUTU durum çubuğunu, sağdaki ikon sütununu (beğeni kalbi dahil), hesap adı ve
  açıklama satırlarını, reklam düğmesini, "2 kat hızda" yazısını, ilerleme çubuğunu ve alt çubukları dışarıda bırakır.
  Tekil görünümün sol üstündeki geri oku ve bazı karelerde çıkan "<- Keşfet" başlığı MASKE_KUTULARI ile siyaha
  boyanır (her karede, ekran tipinden bağımsız).
  Kutu siyahla kareye tamamlanır: CLIP'in ön işlemesi ortadan kare kestiği için yoksa kutunun altı/üstü atılırdı.
- tam_ekran: ekranın tamamı (arayüz dahil), siyahla kareye tamamlanmış. Arayüz sızıntısı kontrolü ve başka modeller için.
Model clip_cikar.py ile aynı (ViT-B-32, laion2b_s34b_b79k); yerel önbellekten, indirme yok, CPU, 2 iş parçacığı.

Çıktı: veri/kisisel/clip.npz
  kirpik, tam_ekran (n, 512) float32, birim uzunlukta; kare (yol, veri/kisisel'e göre), kayit, sira, kare_etiketi
  (a0.3 / a1 / a2 / s5 ... / son); satır sırası reels.csv sırası, bölüm içinde kareler sütunundaki sıra.
Kullanım: nice -n 15 .venv/bin/python kisisel_clip.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

KOK = Path("veri/kisisel")
KARE_BOYU = (540, 1206)
KIRP_KUTU = (0, 50, 450, 800)   # (sol, üst, sağ, alt), tam karede
MASKE_KUTULARI = ((0, 75, 180, 115), (0, 120, 100, 225))  # "<- Keşfet" başlığı, geri oku; tam karede, siyaha
ISCI = 2  # fansız MacBook Air: en fazla 2 iş parçacığı (Kadir, 2026-11-01)


def kareye_tamamla(resim: Image.Image) -> Image.Image:
    """Resmi siyah zemine, yatayda ortalı ve üstten hizalı kare olarak koyar (yeni resim)."""
    kenar = max(resim.size)
    kare = Image.new("RGB", (kenar, kenar))
    kare.paste(resim, ((kenar - resim.width) // 2, 0))
    return kare


def kirp(resim: Image.Image) -> Image.Image:
    """Ekran görüntüsünden yalnız video alanı: başlık ve geri oku maskelenir, kutu kesilir, kareye tamamlanır."""
    kopya = resim.convert("RGB").copy()
    for kutu in MASKE_KUTULARI:
        kopya.paste((0, 0, 0), kutu)
    return kareye_tamamla(kopya.crop(KIRP_KUTU))


def tam_ekran(resim: Image.Image) -> Image.Image:
    return kareye_tamamla(resim.convert("RGB"))


def kare_tablosu(reels: pd.DataFrame) -> pd.DataFrame:
    """reels.csv -> kare başına bir satır: kare, kayit, sira, kare_etiketi."""
    satirlar = [{"kare": k, "kayit": r.kayit, "sira": int(r.sira), "kare_etiketi": Path(k).stem.split("_", 1)[1]}
                for r in reels.itertuples() for k in r.kareler.split(";")]
    return pd.DataFrame(satirlar)


def model_yukle_cpu():
    """clip_cikar.py'deki model ve ağırlık, CPU'da, sınırlı iş parçacığıyla."""
    import open_clip
    import torch

    from clip_cikar import AGIRLIK, MODEL
    torch.set_num_threads(ISCI)
    model, _, on_isleme = open_clip.create_model_and_transforms(MODEL, pretrained=AGIRLIK, device="cpu")
    return model.eval(), on_isleme


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # model yerelde olmalı; indirme denenmesin
    from clip_cikar import AGIRLIK, MODEL, vektorler
    tablo = kare_tablosu(pd.read_csv(KOK / "reels.csv"))
    yollar = [KOK / k for k in tablo["kare"]]
    boyutlar = {Image.open(p).size for p in yollar}
    assert boyutlar == {KARE_BOYU}, f"beklenmeyen kare boyutu: {boyutlar}"
    model, on_isleme = model_yukle_cpu()
    kirpik = vektorler(model, lambda r: on_isleme(kirp(r)), yollar, "cpu", parti=32)
    tam = vektorler(model, lambda r: on_isleme(tam_ekran(r)), yollar, "cpu", parti=32)
    np.savez(KOK / "clip.npz", kirpik=kirpik.astype(np.float32), tam_ekran=tam.astype(np.float32),
             kare=tablo["kare"].to_numpy(str), kayit=tablo["kayit"].to_numpy(str),
             sira=tablo["sira"].to_numpy(np.int64), kare_etiketi=tablo["kare_etiketi"].to_numpy(str),
             model=np.array(f"{MODEL} / {AGIRLIK}"), kirp_kutu=np.array(KIRP_KUTU),
             maske_kutulari=np.array(MASKE_KUTULARI))
    print(f"{len(tablo)} kare -> {KOK / 'clip.npz'} (kirpik ve tam_ekran, {kirpik.shape[1]} boyut)")


if __name__ == "__main__":
    main()
