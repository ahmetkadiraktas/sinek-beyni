"""Aşama 13: reklam işareti (CLIP'e girmez, yalnız kontrol ve referans kol için).

Reklam: arayüzdeki "Sponsorlu" yazısı (sağ alt, kırpma kutusunun dışında). Şablon, yazının açıkça göründüğü bir
reklam karesinden kesilir (--sablon-kare, --sablon-kutu; orijinal deneyde 84x21 px'lik bir kutu); normalize
çapraz ilinti (NCC) ile hem a0.3 hem son karede aranır (ikisi her Reels'te var, kare sayısından bağımsız).
Puanlar iki tepeli; eşik kisisel_veri.SPONSOR_ESIGI.
Not: kayıtta "dokunmaları göster" açık (parmak ekrandayken ~26 px yarı saydam beyaz daire). İlk karede daire
olup olmadığı otomatik bulunamadı (kenar ve renk tabanlı denemeler yazılara/düz alanlara takıldı); kısa izlenen
ve 2x basılan Reels'in kırpılmış ilk kareleri gözle denetlendi (SONUCLAR.md 13).
Çıktı: sonuclar/13_isaretler.csv (kayit, sira, sponsor_ilk, sponsor_son)
Kullanım: python kisisel_isaret.py --sablon-kare kareler/<gun>/<sira>_a0.3.jpg --sablon-kutu 430 1040 514 1061
(kare yolu veri/kisisel'e göre; kutu = sol üst sağ alt, tam karede)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import fftconvolve

KOK = Path("veri/kisisel")
SPONSOR_BOLGE = (300, 850, 540, 1206)  # (sol, üst, sağ, alt)


def gri(resim: Image.Image) -> np.ndarray:
    return np.asarray(resim.convert("L"), dtype=np.float64)


def ncc_haritasi(goruntu: np.ndarray, sablon: np.ndarray) -> np.ndarray:
    """Şablonun her geçerli konumdaki normalize çapraz ilintisi (-1..1); düz bölgede 0."""
    t = sablon - sablon.mean()
    n = t.size
    pay = fftconvolve(goruntu, t[::-1, ::-1], mode="valid")

    def pencere_toplami(a):
        s = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        h, w = sablon.shape
        return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]

    varyans = pencere_toplami(goruntu ** 2) - pencere_toplami(goruntu) ** 2 / n
    payda = np.sqrt(np.maximum(varyans, 0) * (t ** 2).sum())
    return np.divide(pay, payda, out=np.zeros_like(pay), where=payda > 1e-6)


def sponsor_puani(goruntu: np.ndarray, sablon: np.ndarray, bolge=SPONSOR_BOLGE) -> float:
    sol, ust, sag, alt = bolge
    return float(ncc_haritasi(goruntu[ust:alt, sol:sag], sablon).max())


def sablon_yukle(kare: str, kutu: tuple, kok=KOK) -> np.ndarray:
    """Şablon: kok/kare resminden kutu (sol, üst, sağ, alt) bölgesi, gri."""
    return gri(Image.open(kok / kare).crop(tuple(kutu)))


def isaretle(reels: pd.DataFrame, sablon: np.ndarray, kok=KOK) -> pd.DataFrame:
    """Her Reels satırı için sponsor puanı (a0.3 ve son kare)."""
    satirlar = []
    for r in reels.itertuples():
        kareler = r.kareler.split(";")
        ilk, son = gri(Image.open(kok / kareler[0])), gri(Image.open(kok / kareler[-1]))
        satirlar.append({"kayit": r.kayit, "sira": int(r.sira), "sponsor_ilk": sponsor_puani(ilk, sablon),
                         "sponsor_son": sponsor_puani(son, sablon)})
    return pd.DataFrame(satirlar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sablon-kare", required=True, help="şablonun kesileceği kare, veri/kisisel'e göre")
    ap.add_argument("--sablon-kutu", type=int, nargs=4, required=True, metavar=("SOL", "UST", "SAG", "ALT"))
    args = ap.parse_args()
    reels = pd.read_csv(KOK / "reels.csv")
    reels = reels[reels["bolum_turu"] == "reels"]
    tablo = isaretle(reels, sablon_yukle(args.sablon_kare, args.sablon_kutu)).round(4)
    tablo.to_csv("sonuclar/13_isaretler.csv", index=False)
    print(f"{len(tablo)} Reels işaretlendi -> sonuclar/13_isaretler.csv")


if __name__ == "__main__":
    main()
