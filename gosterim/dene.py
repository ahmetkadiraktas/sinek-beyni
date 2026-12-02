"""Kendi fotoğrafınla dene: iki kol 800 fotoğrafla eğitilir, senin fotoğrafların koklatılır.

Kullanım (depo kökünden): python -m gosterim.dene ~/Desktop/kopegim.jpg ~/Desktop/kedi.png
Çıktı: ekrana karar tablosu, her fotoğraf için gosterim/onbellek/denemeler/<ad>.png
"""
import argparse
from pathlib import Path

import numpy as np

from devre import egit, tahmin
from gercek_devre import mb_yukle
from kollar import ADLAR, HIZ, KOLLAR, karar, kokla, kol_kur
from koku import katmanli_bol

SINIF = {0: "kedi", 1: "köpek"}


def egitilmis_kollar(vektorler, etiketler, tohum=0) -> dict:
    """ad -> (kol, eğitilmiş devre, test başarısı)"""
    egitim, test = katmanli_bol(etiketler, tohum=tohum)
    mb = mb_yukle()
    sonuc = {}
    for ad in KOLLAR:
        kol = kol_kur(ad, mb, vektorler, egitim, tohum)
        devre = egit(kol.devre, kokla(kol, vektorler[egitim]), etiketler[egitim], HIZ)
        basari = float((tahmin(devre, kokla(kol, vektorler[test])) == etiketler[test]).mean())
        sonuc[ad] = (kol, devre, basari)
    return sonuc


def guven_metni(guven: float) -> str:
    return f"%{100 * abs(guven):.0f} {'emin' if abs(guven) >= 0.1 else 'kararsız'}"


def ozet_ciz(yol: Path, resim_yolu: str, sonuclar: dict, kokular: dict, devreler: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image

    from simulasyon import izgara

    fig, ax = plt.subplots(len(KOLLAR), 4, figsize=(15, 3.4 * len(KOLLAR)),
                           gridspec_kw={"width_ratios": [1, 1.3, 1.6, 0.8]})
    for satir, ad in enumerate(KOLLAR):
        s, devre = sonuclar[ad], devreler[ad]
        ax[satir, 0].imshow(Image.open(resim_yolu).convert("RGB"))
        ax[satir, 0].set_title(ADLAR[ad], fontsize=9)
        ax[satir, 1].bar(range(len(kokular[ad])), kokular[ad], color="#7a5cc7")
        ax[satir, 1].set_ylim(0, 1), ax[satir, 1].set_title("56 koku kanalı (glomerül sırası)", fontsize=9)
        boyut = izgara(len(devre.kc_kac))
        denge = LinearSegmentedColormap.from_list("denge", ["#d9822b", "#f4f4f4", "#2b6cd9"])
        ax[satir, 2].imshow((devre.kc_yaklas - devre.kc_kac).reshape(boyut), cmap=denge, vmin=-1, vmax=1)
        y, x = np.divmod(np.flatnonzero(s["kod"]), boyut[1])
        ax[satir, 2].scatter(x, y, s=8, c="#ffd400", edgecolors="black", linewidths=0.3)
        ax[satir, 2].set_title(f"{len(devre.kc_kac)} KC: sarı = yanan; mavi köpek, turuncu kedi öğrenmiş", fontsize=9)
        ax[satir, 3].bar(["kaç\n(kedi)", "yaklaş\n(köpek)"], [s["kac"], s["yaklas"]], color=["#d9822b", "#2b6cd9"])
        ax[satir, 3].set_title(f"karar: {SINIF[s['karar']]} ({guven_metni(s['guven'])})", fontsize=9)
        for a in ax[satir, [0, 2]]:
            a.set_xticks([]), a.set_yticks([])
    fig.tight_layout()
    fig.savefig(yol, dpi=90)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fotograflar", nargs="+")
    args = parser.parse_args()

    if not Path("veri/clip.npz").exists():
        raise SystemExit("veri/clip.npz yok: önce `python indir.py kedi-kopek` (bkz. VERI.md)")
    from clip_cikar import model_yukle, vektorler as clip_vektorleri
    veri = np.load("veri/clip.npz")
    kollar = egitilmis_kollar(veri["vektorler"], veri["etiketler"])
    model, on_isleme, aygit = model_yukle()
    yollar = [str(Path(f).expanduser()) for f in args.fotograflar]
    yeni = clip_vektorleri(model, on_isleme, yollar, aygit)

    print("eğitim: 800 fotoğraf | test başarısı: " +
          ", ".join(f"{ADLAR[ad]} %{100 * b:.1f}" for ad, (_, _, b) in kollar.items()))
    klasor = Path("gosterim/onbellek/denemeler")
    klasor.mkdir(parents=True, exist_ok=True)
    for i, yol in enumerate(yollar):
        kokular = {ad: kokla(kol, yeni[i:i + 1])[0] for ad, (kol, _, _) in kollar.items()}
        sonuclar = {ad: karar(devre, kokular[ad]) for ad, (_, devre, _) in kollar.items()}
        print(f"\n{Path(yol).name}")
        for ad, s in sonuclar.items():
            print(f"  {ADLAR[ad]:<30} -> {SINIF[s['karar']]:<6} {guven_metni(s['guven']):<14}"
                  f" yaklaş {s['yaklas']:.1f} / kaç {s['kac']:.1f}")
        cikti = klasor / f"{Path(yol).stem}.png"
        ozet_ciz(cikti, yol, sonuclar, kokular, {ad: d for ad, (_, d, _) in kollar.items()})
        print(f"  görsel: {cikti}")


if __name__ == "__main__":
    main()
