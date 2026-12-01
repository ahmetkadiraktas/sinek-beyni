"""Aşama 3.2b: CLIP vektörlerini 50 boyutlu kokuya çevir, ilk iki boyutu çiz, kafes oranını say.

Çıktı: sonuclar/3_2_koku_haritasi.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from koku import donusum_ogren, katmanli_bol, koklat

RENKLER = {0: ("kedi", "#d9822b"), 1: ("köpek", "#2b6cd9")}


def ciz(kokular, etiketler, egitim, test, yol="sonuclar/3_2_koku_haritasi.png"):
    fig, ax = plt.subplots(figsize=(7, 6))
    for etiket, (ad, renk) in RENKLER.items():
        for indeks, isaret, tur in ((egitim, "o", "eğitim"), (test, "x", "test")):
            secili = indeks[etiketler[indeks] == etiket]
            ax.scatter(kokular[secili, 0], kokular[secili, 1], c=renk, marker=isaret, s=14, alpha=0.6,
                       label=f"{ad} ({tur})")
    ax.set_xlabel("koku kanalı 1 (PCA 1)")
    ax.set_ylabel("koku kanalı 2 (PCA 2)")
    ax.set_title("Kedi ve köpek kokuları: 50 kanalın ilk ikisi")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(yol, dpi=120)


def main():
    veri = np.load("veri/clip.npz")
    etiketler, kafes = veri["etiketler"], veri["kafes"]
    egitim, test = katmanli_bol(etiketler)
    donusum = donusum_ogren(veri["vektorler"][egitim])
    kokular = koklat(donusum, veri["vektorler"])
    ciz(kokular, etiketler, egitim, test)
    print(f"koku: {kokular.shape}, aralık {kokular.min():.2f}-{kokular.max():.2f}, eğitim {len(egitim)} / test {len(test)}")
    for etiket, (ad, _) in RENKLER.items():
        k = kafes[etiketler == etiket]
        print(f"{ad}: kafes/barınak olasılığı ort. {k.mean():.2f}, >0,5 olan %{100 * (k > 0.5).mean():.0f}")


if __name__ == "__main__":
    main()
