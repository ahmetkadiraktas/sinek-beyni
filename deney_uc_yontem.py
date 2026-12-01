"""Üç yöntemli kıyas, istenirse homeostazla.

1. bizim devre: rastgele bağlantı (gerçek boyutta: 2597 KC, 56 glomerül, KC başına 4 girdi)
2. gerçek devre, rastgele eşleme: PCA kanalları glomerüllere keyfi dağıtılır (her tohumda yeni)
3. gerçek devre, sıralı eşleme: en bilgili PCA kanalı en çok temsil edilen glomerüle
Homeostaz: her KC eşiğini eğitim kokularındaki kendi olağan girdisine göre ayarlar (etiketsiz).
Kural: yalnız zayıflatma, hız 0,05, %5 seyreklik. Tam mod PCA 1-56, zor mod PCA 2-57. 20 tohum.
Çıktı: ekrana tablo, sonuclar/uc_yontem.json
"""
import json
from pathlib import Path

import numpy as np

from devre import egit, homeostaz, tahmin
from gercek_devre import esdeger_rastgele, eslestir, gercek_devre, mb_yukle, rastgele_esleme, sirali_esleme
from koku import donusum_ogren, katmanli_bol, koklat

HIZ = 0.05
N_KANAL = 56
MODLAR = {"tam": 0, "zor": 1}


def yontemler(mb: dict, tohum: int) -> dict:
    """ad -> (devre, esleme)"""
    gercek = gercek_devre(mb)
    return {
        "1. bizim devre (rastgele)": (esdeger_rastgele(mb, tohum), np.arange(N_KANAL)),
        "2. gerçek, rastgele eşleme": (gercek, rastgele_esleme(N_KANAL, tohum)),
        "3. gerçek, sıralı eşleme": (gercek, sirali_esleme(gercek)),
    }


def tek_tur(mb, vektorler, etiketler, atla: int, tohum: int) -> dict:
    egitim, test = katmanli_bol(etiketler, tohum=tohum)
    pca = koklat(donusum_ogren(vektorler[egitim], boyut=N_KANAL + atla), vektorler)[:, atla:]
    sonuc = {}
    for ad, (devre, esleme) in yontemler(mb, tohum).items():
        kokular = eslestir(pca, esleme)
        x_eg, y_eg, x_te, y_te = kokular[egitim], etiketler[egitim], kokular[test], etiketler[test]
        for ek, d in (("", devre), (" + homeostaz", homeostaz(devre, x_eg))):
            sonuc[ad + ek] = float((tahmin(egit(d, x_eg, y_eg, HIZ), x_te) == y_te).mean())
    return sonuc


def main(tohumlar=range(20)):
    mb = mb_yukle()
    veri = np.load("veri/clip.npz")
    ozet = {}
    for mod, atla in MODLAR.items():
        turlar = [tek_tur(mb, veri["vektorler"], veri["etiketler"], atla, t) for t in tohumlar]
        ozet[mod] = {k: {"ort": float(np.mean([s[k] for s in turlar])), "std": float(np.std([s[k] for s in turlar]))}
                     for k in turlar[0]}
    print(f"{'yöntem':<44}" + "".join(f"{m:>16}" for m in ozet))
    for k in ozet["tam"]:
        print(f"{k:<44}" + "".join(f"{ozet[m][k]['ort']:>9.1%} ±{ozet[m][k]['std']:.1%}" for m in ozet))
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/uc_yontem.json").write_text(
        json.dumps({"tohum_sayisi": len(tohumlar), "hiz": HIZ, "ozet": ozet}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
