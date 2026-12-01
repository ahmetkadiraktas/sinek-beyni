"""Aşama 4.2c: gerçek sinek bağlantıları rastgeleden farklı mı öğreniyor? (kedi / köpek)

Koku: CLIP -> PCA, 56 kanal (gerçek glomerül sayısı). Tam mod PCA 1-56, zor mod PCA 2-57.
Hangi PCA kanalının hangi glomerüle gittiği keyfi: her tohumda rastgele eşlenir.
Kural: yalnız zayıflatma, hız 0,05, %5 seyreklik (3.5'in biyolojik ayardaki en iyisi). 20 tohum.
Çıktı: ekrana tablo, sonuclar/4_2_flywire.json
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from devre import egit, kc_kodu, tahmin
from gercek_devre import esdeger_rastgele, gercek_devre, karisik_devre, mb_yukle
from koku import donusum_ogren, katmanli_bol, koklat

HIZ = 0.05
N_KANAL = 56
MODLAR = {"tam (PCA 1-56)": 0, "zor (PCA 2-57)": 1}
DEVRELER = {
    "rastgele (eşdeğer)": lambda mb, t: esdeger_rastgele(mb, t),
    "karıştırılmış gerçek": lambda mb, t: karisik_devre(mb, t),
    "gerçek": lambda mb, t: gercek_devre(mb),
    "gerçek (ham sinaps)": lambda mb, t: gercek_devre(mb, normalize=False),
    "gerçek + gerçek MBON": lambda mb, t: gercek_devre(mb, gercek_mbon=True),
}


def kokular_kur(vektorler, egitim, atla: int, tohum: int) -> np.ndarray:
    kokular = koklat(donusum_ogren(vektorler[egitim], boyut=N_KANAL + atla), vektorler)[:, atla:]
    return kokular[:, np.random.default_rng(tohum + 100).permutation(N_KANAL)]


def tek_tur(mb, vektorler, etiketler, atla: int, tohum: int) -> dict:
    egitim, test = katmanli_bol(etiketler, tohum=tohum)
    kokular = kokular_kur(vektorler, egitim, atla, tohum)
    x_eg, y_eg, x_te, y_te = kokular[egitim], etiketler[egitim], kokular[test], etiketler[test]
    sonuc = {}
    for ad, kur in DEVRELER.items():
        devre = kur(mb, tohum)
        sonuc[ad] = float((tahmin(egit(devre, x_eg, y_eg, HIZ), x_te) == y_te).mean())
        if ad == "gerçek":
            sonuc["gerçek, eğitimsiz"] = float((tahmin(devre, x_te) == y_te).mean())
            okuma = LogisticRegression(max_iter=5000).fit(kc_kodu(devre, x_eg), y_eg)
            sonuc["gerçek, tavan (KC kodu + lojistik)"] = float((okuma.predict(kc_kodu(devre, x_te)) == y_te).mean())
    sonuc["lojistik (koku)"] = float(LogisticRegression(max_iter=5000).fit(x_eg, y_eg).predict(x_te).__eq__(y_te).mean())
    return sonuc


def main(tohumlar=range(20)):
    mb = mb_yukle()
    veri = np.load("veri/clip.npz")
    vektorler, etiketler = veri["vektorler"], veri["etiketler"]
    ozet = {}
    for mod, atla in MODLAR.items():
        turlar = [tek_tur(mb, vektorler, etiketler, atla, t) for t in tohumlar]
        ozet[mod] = {k: {"ort": float(np.mean([s[k] for s in turlar])), "std": float(np.std([s[k] for s in turlar]))}
                     for k in turlar[0]}
    satirlar = list(next(iter(ozet.values())))
    print(f"{'koşul':<36}" + "".join(f"{m:>22}" for m in ozet))
    for k in satirlar:
        print(f"{k:<36}" + "".join(f"{ozet[m][k]['ort']:>14.1%} ±{ozet[m][k]['std']:.1%}" for m in ozet))
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/4_2_flywire.json").write_text(
        json.dumps({"tohum_sayisi": len(tohumlar), "hiz": HIZ, "ozet": ozet}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
