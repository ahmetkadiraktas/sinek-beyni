"""Aşama 5: zor görev, birbirine benzeyen ırk çiftleri (Oxford-IIIT Pet, CLIP vektörleri saklı).

İki kol (bizim devre, gerçek devre sıralı eşleme) + yeni görevde bir kez kontrol: gerçek devre rastgele eşleme.
Kıyas: lojistik ve SVM (56 kanal koku), lojistik (ham 512 CLIP, tavan). Hız 0,05, %5, 20 tohum, %80/%20.
Çıktı: ekrana tablo, sonuclar/5_irk.json
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from devre import egit, tahmin
from gercek_devre import mb_yukle, rastgele_esleme
from kollar import HIZ, N_KANAL, Kol, kokla, kol_kur
from koku import katmanli_bol

CIFTLER = [
    ("american pit bull terrier", "staffordshire bull terrier"),
    ("Birman", "Ragdoll"),
    ("British Shorthair", "Russian Blue"),
    ("Bengal", "Egyptian Mau"),
]
KOSULLAR = ["bizim devre", "gerçek devre (sıralı)", "gerçek, rastgele eşleme (kontrol)",
            "lojistik (koku)", "SVM (koku)", "lojistik (ham 512)"]


def cift_verisi(veri, cift: tuple) -> tuple[np.ndarray, np.ndarray]:
    adlar = list(veri["irk_adlari"])
    kodlar = [adlar.index(ad) for ad in cift]
    secili = np.isin(veri["irklar"], kodlar)
    return veri["vektorler"][secili], (veri["irklar"][secili] == kodlar[1]).astype(int)


def basari(tahminler, etiketler) -> float:
    return float((tahminler == etiketler).mean())


def tek_tur(mb, vektorler, etiketler, tohum: int) -> dict:
    egitim, test = katmanli_bol(etiketler, tohum=tohum)
    y_eg, y_te = etiketler[egitim], etiketler[test]
    sonuc = {}
    bizim, gercek = kol_kur("bizim", mb, vektorler, egitim, tohum), kol_kur("gercek", mb, vektorler, egitim, tohum)
    kontrol = Kol("gercek", gercek.devre, rastgele_esleme(N_KANAL, tohum), gercek.donusum)
    for ad, kol in (("bizim devre", bizim), ("gerçek devre (sıralı)", gercek), (KOSULLAR[2], kontrol)):
        x_eg, x_te = kokla(kol, vektorler[egitim]), kokla(kol, vektorler[test])
        sonuc[ad] = basari(tahmin(egit(kol.devre, x_eg, y_eg, HIZ), x_te), y_te)
    x_eg, x_te = kokla(bizim, vektorler[egitim]), kokla(bizim, vektorler[test])
    sonuc["lojistik (koku)"] = basari(LogisticRegression(max_iter=5000).fit(x_eg, y_eg).predict(x_te), y_te)
    sonuc["SVM (koku)"] = basari(SVC().fit(x_eg, y_eg).predict(x_te), y_te)
    sonuc["lojistik (ham 512)"] = basari(
        LogisticRegression(max_iter=5000).fit(vektorler[egitim], y_eg).predict(vektorler[test]), y_te)
    return sonuc


def main(tohumlar=range(20)):
    veri = np.load("veri/pets/clip.npz")
    mb = mb_yukle()
    ozet = {}
    for cift in CIFTLER:
        vektorler, etiketler = cift_verisi(veri, cift)
        turlar = [tek_tur(mb, vektorler, etiketler, t) for t in tohumlar]
        ad = " / ".join(cift)
        ozet[ad] = {k: {"ort": float(np.mean([s[k] for s in turlar])), "std": float(np.std([s[k] for s in turlar]))}
                    for k in KOSULLAR}
        ozet[ad]["n"] = int(len(etiketler))
    print(f"{'çift':<52}" + "".join(f"{k[:18]:>20}" for k in KOSULLAR))
    for ad, s in ozet.items():
        print(f"{ad[:50]:<52}" + "".join(f"{s[k]['ort']:>13.1%} ±{s[k]['std']:.1%}" for k in KOSULLAR))
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/5_irk.json").write_text(json.dumps({"tohum_sayisi": len(tohumlar), "hiz": HIZ, "ozet": ozet},
                                                      ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
