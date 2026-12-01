"""Aşama 8: reels (MicroLens-100k), yalnız kapak fotoğrafından izlenme tahmini (Kadir'in kararı).

Etiket: her ay içinde (ilk izlenme ayına göre; yaş etkisini ayıklamak için) en çok izlenen %25 = 1 "tutan",
en az izlenen %25 = 0 "tutmayan"; ortadakiler dışarıda.
Bölmeler: (a) rastgele katmanlı %80/%20, 5 tohum; (b) zamana göre: ilk %80 (eski) eğitim, son %20 (yeni) test.
Kollar: bizim (ham 512 CLIP kanal), bizim (56 PCA), gerçek devre (56 PCA, sıralı eşleme), lojistik (512 / 56), SVM (56).
Sinek: yalnız zayıflatma, hız 0,05, %5, 4 girdi, açık/kapalı (varsayılan). Tek işlem (fansız Mac).
Çıktı: ekrana tablo, sonuclar/8_reels_kapak.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from devre import egit, tahmin
from evrim2 import Genom, gelistir
from gercek_devre import mb_yukle
from kollar import HIZ, kokla, kol_kur
from koku import KokuDonusumu, katmanli_bol, koklat

N_KC = 2597


def etiketle(izlenme: np.ndarray, ilk_zaman_ms: np.ndarray, oran=0.25) -> tuple[np.ndarray, np.ndarray]:
    """(seçilen satırlar, etiketler): her ay içinde üst %25 -> 1, alt %25 -> 0."""
    ay = pd.to_datetime(ilk_zaman_ms, unit="ms").to_period("M").astype(str)
    d = pd.DataFrame({"log": np.log10(izlenme), "ay": ay})
    sira = d.groupby("ay")["log"].rank(pct=True)
    secili = np.flatnonzero((sira > 1 - oran) | (sira <= oran))
    return secili, (sira.to_numpy()[secili] > 1 - oran).astype(int)


def ham_donusum(vektorler: np.ndarray, egitim: np.ndarray) -> KokuDonusumu:
    """Ham 512 CLIP boyutu, her biri eğitimdeki %1-%99 aralığından 0-1'e (PCA yok)."""
    ort = vektorler[egitim].mean(axis=0)
    alt, ust = np.percentile(vektorler[egitim] - ort, [1, 99], axis=0)
    return KokuDonusumu(ort, np.eye(vektorler.shape[1]), alt, ust)


def zamana_gore_bol(zaman: np.ndarray, oran=0.8) -> tuple[np.ndarray, np.ndarray]:
    sira = np.argsort(zaman, kind="stable")
    k = int(len(sira) * oran)
    return np.sort(sira[:k]), np.sort(sira[k:])


def basari(t, y) -> float:
    return float((t == y).mean())


def tek_tur(mb, vektorler, etiketler, egitim, test, tohum: int) -> dict:
    y_eg, y_te = etiketler[egitim], etiketler[test]
    sonuc = {}
    ham = koklat(ham_donusum(vektorler, egitim), vektorler)
    devre = gelistir(Genom(glom=np.zeros(ham.shape[1])), N_KC, np.random.default_rng(10_000 + tohum))
    sonuc["bizim (ham 512)"] = basari(tahmin(egit(devre, ham[egitim], y_eg, HIZ), ham[test]), y_te)
    for ad, kol_adi in (("bizim (56)", "bizim"), ("gerçek devre (56)", "gercek")):
        kol = kol_kur(kol_adi, mb, vektorler, egitim, tohum)
        k = kokla(kol, vektorler)
        sonuc[ad] = basari(tahmin(egit(kol.devre, k[egitim], y_eg, HIZ), k[test]), y_te)
        if kol_adi == "bizim":
            sonuc["lojistik (56)"] = basari(LogisticRegression(max_iter=5000).fit(k[egitim], y_eg).predict(k[test]), y_te)
            sonuc["SVM (56)"] = basari(SVC().fit(k[egitim], y_eg).predict(k[test]), y_te)
    sonuc["lojistik (ham 512)"] = basari(
        LogisticRegression(max_iter=5000, C=0.1).fit(ham[egitim], y_eg).predict(ham[test]), y_te)
    return sonuc


def main(tohumlar=range(5)):
    d = np.load("veri/microlens/clip.npz")
    secili, etiketler = etiketle(d["izlenme"], d["ilk_zaman_ms"])
    vektorler, zaman = d["vektorler"][secili], d["ilk_zaman_ms"][secili]
    mb = mb_yukle()
    print(f"{len(secili)} video (tutan {etiketler.sum()}, tutmayan {(1 - etiketler).sum()})", flush=True)
    rastgele = [tek_tur(mb, vektorler, etiketler, *katmanli_bol(etiketler, tohum=t), t) for t in tohumlar]
    zamanli = tek_tur(mb, vektorler, etiketler, *zamana_gore_bol(zaman), 0)
    ozet = {k: {"rastgele_ort": float(np.mean([r[k] for r in rastgele])),
                "rastgele_std": float(np.std([r[k] for r in rastgele])), "zamana_gore": zamanli[k]}
            for k in rastgele[0]}
    print(f"{'kol':<22}{'rastgele (5 tohum)':>22}{'zamana göre':>14}")
    for k, s in ozet.items():
        print(f"{k:<22}{100 * s['rastgele_ort']:>14.1f}% ±{100 * s['rastgele_std']:.1f}{100 * s['zamana_gore']:>13.1f}%")
    Path("sonuclar/8_reels_kapak.json").write_text(json.dumps(
        {"n": int(len(secili)), "tohum_sayisi": len(tohumlar), "ozet": ozet}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
