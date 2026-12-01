"""Aşama 7: koku kanalı sayısı (Kadir'in fikri). 56 yerine 128 / 256 / 512 kanal, yalnız bizim yapıda.

Kanal: CLIP -> PCA N kanal (yalnız eğitimden). PCA eğitim fotoğrafı sayısından fazla yön çıkaramaz; N buna yetmezse
(ırk çiftlerinde 512 > 320) PCA yerine ham 512 CLIP sayısı (her boyut 0-1'e ölçeklenir) kullanılır.
Ayarlar: varsayılan (4 girdi, %5, hız 0,05, açık/kapalı) ve 6e'de evrimin bulduğu (11 girdi, %25, hız 0,06, dereceli 0,8).
Görevler: 4 ırk çifti + kedi/köpek zor mod (PCA 2..N+1). 20 tohum, tek işlem (fansız Mac).
Çıktı: ekrana tablo, sonuclar/7_kanal.json
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from deney_irk import CIFTLER, cift_verisi
from devre import egit, tahmin
from evrim2 import Genom, gelistir
from koku import KokuDonusumu, donusum_ogren, katmanli_bol, koklat

KANALLAR = (56, 128, 256, 512)
AYARLAR = {
    "varsayılan": {"girdi": 4, "seyreklik": 0.05, "hiz": 0.05, "dereceli": 0.0},
    "evrim ayarı": {"girdi": 11, "seyreklik": 0.25, "hiz": 0.06, "dereceli": 0.8},
}
N_KC = 2597


def donusum(vektorler: np.ndarray, egitim: np.ndarray, n: int, atla: int) -> KokuDonusumu:
    """PCA ile n kanal; eğitim örneği yetmiyorsa ham CLIP boyutları (birim eksenler).
    CLIP 512 boyutlu: zor modda (atla > 0) en fazla 512 - atla kanal kalır."""
    if min(n + atla, vektorler.shape[1]) < len(egitim):
        d = donusum_ogren(vektorler[egitim], boyut=min(n + atla, vektorler.shape[1]))
        return KokuDonusumu(d.ortalama, d.eksenler[atla:], d.alt[atla:], d.ust[atla:])
    eksen = np.eye(vektorler.shape[1])[:n]
    izdusum = vektorler[egitim] - vektorler[egitim].mean(axis=0)
    alt, ust = np.percentile(izdusum[:, :n], [1, 99], axis=0)
    return KokuDonusumu(vektorler[egitim].mean(axis=0), eksen, alt, ust)


def tek_tur(vektorler, etiketler, n: int, atla: int, tohum: int) -> dict:
    egitim, test = katmanli_bol(etiketler, tohum=tohum)
    kokular = koklat(donusum(vektorler, egitim, n, atla), vektorler)
    y_eg, y_te = etiketler[egitim], etiketler[test]
    sonuc = {}
    for ad, a in AYARLAR.items():
        genom = Genom(glom=np.zeros(kokular.shape[1]), **a)
        devre = gelistir(genom, N_KC, np.random.default_rng(10_000 + tohum))
        sonuc[ad] = float((tahmin(egit(devre, kokular[egitim], y_eg, genom.hiz), kokular[test]) == y_te).mean())
    sonuc["lojistik"] = float(LogisticRegression(max_iter=5000).fit(kokular[egitim], y_eg).score(kokular[test], y_te))
    return sonuc


def gorevler():
    pets = np.load("veri/pets/clip.npz")
    for cift in CIFTLER:
        yield " / ".join(cift), *cift_verisi(pets, cift), 0
    kk = np.load("veri/clip.npz")
    yield "kedi / köpek zor mod", kk["vektorler"], kk["etiketler"], 1


def main(tohumlar=range(20)):
    ozet = {}
    for ad, vektorler, etiketler, atla in gorevler():
        for n in KANALLAR:
            turlar = [tek_tur(vektorler, etiketler, n, atla, t) for t in tohumlar]
            ozet[f"{ad} | {n}"] = {k: float(np.mean([s[k] for s in turlar])) for k in turlar[0]}
            s = ozet[f"{ad} | {n}"]
            print(f"{ad[:34]:<36}{n:>4} kanal  varsayılan %{100 * s['varsayılan']:.1f}  evrim ayarı "
                  f"%{100 * s['evrim ayarı']:.1f}  lojistik %{100 * s['lojistik']:.1f}", flush=True)
    Path("sonuclar/7_kanal.json").write_text(json.dumps({"tohum_sayisi": len(tohumlar), "ozet": ozet},
                                                        ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
