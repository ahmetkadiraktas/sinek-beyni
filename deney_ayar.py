"""Aşama 3.4: öğrenme kuralı ve devre ayarları; zor moddaki ~12 puanlık kayıp nereden?

Önce her seferinde tek ayar değişir, sonra umut veren kombinasyonlar denenir. Her ayar için:
- sinek: dopamin kuralıyla öğrenen devre
- tavan: aynı KC koduna en iyi doğrusal okuma (lojistik). Sinek ile tavan arası = kuralın kaybı.
Çıktı: ekrana tablo, sonuclar/3_4_ayar.json
"""
import json
from functools import reduce
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from devre import devre_kur, egit, kc_kodu, tahmin
from koku import donusum_ogren, katmanli_bol, koklat

VARSAYILAN = {"hiz": 0.2, "tur": 1, "seyreklik": 0.05, "n_kc": 2000}
TARAMA = {
    "hiz": [0.05, 0.1, 0.2, 0.5],
    "tur": [1, 3, 5],
    "seyreklik": [0.02, 0.05, 0.1],
    "n_kc": [500, 2000, 5000],
}
KOMBINASYONLAR = [
    {"hiz": 0.02},
    {"hiz": 0.05, "seyreklik": 0.02},
    {"hiz": 0.05, "n_kc": 5000},
    {"hiz": 0.05, "seyreklik": 0.02, "n_kc": 5000},
]
MODLAR = {"tam": 0, "zor (1. kanal yok)": 1}


def ayarlar() -> list[dict]:
    """Varsayılan bir kez, sonra her ayarın varsayılan dışı değerleri, en sonda kombinasyonlar."""
    tekli = [
        {**VARSAYILAN, ad: deger} for ad, degerler in TARAMA.items() for deger in degerler if deger != VARSAYILAN[ad]
    ]
    return [dict(VARSAYILAN)] + tekli + [{**VARSAYILAN, **k} for k in KOMBINASYONLAR]


def coklu_tur(devre, x, y, hiz, tur):
    return reduce(lambda d, _: egit(d, x, y, hiz), range(tur), devre)


def tek_tur(vektorler, etiketler, ayar: dict, atla: int, tohum: int) -> dict:
    egitim, test = katmanli_bol(etiketler, tohum=tohum)
    kokular = koklat(donusum_ogren(vektorler[egitim]), vektorler)[:, atla:]
    x_eg, y_eg, x_te, y_te = kokular[egitim], etiketler[egitim], kokular[test], etiketler[test]
    devre = devre_kur(n_pn=kokular.shape[1], n_kc=ayar["n_kc"], seyreklik=ayar["seyreklik"], tohum=tohum)
    sinek = coklu_tur(devre, x_eg, y_eg, ayar["hiz"], ayar["tur"])
    okuma = LogisticRegression(max_iter=5000).fit(kc_kodu(devre, x_eg), y_eg)
    return {
        "sinek": float((tahmin(sinek, x_te) == y_te).mean()),
        "tavan": float((okuma.predict(kc_kodu(devre, x_te)) == y_te).mean()),
    }


def ozetle(sonuclar: list[dict]) -> dict:
    return {k: {"ort": float(np.mean([s[k] for s in sonuclar])), "std": float(np.std([s[k] for s in sonuclar]))}
            for k in ("sinek", "tavan")}


def etiket(ayar: dict) -> str:
    farkli = [f"{k}={v}" for k, v in ayar.items() if v != VARSAYILAN[k]]
    return ", ".join(farkli) or "varsayılan"


def main(tohumlar=range(20)):
    veri = np.load("veri/clip.npz")
    vektorler, etiketler = veri["vektorler"], veri["etiketler"]
    tablo = [
        {"ayar": ayar, "etiket": etiket(ayar), "modlar": {
            mod: ozetle([tek_tur(vektorler, etiketler, ayar, atla, t) for t in tohumlar])
            for mod, atla in MODLAR.items()}}
        for ayar in ayarlar()
    ]
    print(f"{'ayar':<18}" + "".join(f"{m + ': sinek / tavan':>34}" for m in MODLAR))
    for satir in tablo:
        hucreler = [f"{s['sinek']['ort']:>8.1%} ±{s['sinek']['std']:.1%} / {s['tavan']['ort']:.1%}"
                    for s in satir["modlar"].values()]
        print(f"{satir['etiket']:<18}" + "".join(f"{h:>34}" for h in hucreler))
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/3_4_ayar.json").write_text(
        json.dumps({"tohum_sayisi": len(tohumlar), "tablo": tablo}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
