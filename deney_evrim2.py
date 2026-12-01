"""Aşama 6d: Evrim 2.0, birini dışarıda bırak. Genler 3 zor çiftte evrimleşir, görmediği 4. çiftte 20 dış bölmeyle sınanır.

Kıyas: başlangıç genomu (deneydeki varsayılan: 4 girdi, %5, hız 0,05, açık/kapalı kod) ve lojistik (koku).
Kullanım: .venv/bin/python deney_evrim2.py
Çıktı: sonuclar/6d_evrim2.json, sonuclar/6d_evrim2_cikti.txt
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from deney_evrim_genel import gorev_kokulari
from deney_irk import CIFTLER, cift_verisi
from devre import egit, tahmin
from evrim2 import Evrim2Ayari, baslangic_genomu, evrimlestir2, gelistir
from gercek_devre import mb_yukle
from kollar import kokla, kol_kur
from koku import katmanli_bol

ISCI = 2  # fansız MacBook Air: en fazla 2 paralel işlem (Kadir, 2026-11-01)


def degerlendir(genom, kol_adi, mb, veri, cift, tohumlar=range(20)) -> float:
    vektorler, etiketler = cift_verisi(veri, cift)
    sonuc = []
    for t in tohumlar:
        egitim, test = katmanli_bol(etiketler, tohum=t)
        kol = kol_kur(kol_adi, mb, vektorler, egitim, t)
        kokular = kokla(kol, vektorler)
        devre = gelistir(genom, kol.devre.pn_kc.shape[0], np.random.default_rng(10_000 + t),
                         kol.devre if kol_adi == "gercek" else None)
        egitilmis = egit(devre, kokular[egitim], etiketler[egitim], genom.hiz)
        sonuc.append((tahmin(egitilmis, kokular[test]) == etiketler[test]).mean())
    return float(np.mean(sonuc))


def lojistik(veri, cift, tohumlar=range(20)) -> float:
    vektorler, etiketler = cift_verisi(veri, cift)
    sonuc = []
    for t in tohumlar:
        egitim, test = katmanli_bol(etiketler, tohum=t)
        kokular = kokla(kol_kur("bizim", mb_yukle(), vektorler, egitim, t), vektorler)
        sonuc.append(LogisticRegression(max_iter=5000).fit(kokular[egitim], etiketler[egitim])
                     .score(kokular[test], etiketler[test]))
    return float(np.mean(sonuc))


def tek_kosu(kol_adi: str, disari: int, ayar: Evrim2Ayari, tohum: int = 0) -> dict:
    veri, mb = np.load("veri/pets/clip.npz"), mb_yukle()
    gorevler, sablon = [], None
    for i, c in enumerate(CIFTLER):
        if i != disari:
            kokular, etiketler, sablon = gorev_kokulari(veri, c, kol_adi, mb, tohum)
            gorevler.append((kokular, etiketler))
    en_iyi, gecmis = evrimlestir2(gorevler, ayar, tohum, sablon=sablon if kol_adi == "gercek" else None)
    cift = CIFTLER[disari]
    p = np.exp(en_iyi.glom - en_iyi.glom.max())
    p /= p.sum()
    return {
        "kol": kol_adi, "disari": " / ".join(cift), "gecmis": gecmis,
        "genom": {"girdi": en_iyi.girdi, "seyreklik": en_iyi.seyreklik, "hiz": en_iyi.hiz, "dereceli": en_iyi.dereceli,
                  "ilk5_kanal_payi": float(p[:5].sum()), "glom_en_cok": np.argsort(-p)[:5].tolist()},
        "once": degerlendir(baslangic_genomu(), kol_adi, mb, veri, cift),
        "sonra": degerlendir(en_iyi, kol_adi, mb, veri, cift),
    }


def _kosu(arg):
    return tek_kosu(*arg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sadece-dogruluk", action="store_true", help="6e: puanda güven terimi yok")
    args = parser.parse_args()
    ayar = Evrim2Ayari(guven_agirligi=0.0 if args.sadece_dogruluk else 0.5)
    isler = [(k, i, ayar) for k in ("bizim", "gercek") for i in range(len(CIFTLER))]
    with ProcessPoolExecutor(max_workers=ISCI) as havuz:
        sonuclar = list(havuz.map(_kosu, isler))
    veri = np.load("veri/pets/clip.npz")
    lojistikler = {" / ".join(c): lojistik(veri, c) for c in CIFTLER}
    for s in sonuclar:
        g = s["genom"]
        print(f"{s['kol']:<7} dışarıda: {s['disari'][:36]:<38} görmediği çift %{100 * s['once']:.1f} -> "
              f"%{100 * s['sonra']:.1f} (lojistik %{100 * lojistikler[s['disari']]:.1f}) | genom: girdi {g['girdi']}, "
              f"seyreklik {g['seyreklik']:.3f}, hız {g['hiz']:.3f}, dereceli {g['dereceli']:.2f}, "
              f"ilk 5 kanal payı {g['ilk5_kanal_payi']:.2f}")
    Path("sonuclar/6e_evrim2_dogruluk.json" if args.sadece_dogruluk else "sonuclar/6d_evrim2.json").write_text(json.dumps(
        {"ayar": asdict(ayar), "lojistik": lojistikler, "kosular": sonuclar}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
