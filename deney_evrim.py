"""Aşama 6: evrim deneyi. Irk çiftlerinde PN -> KC bağlantıları evrimleşir; test seti evrime gösterilmez.

Her koşu: dış bölme (tohum) -> eğitim 320 / test 80. Evrim yalnız eğitim setinin içinde (doğrulama) puanlar.
Sonra başlangıç ve evrimleşmiş devre tüm eğitim setiyle eğitilip test edilir.
Kullanım: .venv/bin/python deney_evrim.py --pilot     (tek çift, tek koşu)
          .venv/bin/python deney_evrim.py             (4 çift x 2 başlangıç x 3 tohum, paralel)
Çıktı: sonuclar/6_evrim.json, evrimleşmiş bağlantılar sonuclar/evrim/*.npz
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from deney_irk import CIFTLER, cift_verisi
from devre import egit, tahmin
from evrim import EvrimAyari, evrimlestir
from gercek_devre import mb_yukle
from kollar import kokla, kol_kur
from koku import katmanli_bol

KLASOR = Path("sonuclar/evrim")

ISCI = 2  # fansız MacBook Air: en fazla 2 paralel işlem (Kadir, 2026-11-01)


def test_basarisi(devre, kokular, etiketler, egitim, test, hiz) -> float:
    return float((tahmin(egit(devre, kokular[egitim], etiketler[egitim], hiz), kokular[test]) == etiketler[test]).mean())


def tek_kosu(cift: tuple, kol_adi: str, tohum: int, ayar: EvrimAyari) -> dict:
    v = np.load("veri/pets/clip.npz")
    vektorler, etiketler = cift_verisi(v, cift)
    egitim, test = katmanli_bol(etiketler, tohum=tohum)
    kol = kol_kur(kol_adi, mb_yukle(), vektorler, egitim, tohum)
    kokular = kokla(kol, vektorler)
    en_iyi, gecmis = evrimlestir(kol.devre, kokular[egitim], etiketler[egitim], ayar, tohum)
    evrimli = replace(kol.devre, pn_kc=en_iyi)
    KLASOR.mkdir(parents=True, exist_ok=True)
    ad = f"{cift[0]}_{cift[1]}_{kol_adi}_{tohum}".replace(" ", "-")
    np.savez_compressed(KLASOR / f"{ad}.npz", pn_kc=en_iyi)
    lojistik = LogisticRegression(max_iter=5000).fit(kokular[egitim], etiketler[egitim])
    return {
        "cift": " / ".join(cift), "kol": kol_adi, "tohum": tohum,
        "once": test_basarisi(kol.devre, kokular, etiketler, egitim, test, ayar.hiz),
        "sonra": test_basarisi(evrimli, kokular, etiketler, egitim, test, ayar.hiz),
        "lojistik": float((lojistik.predict(kokular[test]) == etiketler[test]).mean()),
        "dogrulama_ilk": gecmis[0][0], "dogrulama_son": gecmis[-1][0],
        "degisen_kc": int((en_iyi != kol.devre.pn_kc).any(axis=1).sum()), "gecmis": gecmis,
    }


def _kosu(arg):
    return tek_kosu(*arg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    ayar = EvrimAyari(nesil=40)
    isler = [(("Birman", "Ragdoll"), "bizim", 0, ayar)] if args.pilot else \
        [(c, k, t, ayar) for c in CIFTLER for k in ("bizim", "gercek") for t in range(3)]
    with ProcessPoolExecutor(max_workers=min(ISCI, len(isler))) as havuz:
        sonuclar = list(havuz.map(_kosu, isler))
    for s in sonuclar:
        print(f"{s['cift'][:34]:<36}{s['kol']:<8}t{s['tohum']}  test önce %{100 * s['once']:.1f} -> sonra "
              f"%{100 * s['sonra']:.1f} (lojistik %{100 * s['lojistik']:.1f})  doğrulama %{100 * s['dogrulama_ilk']:.1f}"
              f" -> %{100 * s['dogrulama_son']:.1f}  değişen KC {s['degisen_kc']}")
    Path("sonuclar").mkdir(exist_ok=True)
    yol = Path("sonuclar/6_evrim_pilot.json" if args.pilot else "sonuclar/6_evrim.json")
    yol.write_text(json.dumps({"ayar": asdict(ayar), "kosular": sonuclar}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
