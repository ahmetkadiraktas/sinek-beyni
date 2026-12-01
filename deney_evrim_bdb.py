"""Aşama 6c: birini dışarıda bırak evrim. 4 zor ırk çiftinin 3'ünde evrimleşir, görmediği 4. çiftte 20 dış bölmeyle sınanır.

Neden: Oxford setinde test çiftleri dışındaki çiftler (en zoru bile lojistikle %92,5) evrim için fazla kolay (6b).
Kullanım: .venv/bin/python deney_evrim_bdb.py   (4 dışarıda bırakılan çift x 2 başlangıç, paralel)
Çıktı: sonuclar/6c_evrim_bdb.json, sonuclar/evrim/bdb_*.npz
"""
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from deney_evrim import KLASOR
from deney_evrim_genel import degerlendir, gorev_kokulari
from deney_irk import CIFTLER
from evrim import EvrimAyari, evrimlestir_cok
from gercek_devre import mb_yukle

ISCI = 2  # fansız MacBook Air: en fazla 2 paralel işlem (Kadir, 2026-11-01)


def tek_kosu(kol_adi: str, disari: int, ayar: EvrimAyari, tohum: int = 0) -> dict:
    veri, mb = np.load("veri/pets/clip.npz"), mb_yukle()
    egitim = [c for i, c in enumerate(CIFTLER) if i != disari]
    gorevler, sablon = [], None
    for c in egitim:
        kokular, etiketler, sablon = gorev_kokulari(veri, c, kol_adi, mb, tohum)
        gorevler.append((kokular, etiketler))
    en_iyi, gecmis = evrimlestir_cok(sablon, gorevler, ayar, tohum)
    KLASOR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(KLASOR / f"bdb_{kol_adi}_{disari}.npz", pn_kc=en_iyi)
    test = degerlendir(en_iyi, kol_adi, mb, veri)
    disari_ad = " / ".join(CIFTLER[disari])
    return {"kol": kol_adi, "disari": disari_ad, "dogrulama_ilk": gecmis[0][0], "dogrulama_son": gecmis[-1][0],
            "gecmis": gecmis, "degisen_kc": int((en_iyi != sablon.pn_kc).any(axis=1).sum()),
            "gormedigi": test[disari_ad], "gordukleri": {k: v for k, v in test.items() if k != disari_ad}}


def _kosu(arg):
    return tek_kosu(*arg)


def main():
    ayar = EvrimAyari(nesil=40, ic_bolme=1)
    isler = [(k, i, ayar) for k in ("bizim", "gercek") for i in range(len(CIFTLER))]
    with ProcessPoolExecutor(max_workers=ISCI) as havuz:
        sonuclar = list(havuz.map(_kosu, isler))
    for s in sonuclar:
        g = s["gormedigi"]
        gorulen = np.mean([v["sonra"] - v["once"] for v in s["gordukleri"].values()])
        print(f"{s['kol']:<7} dışarıda: {s['disari'][:38]:<40} doğrulama %{100 * s['dogrulama_ilk']:.1f} -> "
              f"%{100 * s['dogrulama_son']:.1f} | görmediği çift %{100 * g['once']:.1f} -> %{100 * g['sonra']:.1f}"
              f" | gördüğü çiftlerde ort. {100 * gorulen:+.1f} puan")
    Path("sonuclar/6c_evrim_bdb.json").write_text(
        json.dumps({"ayar": asdict(ayar), "kosular": sonuclar}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
