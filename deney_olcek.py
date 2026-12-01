"""Deney 12c: ödül ölçeği duyarlılığı (SONUCLAR.md 12c). Çıktı: sonuclar/12c_olcek.json."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from bagimlilik import Ayar, calistir, olc

OLCEKLER = (0.5, 1.0, 2.0)
ORTALAMA = {"rastgele": 0.2272, "algoritma": 0.4205}
KLER = (0.0, 1.0)
TOHUMLAR = range(20)


def telefonlar(olcek: float) -> dict:
    return {"rastgele akış": {"telefon": "rastgele", "olcek": olcek},
            "algoritma akışı": {"telefon": "algoritma", "olcek": olcek},
            "sabit (rastgele ort.)": {"telefon": "kumar", "p": 1.0, "ortalama": ORTALAMA["rastgele"] * olcek},
            "sabit (algoritma ort.)": {"telefon": "kumar", "p": 1.0, "ortalama": ORTALAMA["algoritma"] * olcek}}


def tek(hucre) -> dict:
    olcek, ad, k, tohum = hucre
    ayar = Ayar(k=k, tohum=tohum, **telefonlar(olcek)[ad])
    return {"olcek": olcek, "telefon": ad, "k": k, "tohum": tohum, **olc(calistir(ayar), ayar.adim - ayar.olcum, ayar.adim)}


def main() -> None:
    hucreler = [(o, ad, k, t) for o in OLCEKLER for ad in telefonlar(1.0) for k in KLER for t in TOHUMLAR]
    with ProcessPoolExecutor() as havuz:
        satirlar = list(havuz.map(tek, hucreler, chunksize=4))
    ozet = []
    for o, ad, k in product(OLCEKLER, telefonlar(1.0), KLER):
        g = [s for s in satirlar if s["olcek"] == o and s["telefon"] == ad and s["k"] == k]
        ozet.append({"olcek": o, "telefon": ad, "k": k, "yemek": float(np.mean([s["yemek_payi"] for s in g])),
                     "aclik": float(np.mean([s["ort_aclik"] for s in g])),
                     "olen_sinek": sum(s["olum"] > 0 for s in g), "olum": int(sum(s["olum"] for s in g))})
    Path("sonuclar/12c_olcek.json").write_text(json.dumps({"ham": satirlar, "ozet": ozet}, ensure_ascii=False))
    print("| Ölçek | Telefon | Kol | Yemek | Ort. açlık | Ölen sinek | Ölüm |\n| --- | --- | --- | --- | --- | --- | --- |")
    for s in ozet:
        print(f"| x{s['olcek']} | {s['telefon']} | {'AB'[int(s['k'])]} | %{100 * s['yemek']:.1f} | {s['aclik']:.3f} | {s['olen_sinek']}/20 | {s['olum']} |")


if __name__ == "__main__":
    main()
