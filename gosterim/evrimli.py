"""Gösterim: dört kol (bizim, sinek, ve evrimli sürümleri). Evrimli tarifler deney sonuç dosyalarından okunur.

- Irk çiftleri: 6e'de evrimin o çifti HİÇ görmeden (dışarıda bırakılarak) bulduğu tarif.
- Reels: 8b'nin tarifi (deneyde kötüleştirmişti; dürüst gösterim için).
- Kedi/köpek: iyi bir tarif yok; ırk çiftleri tarifi (6e, ilk koşu) taşınır, sonuç dürüstçe gösterilir.
Kısıt: bizim yapının glomerül tercihleri 6e'de kaydedilmedi; eşit tercihle yaklaşık kurulur. Sinek yapısınınki birebir.
"""
import json
from pathlib import Path

import numpy as np

from evrim2 import Genom
from gosterim.gorevler import GOREVLER

KOLLAR = ("bizim", "gercek", "bizim-evrim", "gercek-evrim")
SONUC_6E = Path("sonuclar/6e_evrim2_dogruluk.json")
SONUC_8B = Path("sonuclar/8b_reels_evrim.json")


def taban(kol: str) -> str:
    return kol.removesuffix("-evrim")


def evrimli_mi(kol: str) -> bool:
    return kol.endswith("-evrim")


def tarif(gorev: str, kol: str, n_pn: int = 56) -> tuple[Genom, str]:
    """(genom, açıklama) — açıklama sayfada gösterilir."""
    t = taban(kol)
    _, kaynak, ayar = GOREVLER[gorev]
    if kaynak == "reels":
        kosu = next(k for k in json.loads(SONUC_8B.read_text())["kosular"] if k["kol"] == t)
        aciklama = "reels verisinde evrimleşen tarif (deneyde yeni videolarda kötüleştirdi)"
    else:
        kosular = [k for k in json.loads(SONUC_6E.read_text())["kosular"] if k["kol"] == t]
        hedef = " / ".join(ayar["cift"]) if "cift" in ayar else None
        kosu = next((k for k in kosular if k["disari"] == hedef), kosular[0])
        aciklama = ("bu çifti hiç görmeden evrimleşen tarif" if hedef else
                    "ırk çiftleri için evrimleşen tarif (bu göreve taşındı)")
    g = kosu["genom"]
    if t == "bizim":
        aciklama += "; glomerül tercihleri kaydedilmediği için eşit (yaklaşık)"
    genom = Genom(glom=np.zeros(n_pn), girdi=g["girdi"], seyreklik=g["seyreklik"], hiz=g["hiz"], dereceli=g["dereceli"])
    return genom, aciklama
