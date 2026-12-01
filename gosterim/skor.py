"""Gösterim: doğruluk karşılaştırması.

- Bu ekrandaki test: gösterimdeki tek bölmenin test fotoğraflarında dört kol + aynı kokuyla lojistik regresyon.
- Deney ortalaması: SONUCLAR.md'deki 20 tohumluk (reels'te 5 tohumluk) sonuçlar, sonuç dosyalarından okunur.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from gosterim.gorevler import GOREVLER

SONUC = Path("sonuclar")


def _oku(ad: str) -> dict:
    yol = SONUC / ad
    return json.loads(yol.read_text()) if yol.exists() else {}


def deney_ortalamasi(gorev: str) -> dict:
    """kol -> (başarı, not). Değer yoksa o kol atlanır."""
    _, kaynak, ayar = GOREVLER[gorev]
    sonuc = {}
    if kaynak == "kedi_kopek":
        mod = "zor" if ayar["atla"] else "tam"
        uc = _oku("uc_yontem.json").get("ozet", {}).get(mod, {})
        k33 = _oku("3_3_kedi_kopek.json").get("ozet", {}).get("1. kanal yok" if ayar["atla"] else "tam (50 kanal)", {})
        for kol, anahtar in (("bizim", "1. bizim devre (rastgele)"), ("gercek", "3. gerçek, sıralı eşleme")):
            if anahtar in uc:
                sonuc[kol] = (uc[anahtar]["ort"], "20 tohum")
        if "lojistik (koku)" in k33:
            sonuc["lojistik"] = (k33["lojistik (koku)"]["ort"], "20 tohum, 50 kanal")
    elif kaynak == "pets":
        cift = " / ".join(ayar["cift"])
        irk = _oku("5_irk.json").get("ozet", {}).get(cift, {})
        for kol, anahtar in (("bizim", "bizim devre"), ("gercek", "gerçek devre (sıralı)"), ("lojistik", "lojistik (koku)")):
            if anahtar in irk:
                sonuc[kol] = (irk[anahtar]["ort"], "20 tohum")
        for k in _oku("6e_evrim2_dogruluk.json").get("kosular", []):
            if k["disari"] == cift:
                sonuc[f"{k['kol']}-evrim"] = (k["sonra"], "20 tohum, bu çifti görmeden evrimleşti")
    elif kaynak == "reels":
        o = _oku("8_reels_kapak.json").get("ozet", {})
        for kol, anahtar in (("bizim", "bizim (56)"), ("gercek", "gerçek devre (56)"), ("lojistik", "lojistik (56)")):
            if anahtar in o:
                sonuc[kol] = (o[anahtar]["rastgele_ort"], "5 tohum, 9.870 video")
        for k in _oku("8b_reels_evrim.json").get("kosular", []):
            sonuc[f"{k['kol']}-evrim"] = (k["sonra"], "zamana göre bölme, yeni videolar")
    return sonuc


def lojistik_bu_ekran(akis) -> float:
    """Gösterimdeki aynı bölme ve aynı kokuyla lojistik regresyon (kıyas)."""
    v = akis.veri
    egitim, test = v.sira[:v.n_egitim], v.sira[v.n_egitim:]
    model = LogisticRegression(max_iter=5000).fit(v.kokular[egitim], v.etiketler[egitim])
    return float((model.predict(v.kokular[test]) == v.etiketler[test]).mean())


def skor(gorev: str, kollar: dict) -> dict:
    """{satirlar: [{kol, ad, ekran, deney, not}]}; kollar: kol -> Akis."""
    from gosterim.sahne import ozet
    adlar = {"gercek": "Sinek (FlyWire)", "bizim": "Bizim devre", "gercek-evrim": "Sinek · evrimli",
             "bizim-evrim": "Bizim · evrimli", "lojistik": "Lojistik (kıyas)"}
    ekran = {kol: ozet(a)["test_basari"] for kol, a in kollar.items()}
    ekran["lojistik"] = lojistik_bu_ekran(kollar["bizim"])
    deney = deney_ortalamasi(gorev)
    satirlar = [{"kol": kol, "ad": adlar[kol], "ekran": round(ekran[kol], 4),
                 "deney": round(deney[kol][0], 4) if kol in deney else None,
                 "not": deney[kol][1] if kol in deney else ""}
                for kol in ("gercek", "bizim", "gercek-evrim", "bizim-evrim", "lojistik")]
    test_sayisi = len(next(iter(kollar.values())).veri.sira) - next(iter(kollar.values())).veri.n_egitim
    return {"satirlar": satirlar, "test_sayisi": int(test_sayisi), "sans": 0.5}
