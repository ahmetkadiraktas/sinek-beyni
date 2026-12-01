"""Aşama 6b: çok görevli evrim. Bağlantılar 8 eğitim ırk çiftinde evrimleşir, evrimin hiç görmediği
4 test çiftinde (deney_irk.CIFTLER, ırkları eğitim havuzunda yok) 20 tohumla sınanır.

Her eğitim çifti kendi PCA'sıyla (deney_irk gibi) 56 kanala çevrilir; kanal i = o görevin i. en bilgili yönü.
Kullanım: .venv/bin/python deney_evrim_genel.py   (2 başlangıç x 3 evrim tohumu, paralel)
Çıktı: sonuclar/6b_evrim_genel.json, sonuclar/evrim/genel_*.npz
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from deney_evrim import KLASOR, test_basarisi
from deney_irk import CIFTLER, cift_verisi
from evrim import EvrimAyari, evrimlestir_cok
from gercek_devre import mb_yukle
from kollar import HIZ, kokla, kol_kur
from koku import donusum_ogren, katmanli_bol, koklat

EGITIM_CIFT_SAYISI = 8

ISCI = 2  # fansız MacBook Air: en fazla 2 paralel işlem (Kadir, 2026-11-01)


def havuz(veri) -> list[tuple]:
    """Test çiftlerinin ırkları dışındaki aynı türden (kedi-kedi, köpek-köpek) bütün çiftler."""
    yasak = {ad for c in CIFTLER for ad in c}
    adlar = [str(a) for a in veri["irk_adlari"] if a not in yasak]
    kopek = {a: bool(veri["kopek_mi"][veri["irklar"] == list(veri["irk_adlari"]).index(a)][0]) for a in adlar}
    return [(a, b) for i, a in enumerate(adlar) for b in adlar[i + 1:] if kopek[a] == kopek[b]]


def zorluk(veri, cift) -> float:
    """Lojistik regresyonun (56 kanal, tek bölme) başarısı: düşük = zor çift."""
    from sklearn.linear_model import LogisticRegression
    v, e = cift_verisi(veri, cift)
    eg, te = katmanli_bol(e, tohum=0)
    k = koklat(donusum_ogren(v[eg], boyut=56), v)
    return float(LogisticRegression(max_iter=3000).fit(k[eg], e[eg]).score(k[te], e[te]))


def zor_ciftler(veri, tohum: int, aday=16) -> list[tuple]:
    """Havuzun en zor `aday` çiftinden, tohuma göre 8'i."""
    sirali = sorted(havuz(veri), key=lambda c: zorluk(veri, c))[:aday]
    secim = np.random.default_rng(700 + tohum).choice(len(sirali), EGITIM_CIFT_SAYISI, replace=False)
    return sorted(sirali[i] for i in secim)


def egitim_ciftleri(veri, tohum: int) -> list[tuple]:
    """Test çiftlerinin ırkları dışında, aynı türden (kedi-kedi, köpek-köpek) rastgele çiftler."""
    yasak = {ad for c in CIFTLER for ad in c}
    adlar = [a for a in veri["irk_adlari"] if a not in yasak]
    kopek = {a: bool(veri["kopek_mi"][veri["irklar"] == list(veri["irk_adlari"]).index(a)][0]) for a in adlar}
    rng, ciftler = np.random.default_rng(500 + tohum), set()
    while len(ciftler) < EGITIM_CIFT_SAYISI:
        a, b = rng.choice(adlar, 2, replace=False)
        if kopek[a] == kopek[b]:
            ciftler.add(tuple(sorted((str(a), str(b)))))
    return sorted(ciftler)


def gorev_kokulari(veri, cift, kol_adi, mb, tohum) -> tuple:
    vektorler, etiketler = cift_verisi(veri, cift)
    tum = np.arange(len(etiketler))
    kol = kol_kur(kol_adi, mb, vektorler, tum, tohum)
    return kokla(kol, vektorler), etiketler, kol.devre


def degerlendir(pn_kc, kol_adi, mb, veri, tohumlar=range(20)) -> dict:
    """Test çiftlerinde (evrimin görmediği) başlangıç ve evrimleşmiş devre, 20 dış bölme."""
    sonuc = {}
    for cift in CIFTLER:
        vektorler, etiketler = cift_verisi(veri, cift)
        once, sonra = [], []
        for t in tohumlar:
            egitim, test = katmanli_bol(etiketler, tohum=t)
            kol = kol_kur(kol_adi, mb, vektorler, egitim, t)
            kokular = kokla(kol, vektorler)
            once.append(test_basarisi(kol.devre, kokular, etiketler, egitim, test, HIZ))
            sonra.append(test_basarisi(replace(kol.devre, pn_kc=pn_kc), kokular, etiketler, egitim, test, HIZ))
        sonuc[" / ".join(cift)] = {"once": float(np.mean(once)), "sonra": float(np.mean(sonra))}
    return sonuc


def tek_kosu(kol_adi: str, tohum: int, ayar: EvrimAyari, zor: bool = False) -> dict:
    veri, mb = np.load("veri/pets/clip.npz"), mb_yukle()
    ciftler = zor_ciftler(veri, tohum) if zor else egitim_ciftleri(veri, tohum)
    gorevler = []
    for c in ciftler:
        kokular, etiketler, sablon = gorev_kokulari(veri, c, kol_adi, mb, tohum)
        gorevler.append((kokular, etiketler))
    en_iyi, gecmis = evrimlestir_cok(sablon, gorevler, ayar, tohum)
    KLASOR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(KLASOR / f"genel{'_zor' if zor else ''}_{kol_adi}_{tohum}.npz", pn_kc=en_iyi)
    return {"kol": kol_adi, "tohum": tohum, "egitim_ciftleri": [" / ".join(c) for c in ciftler],
            "dogrulama_ilk": gecmis[0][0], "dogrulama_son": gecmis[-1][0], "gecmis": gecmis,
            "degisen_kc": int((en_iyi != sablon.pn_kc).any(axis=1).sum()),
            "test": degerlendir(en_iyi, kol_adi, mb, veri)}


def _kosu(arg):
    return tek_kosu(*arg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zor", action="store_true", help="eğitim çiftleri havuzun en zorlarından")
    args = parser.parse_args()
    ayar = EvrimAyari(nesil=40, ic_bolme=1)
    isler = [(k, t, ayar, args.zor) for k in ("bizim", "gercek") for t in range(3)]
    with ProcessPoolExecutor(max_workers=ISCI) as havuz:
        sonuclar = list(havuz.map(_kosu, isler))
    for s in sonuclar:
        print(f"{s['kol']:<7} t{s['tohum']}  doğrulama (8 çift) %{100 * s['dogrulama_ilk']:.1f} -> %{100 * s['dogrulama_son']:.1f}"
              f"  değişen KC {s['degisen_kc']}")
        for cift, d in s["test"].items():
            print(f"      {cift[:40]:<42} test %{100 * d['once']:.1f} -> %{100 * d['sonra']:.1f}")
    Path(f"sonuclar/6{'c_evrim_zor' if args.zor else 'b_evrim_genel'}.json").write_text(
        json.dumps({"ayar": asdict(ayar), "kosular": sonuclar}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
