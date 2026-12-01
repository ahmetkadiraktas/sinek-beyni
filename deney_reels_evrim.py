"""Aşama 8b: Evrim 2.0 reels verisinde (kapak, MicroLens-100k).

Evrim yalnız eski videolarla (zamanca ilk %80) çalışır; her nesilde bu videolardan yeni bir alt küme (3000) seçilir.
Sınav: evrimin hiç görmediği yeni videolar (son %20). Kıyas: başlangıç genomu (varsayılan sinek) aynı bölmede.
Kollar: bizim (ham 512 kanal; glomerül tercihi 512 gen) ve gerçek devre (56, sıralı; kablolar sabit). 2 işlem.
Çıktı: sonuclar/8b_reels_evrim.json, 8b_reels_evrim_cikti.txt
"""
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from deney_reels_kapak import etiketle, ham_donusum, zamana_gore_bol
from devre import egit, tahmin
from evrim2 import Evrim2Ayari, baslangic_genomu, evrimlestir2, gelistir
from gercek_devre import mb_yukle
from kollar import kokla, kol_kur
from koku import koklat

ISCI = 2  # fansız MacBook Air (Kadir, 2026-11-01)
N_KC = 2597


def veri():
    d = np.load("veri/microlens/clip.npz")
    secili, etiketler = etiketle(d["izlenme"], d["ilk_zaman_ms"])
    vektorler, zaman = d["vektorler"][secili], d["ilk_zaman_ms"][secili]
    egitim, test = zamana_gore_bol(zaman)
    return vektorler, etiketler, egitim, test


def sinav(genom, kokular, etiketler, egitim, test, sablon, tekrar=3) -> float:
    """Tüm eski videolarla eğit, yeni videolarda sına; gelişim gürültüsü için 3 kablolamanın ortalaması."""
    sonuc = []
    for t in range(tekrar):
        devre = gelistir(genom, N_KC, np.random.default_rng(20_000 + t), sablon)
        sonuc.append((tahmin(egit(devre, kokular[egitim], etiketler[egitim], genom.hiz), kokular[test]) == etiketler[test]).mean())
    return float(np.mean(sonuc))


def tek_kosu(kol_adi: str, ayar: Evrim2Ayari) -> dict:
    vektorler, etiketler, egitim, test = veri()
    if kol_adi == "bizim":
        kokular, sablon = koklat(ham_donusum(vektorler, egitim), vektorler), None
    else:
        kol = kol_kur("gercek", mb_yukle(), vektorler, egitim, 0)
        kokular, sablon = kokla(kol, vektorler), kol.devre
    en_iyi, gecmis = evrimlestir2([(kokular[egitim], etiketler[egitim])], ayar, tohum=0, n_kc=N_KC, sablon=sablon)
    return {"kol": kol_adi, "gecmis": gecmis,
            "genom": {"girdi": en_iyi.girdi, "seyreklik": en_iyi.seyreklik, "hiz": en_iyi.hiz, "dereceli": en_iyi.dereceli},
            "once": sinav(baslangic_genomu(kokular.shape[1]), kokular, etiketler, egitim, test, sablon),
            "sonra": sinav(en_iyi, kokular, etiketler, egitim, test, sablon)}


def _kosu(arg):
    return tek_kosu(*arg)


def main():
    ayar = Evrim2Ayari(guven_agirligi=0.0, ornek=3000)
    with ProcessPoolExecutor(max_workers=ISCI) as havuz:
        sonuclar = list(havuz.map(_kosu, [("bizim", ayar), ("gercek", ayar)]))
    for s in sonuclar:
        g = s["genom"]
        print(f"{s['kol']:<7} yeni videolar: başlangıç %{100 * s['once']:.1f} -> evrim %{100 * s['sonra']:.1f} | "
              f"genom: girdi {g['girdi']}, seyreklik {g['seyreklik']:.3f}, hız {g['hiz']:.3f}, dereceli {g['dereceli']:.2f}"
              f" | puan {s['gecmis'][0][0]:.3f} -> {s['gecmis'][-1][0]:.3f}")
    Path("sonuclar/8b_reels_evrim.json").write_text(
        json.dumps({"ayar": asdict(ayar), "kosular": sonuclar}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
