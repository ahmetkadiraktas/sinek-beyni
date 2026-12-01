"""İki kol (Kadir, 2026-11-01): bizim devre (rastgele) ve gerçek devre (sıralı eşleme). Ortak kurulum.

Deneme, nöron görünümü ve sonraki deneyler aynı kolları buradan alır; model tek kopya kalır.
"""
from dataclasses import dataclass

import numpy as np

from devre import Devre, kc_kodu, mbon
from gercek_devre import esdeger_rastgele, eslestir, gercek_devre, mb_yukle, sirali_esleme
from koku import KokuDonusumu, donusum_ogren, katmanli_bol, koklat
from simulasyon import Veri

HIZ = 0.05
N_KANAL = 56
KOLLAR = ("bizim", "gercek")
ADLAR = {"bizim": "bizim devre (rastgele)", "gercek": "gerçek devre (sıralı eşleme)"}


@dataclass(frozen=True)
class Kol:
    ad: str
    devre: Devre           # eğitimsiz
    esleme: np.ndarray     # PCA kanalı i -> glomerül esleme[i]
    donusum: KokuDonusumu  # CLIP -> 56 kanal, yalnız eğitimden öğrenilmiş


def kol_kur(ad: str, mb: dict, vektorler: np.ndarray, egitim: np.ndarray, tohum=0) -> Kol:
    donusum = donusum_ogren(vektorler[egitim], boyut=N_KANAL)
    if ad == "bizim":
        return Kol(ad, esdeger_rastgele(mb, tohum), np.arange(N_KANAL), donusum)
    devre = gercek_devre(mb)
    return Kol(ad, devre, sirali_esleme(devre), donusum)


def kokla(kol: Kol, vektorler: np.ndarray) -> np.ndarray:
    """CLIP vektörleri (n, 512) -> glomerül sırasında kokular (n, 56)."""
    return eslestir(koklat(kol.donusum, vektorler), kol.esleme)


def karar(devre: Devre, koku: np.ndarray) -> dict:
    """Tek koku, dopaminsiz: karar (1 = köpek), MBON değerleri, güven (-1..1), KC kodu."""
    kod = kc_kodu(devre, koku)
    yaklas, kac = (float(v) for v in mbon(devre, kod))
    toplam = yaklas + kac
    return {"karar": int(yaklas - kac > 0), "yaklas": yaklas, "kac": kac,
            "guven": (yaklas - kac) / toplam if toplam > 0 else 0.0, "kod": kod}


def kol_verisi(ad: str, tohum=0, mb: dict | None = None) -> tuple[Veri, Devre, Kol]:
    """Simülasyon/görünüm için: veri sırası (önce eğitim, sonra test), eğitimsiz devre, kol."""
    d = np.load("veri/clip.npz")
    egitim, test = katmanli_bol(d["etiketler"], tohum=tohum)
    kol = kol_kur(ad, mb if mb is not None else mb_yukle(), d["vektorler"], egitim, tohum)
    veri = Veri(d["vektorler"], kokla(kol, d["vektorler"]), d["etiketler"], tuple(str(y) for y in d["yollar"]),
                np.concatenate([egitim, test]), len(egitim), HIZ)
    return veri, kol.devre, kol
