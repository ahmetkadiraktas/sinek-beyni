"""Deney bekçisi: gösterim (şov) için yapılan hiçbir değişiklik deney sonuçlarını değiştirmemeli.

Değerler 2026-11-01'de, SONUCLAR.md ile birebir uyumlu koddan alındı (doğruluklar 1/200'ün katı, tam eşitlik).
Bir değer değişirse: deney kodu ya da verisi değişmiş demektir. Gösterim işine devam etmeden önce nedeni bul.
"""
import numpy as np
import pytest

import deney_kedi_kopek
import deney_uc_yontem
from gercek_devre import mb_yukle

KEDI_KOPEK = {  # (tohum, atla) -> koşul -> başarı
    (0, 0): {"sinek": 0.96, "lojistik (koku)": 1.0, "karışık etiket": 0.465},
    (0, 1): {"sinek": 0.75, "lojistik (koku)": 0.53, "karışık etiket": 0.44},
    (1, 0): {"sinek": 1.0, "lojistik (koku)": 1.0, "karışık etiket": 0.47},
    (1, 1): {"sinek": 0.73, "lojistik (koku)": 0.58, "karışık etiket": 0.48},
}
IKI_KOL_ZOR = {  # tohum -> kol -> başarı (zor mod)
    0: {"1. bizim devre (rastgele)": 0.795, "3. gerçek, sıralı eşleme": 0.76},
    1: {"1. bizim devre (rastgele)": 0.785, "3. gerçek, sıralı eşleme": 0.725},
}


@pytest.fixture(scope="module")
def veri():
    v = np.load("veri/clip.npz")
    return v["vektorler"], v["etiketler"]


@pytest.mark.parametrize("anahtar", list(KEDI_KOPEK))
def test_kedi_kopek_sonuclari_degismedi(veri, anahtar):
    tohum, atla = anahtar
    sonuc, _, _ = deney_kedi_kopek.tek_tur(*veri, atla, tohum)
    assert {k: sonuc[k] for k in KEDI_KOPEK[anahtar]} == KEDI_KOPEK[anahtar]


@pytest.mark.parametrize("tohum", list(IKI_KOL_ZOR))
def test_iki_kol_sonuclari_degismedi(veri, tohum):
    sonuc = deney_uc_yontem.tek_tur(mb_yukle(), *veri, 1, tohum)
    assert {k: sonuc[k] for k in IKI_KOL_ZOR[tohum]} == IKI_KOL_ZOR[tohum]
