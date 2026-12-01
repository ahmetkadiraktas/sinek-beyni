import numpy as np

from deney_ayar import KOMBINASYONLAR, VARSAYILAN, ayarlar, coklu_tur, etiket, tek_tur
from devre import devre_kur, egit


def test_ayarlar_varsayilani_bir_kez_icerir_tekliler_tek_ayar_degistirir():
    liste = ayarlar()
    tekliler = liste[:len(liste) - len(KOMBINASYONLAR)]
    assert liste.count(VARSAYILAN) == 1
    assert all(sum(a[k] != VARSAYILAN[k] for k in a) <= 1 for a in tekliler)
    assert all(set(a) == set(VARSAYILAN) for a in liste)


def test_etiket_yalniz_farkli_ayari_yazar():
    assert etiket(VARSAYILAN) == "varsayılan"
    assert etiket({**VARSAYILAN, "hiz": 0.5}) == "hiz=0.5"


def test_tek_tur_bir_egit_ile_ayni():
    rng = np.random.default_rng(0)
    x, y = rng.random((40, 50)), np.repeat([0, 1], 20)
    devre = devre_kur()
    assert (coklu_tur(devre, x, y, 0.2, 1).kc_kac == egit(devre, x, y, 0.2).kc_kac).all()


def test_tek_tur_sinek_ve_tavan_doner():
    rng = np.random.default_rng(1)
    etiketler = np.repeat([0, 1], 50)
    vektorler = rng.standard_normal((2, 64))[etiketler] + 0.5 * rng.standard_normal((100, 64))
    sonuc = tek_tur(vektorler, etiketler, {**VARSAYILAN, "n_kc": 500}, atla=0, tohum=0)
    assert set(sonuc) == {"sinek", "tavan"} and sonuc["sinek"] > 0.8
