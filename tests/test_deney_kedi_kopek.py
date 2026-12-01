import numpy as np

from deney_kedi_kopek import KOSULLAR, kafes_analizi, tek_tur


def _ayrisabilir_vektorler(n=200, d=64):
    rng = np.random.default_rng(0)
    etiketler = np.repeat([0, 1], n // 2)
    merkezler = rng.standard_normal((2, d))
    return merkezler[etiketler] + 0.5 * rng.standard_normal((n, d)), etiketler


def test_tek_tur_ayrisabilir_veride_sinek_ogrenir():
    vektorler, etiketler = _ayrisabilir_vektorler()
    sonuc, test, tahminler = tek_tur(vektorler, etiketler, atla=0, tohum=0)
    assert set(sonuc) == set(KOSULLAR)
    assert sonuc["sinek"] > 0.9
    assert len(test) == len(tahminler) == 40


def test_zor_modda_kanal_sayisi_azalir_ve_calisir():
    vektorler, etiketler = _ayrisabilir_vektorler()
    sonuc, _, _ = tek_tur(vektorler, etiketler, atla=5, tohum=0)
    assert 0 <= sonuc["sinek"] <= 1


def test_kafes_analizi_ayri_basari_verir():
    etiketler = np.array([0, 1, 0, 1])
    kafes = np.array([0.9, 0.9, 0.1, 0.1])
    turlar = [({}, np.array([0, 1, 2, 3]), np.array([0, 0, 0, 1]))]
    sonuc = kafes_analizi(turlar, etiketler, kafes)
    assert sonuc == {"kafesli": 0.5, "kafessiz": 1.0, "kafesli_oran": 0.5}
