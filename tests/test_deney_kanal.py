import numpy as np

from deney_kanal import AYARLAR, donusum, tek_tur
from koku import koklat


def _veri(n=120, d=64):
    rng = np.random.default_rng(0)
    e = np.repeat([0, 1], n // 2)
    return rng.standard_normal((2, d))[e] + 0.8 * rng.standard_normal((n, d)), e


def test_donusum_pca_yetmezse_ham_boyutlara_gecer():
    v, _ = _veri()
    egitim = np.arange(30)
    pca = donusum(v, egitim, 10, 0)
    ham = donusum(v, egitim, 40, 0)  # 40 >= 30 eğitim örneği
    assert pca.eksenler.shape == (10, 64) and ham.eksenler.shape == (40, 64)
    assert np.allclose(ham.eksenler, np.eye(64)[:40])
    k = koklat(ham, v)
    assert k.shape == (120, 40) and k.min() >= 0 and k.max() <= 1


def test_tek_tur_tum_ayarlari_doner():
    v, e = _veri()
    sonuc = tek_tur(v, e, 16, 0, tohum=0)
    assert set(sonuc) == set(AYARLAR) | {"lojistik"} and all(0 <= x <= 1 for x in sonuc.values())


def test_zor_modda_kanal_sayisi_boyutu_asmaz():
    v, e = _veri(n=200, d=32)
    sonuc = tek_tur(v, e, 32, 1, tohum=0)  # 32 + 1 > 32 boyut: 31 kanal
    assert all(0 <= x <= 1 for x in sonuc.values())
