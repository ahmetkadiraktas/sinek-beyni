import numpy as np

from koku import donusum_ogren, katmanli_bol, koklat


def test_koku_50_boyutlu_ve_0_1_arasinda():
    v = np.random.default_rng(0).standard_normal((200, 512))
    kokular = koklat(donusum_ogren(v), v)
    assert kokular.shape == (200, 50)
    assert kokular.min() >= 0 and kokular.max() <= 1


def test_donusum_yalniz_egitimden_ogrenilir_test_degeri_kirpilir():
    rng = np.random.default_rng(1)
    egitim = rng.standard_normal((100, 20))
    uc_deger = 100 * np.ones((1, 20))
    assert koklat(donusum_ogren(egitim, boyut=5), uc_deger).max() <= 1


def test_katmanli_bol_oranlari_korur_ve_ortusmez():
    etiketler = np.repeat([0, 1], 500)
    egitim, test = katmanli_bol(etiketler)
    assert len(egitim) == 800 and len(test) == 200
    assert etiketler[test].mean() == 0.5
    assert not set(egitim) & set(test)
