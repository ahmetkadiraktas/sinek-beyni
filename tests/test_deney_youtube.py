import numpy as np

from deney_youtube import cogunluk, komsu_etiket, sabit_etiket


def test_sabit_etiket_ortancayi_gecen():
    assert sabit_etiket(np.array([1, 5, 3, 9])).tolist() == [0, 1, 0, 1]


def test_komsu_etiket_seviye_degisimini_ayiklar():
    # ilk 40 video ~100, sonraki 40 ~1000 izlenme: sabit eşik ilk yarıya hep 0 verirdi
    rng = np.random.default_rng(0)
    izlenme = np.concatenate([100 + rng.integers(-10, 10, 40), 1000 + rng.integers(-100, 100, 40)])
    tarih = np.array([f"2020-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(80)])
    y = komsu_etiket(izlenme, tarih, pencere=11)
    assert 0.3 < y[:35].mean() < 0.7 and 0.3 < y[45:].mean() < 0.7


def test_komsu_etiket_girdi_sirasini_korur():
    izlenme = np.array([10, 1, 10, 1, 10, 1, 10])
    tarih = np.array(["2020-01-0%d" % i for i in range(1, 8)])
    karisik = np.array([6, 0, 3, 1, 5, 2, 4])
    assert komsu_etiket(izlenme[karisik], tarih[karisik], 3).tolist() == komsu_etiket(izlenme, tarih, 3)[karisik].tolist()


def test_cogunluk():
    assert cogunluk(np.array([1, 1, 0]), np.array([1, 0, 1, 1])) == 0.75
