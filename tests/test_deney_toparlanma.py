import numpy as np

from deney_toparlanma import KURALLAR, basari


def test_her_kural_ayrisabilir_veride_ogrenir():
    rng = np.random.default_rng(0)
    etiketler = np.repeat([0, 1], 50)
    vektorler = rng.standard_normal((2, 64))[etiketler] + 0.5 * rng.standard_normal((100, 64))
    for kural in KURALLAR.values():
        assert basari(vektorler, etiketler, kural, hiz=0.05, tur=1, atla=0, tohum=0) > 0.8
