import numpy as np
import pandas as pd

from deney_reels_kapak import etiketle, ham_donusum, zamana_gore_bol
from koku import koklat


def test_etiket_her_ay_icinde_ust_ve_alt_ceyrek():
    gun = 24 * 3600 * 1000
    zaman = np.array([0] * 8 + [40 * gun] * 8, dtype=np.int64)  # iki farklı ay
    izlenme = np.array(list(range(1, 9)) + [x * 100 for x in range(1, 9)])
    secili, etiket = etiketle(izlenme, zaman)
    ay = pd.to_datetime(zaman[secili], unit="ms").month
    assert len(secili) == 8 and etiket.sum() == 4
    for a in set(ay):  # her ayda 2 tutan, 2 tutmayan
        assert etiket[ay == a].sum() == 2 and (ay == a).sum() == 4


def test_ham_donusum_0_1_arasi_ve_boyut_korunur():
    v = np.random.default_rng(0).standard_normal((100, 16))
    k = koklat(ham_donusum(v, np.arange(80)), v)
    assert k.shape == (100, 16) and k.min() >= 0 and k.max() <= 1


def test_zamana_gore_bolme_eskiler_egitimde():
    zaman = np.array([5, 1, 9, 3, 7, 2, 8, 4, 6, 0])
    egitim, test = zamana_gore_bol(zaman, 0.8)
    assert zaman[egitim].max() < zaman[test].min() and len(test) == 2
