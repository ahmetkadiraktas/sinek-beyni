import numpy as np

from devre import devre_kur
from gosterim.yapi import baglanti_listeleri, havuz_paylari


def test_havuz_paylari_her_havuzda_bire_toplanir():
    kc_mbon = np.array([[2, 2, 4], [0, 0, 3]], dtype=np.float32)
    grup = np.array(["yaklas", "yaklas", "kac"])
    pay = havuz_paylari(kc_mbon, grup)
    assert np.allclose(pay[:, :2].sum(axis=1), 1) and np.allclose(pay[:, 2], 1)
    assert np.allclose(pay[1, :2], 0.5)  # yaklaş havuzuna sinapsı yok: eşit dağıtılır


def test_baglanti_listeleri_devreden_okur():
    devre = devre_kur(n_pn=56, n_kc=10, girdi_sayisi=3)
    grup = np.array(["yaklas", "kac", "kac"])
    pay = havuz_paylari(np.random.default_rng(0).integers(1, 5, (10, 3)).astype(np.float32), grup)
    b = baglanti_listeleri(devre, pay, grup)
    assert all(len(g) == 3 for g in b["kc_girdi"])
    assert all(grup[h[0]] == "yaklas" and grup[h[1]] == "kac" for h in b["kc_hedef"])


def test_bizim_yapisi_duzenli_ve_devreyle_uyumlu():
    from gosterim.yapi import bizim_yapisi
    devre = devre_kur(n_pn=56, n_kc=2597, girdi_sayisi=4)
    y = bizim_yapisi(devre)
    assert len(y["kc"]) == 2597 and len(y["glomerul"]) == 56 and len(y["mbon"]) == 2
    assert len({tuple(k) for k in y["kc"]}) == 2597  # her KC ayrı yerde
    assert y["kc_hedef"][0] == [0, 1] and y["kc_girdi"][5] == np.flatnonzero(devre.pn_kc[5]).tolist()
