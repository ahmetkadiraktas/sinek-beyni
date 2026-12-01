import numpy as np

from gosterim.dene import guven_metni
from devre import egit
from kollar import KOLLAR, N_KANAL, karar, kokla, kol_kur


def _mb():
    rng = np.random.default_rng(0)
    pn_kc = (rng.random((300, N_KANAL)) < 0.07) * rng.integers(5, 30, (300, N_KANAL))
    return {"pn_kc": pn_kc.astype(np.float32), "kc_mbon": rng.integers(0, 5, (300, 4)).astype(np.float32),
            "mbon_grup": np.array(["kac", "yaklas", "kac", "yaklas"])}


def _veri():
    rng = np.random.default_rng(1)
    etiketler = np.repeat([0, 1], 60)
    return rng.standard_normal((2, 128))[etiketler] + 0.6 * rng.standard_normal((120, 128)), etiketler


def test_iki_kol_kurulur_ve_56_kanal_koklar():
    vektorler, etiketler = _veri()
    for ad in KOLLAR:
        kol = kol_kur(ad, _mb(), vektorler, np.arange(100))
        assert kokla(kol, vektorler[:3]).shape == (3, N_KANAL)


def test_karar_alanlari_ve_egitimden_sonra_dogru():
    vektorler, etiketler = _veri()
    kol = kol_kur("bizim", _mb(), vektorler, np.arange(120))
    devre = egit(kol.devre, kokla(kol, vektorler), etiketler, 0.05)
    sonuclar = [karar(devre, k) for k in kokla(kol, vektorler)]
    assert set(sonuclar[0]) == {"karar", "yaklas", "kac", "guven", "kod"}
    assert np.mean([s["karar"] == e for s, e in zip(sonuclar, etiketler)]) > 0.9
    assert all(-1 <= s["guven"] <= 1 for s in sonuclar)


def test_guven_metni():
    assert guven_metni(0.45) == "%45 emin" and guven_metni(-0.05) == "%5 kararsız"
