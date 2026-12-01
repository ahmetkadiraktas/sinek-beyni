import numpy as np

from deney_irk import KOSULLAR, cift_verisi, tek_tur


def _mb():
    rng = np.random.default_rng(0)
    pn_kc = (rng.random((300, 56)) < 0.07) * rng.integers(5, 30, (300, 56))
    return {"pn_kc": pn_kc.astype(np.float32), "kc_mbon": rng.integers(0, 5, (300, 4)).astype(np.float32),
            "mbon_grup": np.array(["kac", "yaklas", "kac", "yaklas"])}


def test_cift_verisi_yalniz_iki_irki_alir_ve_etiketler():
    veri = {"irk_adlari": np.array(["A", "B", "C"]), "irklar": np.array([0, 1, 2, 1, 0]),
            "vektorler": np.arange(10).reshape(5, 2)}
    v, e = cift_verisi(veri, ("A", "B"))
    assert len(v) == 4 and e.tolist() == [0, 1, 1, 0]


def test_tek_tur_tum_kosullari_dondurur():
    rng = np.random.default_rng(1)
    etiketler = np.repeat([0, 1], 60)
    vektorler = rng.standard_normal((2, 128))[etiketler] + 0.8 * rng.standard_normal((120, 128))
    sonuc = tek_tur(_mb(), vektorler, etiketler, tohum=0)
    assert set(sonuc) == set(KOSULLAR) and all(0 <= v <= 1 for v in sonuc.values())
    assert sonuc["bizim devre"] > 0.8
