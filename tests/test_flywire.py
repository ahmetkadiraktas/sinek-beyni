import numpy as np
import pandas as pd

from flywire import glomerule_topla, mb_cikar, mbon_gruplari, sinaps_matrisi
from gercek_devre import esdeger_rastgele, gercek_devre, karisik_devre


def _tablolar():
    siniflar = pd.DataFrame({
        "root_id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "class": ["Kenyon_Cell", "Kenyon_Cell", "ALPN", "ALPN", "MBON", "MBON", "DAN", "DAN", "Kenyon_Cell"],
        "sub_class": ["", "", "uniglomerular", "uniglomerular", "", "", "", "", ""],
        "side": ["right"] * 8 + ["left"],
    })
    tipler = pd.DataFrame({"root_id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
                           "primary_type": ["KCg-m", "KCab", "DA1_lPN", "VA1d_adPN", "MBON01", "MBON11",
                                            "PAM01", "PPL101", "KCg-m"]})
    baglar = pd.DataFrame({
        "pre_root_id":  [3, 3, 4, 1, 2, 2, 7, 8, 3],
        "post_root_id": [1, 2, 2, 5, 5, 6, 5, 6, 9],
        "syn_count":    [10, 5, 7, 20, 3, 8, 30, 40, 99],
    })
    return siniflar, tipler, baglar


def test_sinaps_matrisi_yon_ve_toplam():
    _, _, baglar = _tablolar()
    m = sinaps_matrisi(baglar, pd.Series([3, 4]), pd.Series([1, 2]))
    assert m.tolist() == [[10, 0], [5, 7]]


def test_glomerule_topla():
    m = np.array([[1, 2, 3]], dtype=np.float32)
    toplam, adlar = glomerule_topla(m, pd.Series(["B", "A", "B"]))
    assert adlar == ["A", "B"] and toplam.tolist() == [[2, 4]]


def test_mbon_gruplari_baskin_dopamine_gore():
    gruplar = mbon_gruplari(np.array([[5], [0], [0]]), np.array([[1], [9], [0]]))
    assert gruplar.tolist() == ["kac", "yaklas", "notr"]


def test_mb_cikar_sag_tarafi_alir_ve_gruplari_bulur():
    mb = mb_cikar(*_tablolar())
    assert mb["pn_kc"].shape == (2, 2)            # sol KC (9) dışarıda
    assert mb["glomeruller"].tolist() == ["DA1", "VA1d"]
    assert mb["mbon_grup"].tolist() == ["kac", "yaklas"]   # MBON01 PAM'dan, MBON11 PPL1'den
    assert mb["kc_mbon"].tolist() == [[20, 0], [3, 8]]


def _mb():
    rng = np.random.default_rng(0)
    pn_kc = (rng.random((200, 56)) < 0.07) * rng.integers(5, 30, (200, 56))
    return {"pn_kc": pn_kc.astype(np.float32), "kc_mbon": rng.integers(0, 5, (200, 6)).astype(np.float32),
            "mbon_grup": np.array(["kac", "kac", "yaklas", "yaklas", "notr", "yaklas"])}


def test_gercek_devre_normalize_ve_havuzlar():
    devre = gercek_devre(_mb(), gercek_mbon=True)
    toplam = devre.pn_kc.sum(axis=1)
    assert np.allclose(toplam[toplam > 0], 1)
    assert np.isclose(devre.kc_kac.mean(), 1) and np.isclose(devre.kc_yaklas.mean(), 1)
    assert devre.aktif_kc == 10


def test_karisik_devre_her_kc_agirliklarini_korur():
    mb = _mb()
    gercek, karisik = gercek_devre(mb), karisik_devre(mb, tohum=0)
    assert np.allclose(np.sort(gercek.pn_kc, axis=1), np.sort(karisik.pn_kc, axis=1))
    assert not np.allclose(gercek.pn_kc, karisik.pn_kc)


def test_esdeger_rastgele_boyutlari_tutar():
    devre = esdeger_rastgele(_mb(), tohum=0)
    assert devre.pn_kc.shape == (200, 56)


def test_sirali_esleme_ilk_kanali_en_cok_temsil_edilene_verir():
    from gercek_devre import eslestir, sirali_esleme
    devre = gercek_devre(_mb())
    esleme = sirali_esleme(devre)
    assert esleme[0] == devre.pn_kc.sum(axis=0).argmax()
    kokular = np.arange(56, dtype=float)[None, :]      # PCA kanalı i'nin değeri i
    assert eslestir(kokular, esleme)[0, esleme[0]] == 0  # PCA 1 doğru glomerülde
    assert sorted(eslestir(kokular, esleme)[0]) == list(range(56))
