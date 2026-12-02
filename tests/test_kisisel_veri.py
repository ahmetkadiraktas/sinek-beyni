import numpy as np
import pandas as pd
import pytest

from kisisel_veri import (dislananlari_oku, etiketle, gruplar, icerik_suresi, ilk_kare_satirlari, reklam_isareti,
                          secim_maskesi)


def test_icerik_suresi_2x_iki_kat():
    assert icerik_suresi(np.array([2.0, 5.0, 1.0]), np.array([0.0, 2.0, np.nan])).tolist() == [2.0, 7.0, 1.0]


def test_etiket_esik_dahil():
    assert etiketle(np.array([2.99, 3.0, 10.0, 0.1]), 3).tolist() == [0, 1, 1, 0]


def test_gruplar_donusleri_birlestirir():
    kayit = np.array(["a"] * 6 + ["b"])
    sira = np.array([1, 2, 3, 4, 5, 6, 1])
    onceki = np.array([np.nan, np.nan, 1, 2, 3, np.nan, 1])  # 3->1, 5->3 zinciri; 4->2; b/1 başka kayıt
    g = gruplar(kayit, sira, onceki)
    assert g[0] == g[2] == g[4] and g[1] == g[3]
    assert len({g[0], g[1], g[5], g[6]}) == 4


def test_secim_maskesi():
    t = pd.DataFrame({"kayit": ["a"] * 5, "sira": [1, 2, 3, 4, 5],
                      "bolum_turu": ["reels", "reels", "kesfet_izgara", "reels", "reels"],
                      "kesik": ["kayit_basi", np.nan, np.nan, np.nan, np.nan]})
    assert secim_maskesi(t, reels_degil={("a", 4)}).tolist() == [False, True, False, False, True]


def test_ilk_kare_satirlari():
    ck = np.array(["a", "a", "a", "b", "b"])
    cs = np.array([1, 1, 2, 1, 1])
    ce = np.array(["a0.3", "son", "a0.3", "son", "a0.3"])
    assert ilk_kare_satirlari(ck, cs, ce, np.array(["b", "a", "a"]), np.array([1, 2, 1])).tolist() == [4, 2, 0]
    with pytest.raises(ValueError):
        ilk_kare_satirlari(ck, cs, ce, np.array(["c"]), np.array([1]))


def test_reklam_isareti_iki_kareden_buyugu():
    isaret = pd.DataFrame({"kayit": ["a", "a", "a"], "sira": [1, 2, 3], "sponsor_ilk": [0.4, 0.9, 0.3],
                           "sponsor_son": [0.75, 0.2, 0.69]})
    assert reklam_isareti(isaret, np.array(["a", "a", "a"]), np.array([3, 1, 2]), esik=0.7).tolist() == \
        [False, True, True]


def test_dislananlari_oku(tmp_path):
    yol = tmp_path / "dislananlar.csv"
    yol.write_text("kayit,sira,neden\nkayit_2,47,kart\n", encoding="utf-8")
    assert dislananlari_oku(yol) == {("kayit_2", 47)}
    assert dislananlari_oku(tmp_path / "yok.csv") == set()
