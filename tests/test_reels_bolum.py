import numpy as np

from reels_bolum import (ana_tip_dizisi, benzer_onceki, bolum_turu, bolumleri_kur, olaylari_suz,
                         sinirlar, yarimlari_dogrula)


def test_ana_tip_kisa_kosulari_ve_katmanlari_yutar():
    tipler = np.array(["reels_tekil"] * 10 + ["yorumlar"] * 5 + ["reels_sekmesi"] * 3 + ["reels_tekil"] * 5)
    ana = ana_tip_dizisi(tipler, en_az=8)
    assert set(ana.tolist()) == {"reels_tekil"}


def test_ana_tip_uzun_degisimi_kabul_eder():
    tipler = np.array(["reels_sekmesi"] * 10 + ["kesfet_izgara"] * 12)
    ana = ana_tip_dizisi(tipler, en_az=8)
    assert ana[-1] == "kesfet_izgara" and ana[0] == "reels_sekmesi"


def test_bolumler_kaydi_bosluksuz_orter():
    ana = np.array(["reels_tekil"] * 100, dtype=object)
    olaylar = [{"bas": 19, "son": 23, "tur": "ileri", "emin": True},
               {"bas": 59, "son": 62, "tur": "yarim", "emin": True},
               {"bas": 79, "son": 83, "tur": "ileri", "emin": False}]
    bolumler = bolumleri_kur(sinirlar(olaylari_suz(olaylar, ana), ana), 100)
    assert [(b["bas"], b["oturma"], b["bitis"]) for b in bolumler] == [(0, 0, 19), (19, 24, 79), (79, 84, 100)]
    assert sum(b["bitis"] - b["bas"] for b in bolumler) == 100
    assert [b["sinir_emin"] for b in bolumler] == [True, True, False]


def test_ekran_degisimi_sinir_acar_ve_tur_belirler():
    ana = np.array(["reels_sekmesi"] * 30 + ["kesfet_izgara"] * 20 + ["reels_tekil"] * 30, dtype=object)
    bolumler = bolumleri_kur(sinirlar([], ana), len(ana))
    assert [b["sinir_turu"] for b in bolumler] == ["kayit_basi", "ekran_degisimi", "ekran_degisimi"]
    assert [bolum_turu(ana, b) for b in bolumler] == ["reels_sekmesi", "kesfet_izgara", "reels_tekil"]


def test_kesfet_izgarasindaki_kaydirma_suzulur():
    ana = np.array(["kesfet_izgara"] * 40, dtype=object)
    assert olaylari_suz([{"bas": 10, "son": 14, "tur": "ileri", "emin": True}], ana) == []


def test_yarim_kaydirma_yazi_degisince_tam_olur():
    yazi = np.zeros((10, 4), np.uint8)
    yazi[:5] = 0b11110000
    yazi[5:] = 0b00001111
    olay = {"bas": 3, "son": 5, "tur": "yarim", "emin": True}
    assert yarimlari_dogrula([olay], yazi)[0]["tur"] == "ileri"
    ayni = np.full((10, 4), 0b11110000, np.uint8)
    assert yarimlari_dogrula([olay], ayni)[0]["tur"] == "yarim"
    assert olay["tur"] == "yarim"  # girdi değişmedi


def test_benzer_onceki_geri_donusu_bulur():
    rng = np.random.default_rng(0)
    a, b = (rng.integers(60, 255, (201, 90)).astype(np.uint8) for _ in range(2))
    kucuk = np.stack([a] * 20 + [b] * 20 + [a] * 20)
    bolumler = [{"bas": 0, "oturma": 0, "bitis": 20}, {"bas": 20, "oturma": 20, "bitis": 40},
                {"bas": 40, "oturma": 40, "bitis": 60}]
    assert benzer_onceki(kucuk, bolumler, 2) == 0
    assert benzer_onceki(np.zeros_like(kucuk), bolumler, 2) == -1  # karanlıkta karar yok
