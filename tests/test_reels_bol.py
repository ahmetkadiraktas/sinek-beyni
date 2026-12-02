import numpy as np

from reels_bol import (EKRAN_BOYU, ICERIK, hiz2_engeli, iyi_kayma, kaydirma_olaylari, kosu_turu,
                       kayma_dizisi, kayma_olc, kosular)

YUK = 201
GEN = 90


def _doku(tohum: int, yukseklik: int) -> np.ndarray:
    """Yumuşatılmış rastgele doku (gerçek görüntü gibi komşu pikseller benzer)."""
    rng = np.random.default_rng(tohum)
    kaba = rng.integers(0, 255, (yukseklik // 6 + 2, GEN // 6 + 2)).astype(np.float32)
    return np.kron(kaba, np.ones((6, 6)))[:yukseklik, :GEN]


def _ekran(icerik: np.ndarray) -> np.ndarray:
    """İçerik bölgesine verilen parçayı yerleştirir; üst/alt sabit arayüz şeritleri koyu."""
    kare = np.full((YUK, GEN), 15, np.float32)
    kare[ICERIK[0]:ICERIK[1]] = icerik
    return kare.astype(np.uint8)


def _kaydirma_dizisi(kaymalar: list[int]) -> np.ndarray:
    """İki Reels'in üst üste dizildiği uzun şeritte, birikimli kaymalarla kayan pencere kareleri."""
    serit = np.concatenate([_doku(1, EKRAN_BOYU), _doku(2, EKRAN_BOYU)])
    konum = np.cumsum([0] + kaymalar)
    return np.stack([_ekran(serit[k:k + EKRAN_BOYU]) for k in konum])


def test_kayma_olc_dikey_kaymayi_bulur():
    a = _doku(3, 300)
    onceki, simdiki = a[:EKRAN_BOYU], a[30:30 + EKRAN_BOYU]
    s, hata_s, hata_0, _, _ = kayma_olc(onceki, simdiki)
    assert s == 30 and hata_s < 1 and hata_0 > 20


def test_video_ici_kesme_iyi_kayma_sayilmaz():
    olcum = np.stack([np.zeros(5), kayma_olc(_doku(4, EKRAN_BOYU), _doku(5, EKRAN_BOYU))])
    assert not iyi_kayma(olcum).any()


def test_tam_kaydirma_tek_ileri_olay():
    kareler = _kaydirma_dizisi([0, 0, 20, 60, 70, 20, 0, 0])
    olaylar = kaydirma_olaylari(kayma_dizisi(kareler))
    assert len(olaylar) == 1
    assert olaylar[0]["tur"] == "ileri" and olaylar[0]["emin"]
    assert olaylar[0]["net"] == EKRAN_BOYU


def test_sabit_arayuzlu_kesme_olay_uretmez():
    kareler = np.stack([_ekran(_doku(t, EKRAN_BOYU)) for t in (7, 7, 7, 8, 8, 8)])
    assert kaydirma_olaylari(kayma_dizisi(kareler)) == []


def test_kosular_bosluga_gore_gruplar():
    iyi = np.array([0, 1, 1, 0, 1, 0, 0, 0, 0, 1], bool)
    assert kosular(iyi, bosluk=1) == [(1, 4), (9, 9)]
    assert kosular(np.zeros(4, bool)) == []


def test_kosu_turu():
    assert kosu_turu(170, 0) == "ileri"
    assert kosu_turu(0, 170) == "geri"
    assert kosu_turu(60, 0) == "yarim"
    assert kosu_turu(80, 70) == "yarim"      # gidip geri dönen parmak
    assert kosu_turu(5, 0) == ""


def test_hiz2_engeli():
    hiz2 = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
    assert hiz2_engeli(hiz2, 3, 4, emin=True)        # 2x boyunca
    assert hiz2_engeli(hiz2, 7, 8, emin=False)       # bırakma anında belirsiz
    assert not hiz2_engeli(hiz2, 7, 8, emin=True)    # bırakıp hemen kaydırma
    assert not hiz2_engeli(None, 3, 4, emin=False)
