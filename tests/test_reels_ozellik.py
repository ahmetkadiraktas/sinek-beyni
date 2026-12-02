import numpy as np
from PIL import Image, ImageDraw

from reels_ozellik import (GENISLIK, YUKSEKLIK, ipucu_skoru, kalp_bul, kare_ozellikleri, kirmizi_say,
                           kucult, yazi_maskesi)


def _kalp_sablonu() -> np.ndarray:
    im = Image.new("L", (38, 32), 0)
    ciz = ImageDraw.Draw(im)
    ciz.ellipse((0, 0, 20, 18), fill=255)
    ciz.ellipse((18, 0, 37, 18), fill=255)
    ciz.polygon([(1, 11), (36, 11), (19, 31)], fill=255)
    return np.asarray(im) > 127


def _sutun_ile(sablon: np.ndarray, renk=(250, 28, 55), y0: int = 200) -> np.ndarray:
    sutun = np.full((700, 70, 3), 30, np.uint8)
    sutun[y0:y0 + sablon.shape[0], 16:16 + sablon.shape[1]][sablon] = renk
    return sutun


def test_kucult_blok_ortalamasi():
    g = np.arange(36, dtype=np.uint8).reshape(6, 6)
    assert kucult(g, 3).tolist() == [[7, 10], [25, 28]]


def test_kirmizi_say():
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[0, 0] = (255, 48, 64)
    rgb[1, 1] = (200, 200, 200)
    assert kirmizi_say(rgb) == 1


def test_kalp_bul_dolu_kalbi_bulur_kirmizi_alani_reddeder():
    sablon = _kalp_sablonu()
    alan, merkez = kalp_bul(_sutun_ile(sablon), sablon)
    assert alan > 500 and merkez == 216
    kirmizi_zemin = np.full((700, 70, 3), (250, 28, 55), np.uint8)  # kırmızı kazak gibi büyük alan
    assert kalp_bul(kirmizi_zemin, sablon) == (0, 0)
    assert kalp_bul(_sutun_ile(sablon, renk=(255, 255, 255)), sablon) == (0, 0)  # beyaz (beğenilmemiş)


def test_ipucu_skoru_yazi_var_yok():
    maske = np.zeros((10, 40), bool)
    maske[3:6, 5:35] = True
    gri = np.zeros((100, 200), np.uint8)
    gri[50:60, 80:120][maske] = 255
    assert ipucu_skoru(gri, maske, 50, 80) > 0.9
    assert ipucu_skoru(np.full((100, 200), 255, np.uint8), maske, 50, 80) == 0.0


def test_kare_ozellikleri_boyutlari():
    rgb = np.zeros((YUKSEKLIK, GENISLIK, 3), np.uint8)
    maske = np.zeros((24, 384), bool)
    maske[8:16, 10:300] = True
    oz = kare_ozellikleri(rgb, {"ipucu": maske, "kalp": _kalp_sablonu()})
    assert oz["kucuk"].shape == (201, 90) and oz["cubuk"].shape == (3, 270)
    assert oz["ipucu"].shape == (2,) and oz["kalp"].tolist() == [0, 0]
    assert oz["yazi"].dtype == np.uint8 and len(oz["yazi"]) == len(yazi_maskesi(rgb[..., 0]))
