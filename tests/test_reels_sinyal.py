import numpy as np

from reels_bol import ALT_BANT
from reels_sinyal import (begeni_bul, bolum_sinyalleri, cubuk_orani, dongu_sayisi, ekran_tipleri,
                          etkin_zaman, video_suresi)


def _cubuk(dolu: int, uzunluk: int = 270) -> np.ndarray:
    return np.r_[np.full(dolu, 168), np.full(uzunluk - dolu, 52)].astype(np.uint8)


def test_cubuk_orani_dolu_kismi_okur():
    assert cubuk_orani(_cubuk(100)) == 100 / 270
    assert cubuk_orani(_cubuk(0)) == 0.0


def test_cubuk_orani_cubuk_olmayan_satiri_reddeder():
    rng = np.random.default_rng(0)
    assert np.isnan(cubuk_orani(rng.integers(0, 255, 270).astype(np.uint8)))   # video içeriği
    assert np.isnan(cubuk_orani(np.full(270, 168, np.uint8)))                   # tekdüze açık gri
    assert np.isnan(cubuk_orani(np.full(270, 250, np.uint8)))                   # beyaz


def test_video_suresi_egimden():
    t = np.arange(0, 6, 1 / 15)
    oran = t / 30                       # 30 sn'lik video
    assert abs(video_suresi(oran, t) - 30) < 0.01
    assert np.isnan(video_suresi(np.full(10, np.nan), t[:10]))


def test_video_suresi_2x_etkin_zamanla():
    hiz2 = np.r_[np.zeros(60, bool), np.ones(60, bool)]
    zaman = etkin_zaman(hiz2)
    oran = zaman / 40                   # içerik zamanına göre doğrusal
    assert abs(video_suresi(oran, zaman) - 40) < 0.01
    assert zaman[-1] == 60 / 15 + 2 * 60 / 15


def test_dongu_sayisi():
    oran = np.r_[np.linspace(0.5, 0.99, 10), np.linspace(0.0, 0.4, 10), np.nan]
    assert dongu_sayisi(oran) == 1
    assert dongu_sayisi(np.linspace(0, 1, 20)) == 0


def test_begeni_sabit_kalp_ister():
    sabit = np.array([[0, 0]] * 3 + [[800, 504]] * 5)
    hareketli = np.array([[800, 300 + 3 * i] for i in range(8)])
    assert begeni_bul(sabit) == 3
    assert begeni_bul(hareketli) == -1
    assert begeni_bul(np.array([[800, 504]] * 3 + [[0, 0]] + [[800, 504]] * 3)) == -1


def test_ekran_tipleri_en_yakin_sablon_ya_da_diger():
    sablon = {"a": np.zeros((ALT_BANT[1] - ALT_BANT[0], 90)), "b": np.full((ALT_BANT[1] - ALT_BANT[0], 90), 100.0)}
    kucuk = np.zeros((3, 201, 90), np.uint8)
    kucuk[1, ALT_BANT[0]:] = 98
    kucuk[2, ALT_BANT[0]:] = 50
    assert ekran_tipleri(kucuk, sablon).tolist() == ["a", "b", "diger"]


def test_bolum_sinyalleri_izleme_ve_2x():
    n = 60
    bolum = {"bas": 0, "oturma": 10, "bitis": 55}
    tipler = np.array(["reels_tekil"] * n, dtype=object)
    tipler[20:35] = "yorumlar"
    hiz2 = np.zeros(n, bool)
    hiz2[40:55] = True
    oran = np.full(n, np.nan)
    kalp = np.zeros((n, 2), int)
    s = bolum_sinyalleri(bolum, tipler, oran, hiz2, kalp)
    assert s["izleme_sn"] == 3.0 and s["hiz2_sn"] == 1.0 and s["yorum_acik_sn"] == 1.0
    assert s["begeni"] == 0 and s["video_suresi_sn"] == ""


def test_sablon_kur_araliktan_ortanca_ve_eksik_kayit_atlanir():
    from reels_sinyal import sablon_kur
    kucuk = np.zeros((10, ALT_BANT[1], 90), np.uint8)
    kucuk[4:6] = 50
    kucuk[6:] = 200
    sablon = sablon_kur({"k": kucuk}, {"a": ("k", 0.4, 0.7), "b": ("yok", 0, 1)}, fps=10)
    assert set(sablon) == {"a"} and np.all(sablon["a"] == 50)
