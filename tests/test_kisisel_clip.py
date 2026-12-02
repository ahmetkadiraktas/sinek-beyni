import numpy as np
import pandas as pd
from PIL import Image

from kisisel_clip import KARE_BOYU, KIRP_KUTU, MASKE_KUTULARI, kare_tablosu, kareye_tamamla, kirp, tam_ekran


def _beyaz_kare():
    return Image.new("RGB", KARE_BOYU, (255, 255, 255))


def test_kareye_tamamla_kare_ve_ortali():
    sonuc = np.asarray(kareye_tamamla(Image.new("RGB", (4, 10), (255, 0, 0))))
    assert sonuc.shape == (10, 10, 3)
    assert (sonuc[:, 3:7, 0] == 255).all() and (sonuc[:, :3] == 0).all() and (sonuc[:, 7:] == 0).all()


def test_kirp_boyut_ve_maske():
    sol, ust, sag, alt = KIRP_KUTU
    kenar = max(sag - sol, alt - ust)
    sonuc = np.asarray(kirp(_beyaz_kare()))
    assert sonuc.shape == (kenar, kenar, 3)
    pay = (kenar - (sag - sol)) // 2
    for m_sol, m_ust, m_sag, m_alt in MASKE_KUTULARI:  # maskeler siyah
        assert (sonuc[m_ust - ust:m_alt - ust, pay + m_sol - sol:pay + m_sag - sol] == 0).all()
    assert (sonuc[alt - ust - 1, pay + sag - sol - 1] == 255).all()  # kutunun geri kalanı korunur


def test_kirp_arayuz_bolgelerini_disarida_birakir():
    resim = _beyaz_kare()
    resim.paste((255, 0, 0), (460, 0, 540, 1206))   # sağ ikon sütunu
    resim.paste((255, 0, 0), (0, 820, 540, 1206))   # hesap adı, açıklama, 2x yazısı, alt çubuklar
    resim.paste((255, 0, 0), (0, 0, 540, 40))       # durum çubuğu
    sonuc = np.asarray(kirp(resim)).astype(int)
    assert not ((sonuc[..., 0] == 255) & (sonuc[..., 1] == 0)).any()


def test_kirp_girdiyi_degistirmez():
    resim = _beyaz_kare()
    kirp(resim)
    assert np.asarray(resim).min() == 255


def test_tam_ekran_hepsini_tutar():
    sonuc = np.asarray(tam_ekran(_beyaz_kare()))
    assert sonuc.shape == (1206, 1206, 3) and (sonuc == 255).sum() == 540 * 1206 * 3


def test_kare_tablosu():
    reels = pd.DataFrame({"kayit": ["k1", "k2"], "sira": [7, 1],
                          "kareler": ["kareler/g/007_a0.3.jpg;kareler/g/007_a1.jpg;kareler/g/007_son.jpg",
                                      "kareler/h/001_a0.3.jpg;kareler/h/001_son.jpg"]})
    t = kare_tablosu(reels)
    assert t["kare_etiketi"].tolist() == ["a0.3", "a1", "son", "a0.3", "son"]
    assert t["sira"].tolist() == [7, 7, 7, 1, 1] and t["kayit"].tolist() == ["k1"] * 3 + ["k2"] * 2
