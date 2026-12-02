import numpy as np
from PIL import Image

from kisisel_isaret import ncc_haritasi, sablon_yukle, sponsor_puani


def _sablon():
    return np.random.default_rng(0).uniform(0, 255, (6, 15))


def test_ncc_yapistirilan_sablonu_bulur():
    zemin = np.random.default_rng(1).uniform(0, 255, (40, 60))
    zemin[20:26, 30:45] = _sablon() * 0.5 + 40  # parlaklık ve karşıtlık değişse de bulunur
    harita = ncc_haritasi(zemin, _sablon())
    assert np.unravel_index(harita.argmax(), harita.shape) == (20, 30)
    assert harita.max() > 0.999 and harita.shape == (35, 46)


def test_ncc_duz_bolgede_sifir():
    assert np.allclose(ncc_haritasi(np.full((20, 30), 7.0), _sablon()), 0)


def test_sponsor_puani_bolgeye_bakar():
    goruntu = np.random.default_rng(2).uniform(0, 255, (100, 80))
    temiz = sponsor_puani(goruntu, _sablon(), bolge=(40, 50, 80, 100))
    goruntu[70:76, 50:65] = _sablon()
    assert sponsor_puani(goruntu, _sablon(), bolge=(40, 50, 80, 100)) > 0.99 > temiz
    assert sponsor_puani(goruntu, _sablon(), bolge=(0, 0, 40, 50)) < 0.9  # bölge dışındaki yazı sayılmaz


def test_sablon_yukle_kutuyu_keser(tmp_path):
    resim = np.zeros((30, 40, 3), np.uint8)
    resim[10:15, 20:28] = 255
    Image.fromarray(resim).save(tmp_path / "kare.png")
    sablon = sablon_yukle("kare.png", (20, 10, 28, 15), kok=tmp_path)
    assert sablon.shape == (5, 8) and (sablon == 255).all()
