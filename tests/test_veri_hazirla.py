import io

from PIL import Image

from veri_hazirla import ornek_tablosu, sec


def _jpg(renk) -> bytes:
    tampon = io.BytesIO()
    Image.new("RGB", (10, 10), renk).save(tampon, format="JPEG")
    return tampon.getvalue()


def test_sec_dengeli_ve_bozuk_resmi_atlar():
    tum = [(0, _jpg("red"))] * 5 + [(0, b"bozuk")] * 5 + [(1, _jpg("blue"))] * 5
    secim = sec(tum, sinif_basina=3, tohum=0)
    assert len(secim[0]) == 3 and len(secim[1]) == 3
    assert b"bozuk" not in secim[0]


def test_ornek_tablosu_boyutu():
    secim = {0: [_jpg("red")] * 2, 1: [_jpg("blue")] * 2}
    assert ornek_tablosu(secim, adet=2, kenar=16).size == (32, 32)
