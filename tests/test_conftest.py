from tests.conftest import KOK, veri_eksigi


def test_veri_altindaki_eksik_dosya_atlanir():
    hata = FileNotFoundError(2, "yok", str(KOK / "veri" / "clip.npz"))
    assert veri_eksigi(hata) == "veri/clip.npz"


def test_veri_disindaki_eksik_dosya_hata_kalir():
    assert veri_eksigi(FileNotFoundError(2, "yok", str(KOK / "devre_yok.py"))) is None
    assert veri_eksigi(FileNotFoundError(2, "yok", str(KOK / "veri" / ".." / "devre_yok.py"))) is None


def test_baska_hata_turu_atlanmaz():
    assert veri_eksigi(ValueError("veri/clip.npz")) is None
    assert veri_eksigi(FileNotFoundError("dosya adı yok")) is None
