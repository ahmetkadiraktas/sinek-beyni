from datetime import datetime

import pytest

from reels_hazirla import (ALANLAR, araliklari_oku, duzeltme_uygula, kare_klasoru, kare_plani, kayit_baslangici,
                           kayitlari_bul)
from reels_kontrol import html_yaz


def test_kayit_baslangici_dosya_adi_bitis_saati():
    assert kayit_baslangici("screen-20250101-120501", 301.0) == datetime(2025, 1, 1, 12, 0, 0)


def test_kayit_baslangici_baska_adda_none():
    assert kayit_baslangici("kayit_1", 10.0) is None


def test_kare_klasoru():
    assert kare_klasoru("screen-20250101-120501") == "20250101"
    assert kare_klasoru("kayit_1") == "kayit_1" and kare_klasoru("screen-x") == "screen-x"


def test_kayitlari_bul_sirali(tmp_path):
    for ad in ("b.mp4", "a.mp4", "not.txt"):
        (tmp_path / ad).write_bytes(b"")
    assert kayitlari_bul(tmp_path) == ("a", "b")


def test_araliklari_oku(tmp_path):
    yol = tmp_path / "sablon_araliklari.csv"
    yol.write_text("tip,kayit,baslangic_sn,bitis_sn\nreels_tekil,k1,0,500\nyorumlar,k2,13.5,19\n", encoding="utf-8")
    assert araliklari_oku(yol) == {"reels_tekil": ("k1", 0.0, 500.0), "yorumlar": ("k2", 13.5, 19.0)}
    with pytest.raises(SystemExit):
        araliklari_oku(tmp_path / "yok.csv")


def test_kare_plani_ilk_sahne_seyrek_ve_son():
    plan = kare_plani({"bas": 0, "oturma": 15, "bitis": 15 + 12 * 15})
    etiketler = [e for e, _ in plan]
    assert etiketler == ["a0.3", "a1", "a2", "s5", "s10", "son"]
    assert dict(plan)["a0.3"] == 15 + 4 and dict(plan)["son"] == 15 + 12 * 15 - 2


def test_kare_plani_cok_kisa_bolum():
    plan = kare_plani({"bas": 10, "oturma": 12, "bitis": 14})
    assert [e for e, _ in plan] == ["a0.3", "son"] and all(10 <= n < 14 for _, n in plan)


def test_duzeltme_sil_ve_ekle():
    sinir = [{"bas": 150, "oturma": 155, "tur": "ileri", "emin": True},
             {"bas": 300, "oturma": 305, "tur": "geri", "emin": False}]
    duz = [{"kayit": "k", "zaman_sn": "20.1", "islem": "sinir_sil", "oturma_kare": ""},
           {"kayit": "k", "zaman_sn": "15", "islem": "sinir_ekle", "oturma_kare": "1"},
           {"kayit": "baska", "zaman_sn": "10", "islem": "sinir_sil", "oturma_kare": ""}]
    sonuc = duzeltme_uygula(sinir, duz, "k")
    assert [(s["bas"], s["tur"]) for s in sonuc] == [(150, "ileri"), (225, "elle")]
    assert len(sinir) == 2  # girdi değişmedi


def test_html_goreli_resim_ve_belirsiz_isareti(tmp_path):
    satir = {a: "" for a in ALANLAR} | {
        "kayit": "screen-x", "sira": 1, "bolum_turu": "reels", "ekran_tipi": "reels_tekil", "saat": "11:00:00",
        "baslangic_sn": 0, "oturma_sn": 0.4, "bitis_sn": 3, "sure_sn": 3, "izleme_sn": 2.6, "sinir_turu": "ileri",
        "sinir_emin": 0, "hiz2_sn": 1.2, "yorum_acik_sn": 0, "begeni": 1, "notlar": "sinir_belirsiz",
        "kareler": "kareler/x/001_a0.3.jpg;kareler/x/001_son.jpg"}
    yol = tmp_path / "k.html"
    html_yaz([satir], yol)
    metin = yol.read_text(encoding="utf-8")
    assert 'src="kareler/x/001_a0.3.jpg"' in metin and 'src="kareler/x/001_son.jpg"' in metin
    assert "kart belirsiz" in metin and "beğenildi" in metin and "2x 1.2 sn" in metin
    assert "http" not in metin
