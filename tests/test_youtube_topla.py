import pytest

pytest.importorskip("yt_dlp", reason="isteğe bağlı paket: pip install -r requirements-clip.txt")

from youtube_topla import basliklari_degistir, kanal_url, klasor_adi, video_satiri  # noqa: E402


def test_kanal_url_bicimleri():
    beklenen = "https://www.youtube.com/@veritasium/videos"
    assert kanal_url("@veritasium") == beklenen
    assert kanal_url("veritasium") == beklenen
    assert kanal_url("https://www.youtube.com/@veritasium") == beklenen
    assert kanal_url("https://www.youtube.com/@veritasium/shorts/") == beklenen
    assert kanal_url("https://www.youtube.com/channel/UC123/videos") == "https://www.youtube.com/channel/UC123/videos"


def test_klasor_adi_guvenli():
    assert klasor_adi({"uploader_id": "@Barış Özcan"}) == "Barış_Özcan"
    assert klasor_adi({"channel_id": "UC1"}) == "UC1"
    assert klasor_adi({}) == "kanal"


def test_video_satiri_tam_ve_eksik():
    tam = video_satiri(0, {"id": "abc", "title": "T", "view_count": 7300000, "duration": 60, "upload_date": "20261101"})
    assert tam == {"sira": 0, "id": "abc", "baslik": "T", "izlenme": 7300000, "sure_sn": 60,
                   "yukleme_tarihi": "2026-11-01", "thumbnail": "thumbs/abc.jpg"}
    eksik = video_satiri(3, {"id": "x", "view_count": 0})
    assert eksik["izlenme"] == 0 and eksik["yukleme_tarihi"] == "" and eksik["sure_sn"] == ""


def test_basliklari_degistir_sayilara_dokunmaz():
    kayitlar = [{"id": "a", "title": "EN", "view_count": 350000}, {"id": "b", "title": "B", "view_count": 5}]
    turkce = {"entries": [{"id": "a", "title": "TR", "view_count": 350000000000}, None]}
    sonuc = basliklari_degistir(kayitlar, turkce)
    assert sonuc == [{"id": "a", "title": "TR", "view_count": 350000}, {"id": "b", "title": "B", "view_count": 5}]
    assert kayitlar[0]["title"] == "EN"  # girdi değişmedi


def test_eskiye_ulasti_ardisik_eski_ister():
    from youtube_topla import eskiye_ulasti
    b = "20201103"
    assert not eskiye_ulasti(["20261101", "20201001"], b)                 # tek eski: devam
    assert not eskiye_ulasti(["20201001", "20201002", "20211201"], b)     # araya yeni girdi
    assert eskiye_ulasti(["20261101", "20201001", "20200901", "20200801"], b)
    assert not eskiye_ulasti(["20201001", "", "20200801"], b)             # tarihi bilinmeyen sayılmaz
    assert not eskiye_ulasti(["20101001"] * 5, "")                        # başlangıç yoksa hiç durma


def test_engel_mi():
    from youtube_topla import engel_mi
    assert engel_mi("ERROR: Sign in to confirm you're not a bot")
    assert engel_mi("HTTP Error 429: Too Many Requests")
    assert not engel_mi("Video unavailable")
    assert not engel_mi("Sign in to confirm your age. This video may be inappropriate")


def test_onbellek_son_kayit_gecerli(tmp_path):
    from youtube_topla import onbellek_oku
    yol = tmp_path / "a.jsonl"
    yol.write_text('{"id": "a", "hata": "x"}\n{"id": "a", "view_count": 5}\n\n', encoding="utf-8")
    assert onbellek_oku(yol) == {"a": {"id": "a", "view_count": 5}}
    assert onbellek_oku(tmp_path / "yok.jsonl") == {}
