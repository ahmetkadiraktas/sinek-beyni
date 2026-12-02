"""Gösterim, paylaşılamayan veri (kedi/köpek, MicroLens, ırk fotoğrafları) ve CLIP olmadan çökmeden açılmalı."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

import gosterim.gorevler as gorevler
import gosterim.sunucu as sunucu
from gercek_devre import mb_yukle
from gosterim.sahne import FOTO_YOK, akis_kur, galeri, resim_adresi


@pytest.fixture
def kedisiz(monkeypatch, tmp_path):
    """Kedi/köpek verisi yokmuş gibi; ırk fotoğrafları (parquet ve önbellek) yokmuş gibi."""
    yok = tmp_path / "yok" / "clip.npz"
    monkeypatch.setitem(gorevler.GEREKEN, "kedi_kopek", ((yok,), "python indir.py kedi-kopek"))
    monkeypatch.setattr(gorevler, "PETS_PARQUET", tmp_path / "parquet_yok")
    monkeypatch.setattr(gorevler, "PETS_FOTO", tmp_path / "foto_yok")
    return yok


def test_resim_adresi():
    assert resim_adresi("veri/kedi/0001.jpg") == "/foto/veri/kedi/0001.jpg" and resim_adresi("") == FOTO_YOK
    assert (Path(sunucu.WEB) / Path(FOTO_YOK).name).is_file()


def test_gorev_listesi_eksik_veriyi_ve_cozumu_soyler(kedisiz):
    liste = {g["ad"]: g for g in gorevler.gorev_listesi()}
    assert not liste["kedi-kopek"]["hazir"] and liste["kedi-kopek"]["cozum"] == "python indir.py kedi-kopek"
    assert liste["birman-ragdoll"]["hazir"] and liste["birman-ragdoll"]["cozum"] is None
    assert gorevler.ilk_hazir_gorev() == "pitbull-staffordshire"


def test_gorev_yukle_veri_yoksa_komutla_hata(kedisiz):
    with pytest.raises(gorevler.VeriYok) as hata:
        gorevler.gorev_yukle("kedi-kopek")
    assert "python indir.py kedi-kopek" in str(hata.value) and hata.value.filename == str(kedisiz)


def test_irk_fotografi_yoksa_yer_tutucu(kedisiz):
    gorev = gorevler.gorev_yukle("birman-ragdoll")
    assert set(gorev.yollar) == {""}
    akis = akis_kur("bizim", mb_yukle(), gorev)
    assert {a["resim"] for a in akis.adimlar} == {FOTO_YOK} and {f["resim"] for f in galeri(akis)} == {FOTO_YOK}


@pytest.fixture
def adres(kedisiz, monkeypatch):
    monkeypatch.setattr(sunucu, "clip_kurulu", lambda: False)
    sahne = sunucu.Sahne(mb_yukle())
    sunucu_ = ThreadingHTTPServer(("127.0.0.1", 0), sunucu.isleyici_kur(sahne))
    threading.Thread(target=sunucu_.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{sunucu_.server_address[1]}"
    sunucu_.shutdown()


def _hata(istek) -> tuple[int, dict]:
    with pytest.raises(urllib.error.HTTPError) as h:
        urllib.request.urlopen(istek)
    return h.value.code, json.loads(h.value.read())


def test_sunucu_verisiz_acilir(adres):
    al = lambda yol: json.loads(urllib.request.urlopen(adres + yol).read())
    assert b"<html" in urllib.request.urlopen(adres + "/").read().lower()
    assert al("/api/durum") == {"clip": False, "clip_kurulum": sunucu.CLIP_KURULUM, "ilk_gorev": "pitbull-staffordshire"}
    assert set(al("/api/ozet")) == {"bizim", "gercek", "bizim-evrim", "gercek-evrim"}  # varsayılan: ilk hazır görev
    assert len(al("/api/yapi?gorev=pitbull-staffordshire&kol=gercek")["kc"]) == 2597
    kod, govde = _hata(adres + "/api/ozet?gorev=kedi-kopek")
    assert kod == 409 and govde["cozum"] == "python indir.py kedi-kopek"
    kod, govde = _hata(adres + "/api/yapi?gorev=reels-kapak&kol=gercek")
    assert kod == 409 and "VERI.md" in govde["cozum"]


def test_yukleme_clip_yoksa_kurulum_mesaji(adres):
    istek = urllib.request.Request(adres + "/api/yukle?gorev=birman-ragdoll", data=b"\xff\xd8sahte",
                                   headers={"Content-Type": "image/jpeg"}, method="POST")
    kod, govde = _hata(istek)
    assert kod == 503 and "open_clip_torch" in govde["hata"]
