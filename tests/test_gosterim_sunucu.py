"""Gösterim sunucusu: kararları deneyle birebir aynı mı, güvenlik sınırları çalışıyor mu."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from devre import tahmin
from gercek_devre import mb_yukle
from gosterim.dene import egitilmis_kollar
from gosterim.sahne import akis_kur, dene_test_fotografi, galeri, ozet
from gosterim.sunucu import Sahne, guvenli_foto_yolu, isleyici_kur


@pytest.fixture(scope="module")
def akislar():
    mb = mb_yukle()
    return {ad: akis_kur(ad, mb) for ad in ("bizim", "gercek")}


def test_test_basarisi_deneyle_ayni(akislar):
    v = np.load("veri/clip.npz")
    deney = egitilmis_kollar(v["vektorler"], v["etiketler"])
    for ad, akis in akislar.items():
        assert ozet(akis)["test_basari"] == deney[ad][2]
        assert np.array_equal(akis.son.kc_kac, deney[ad][1].kc_kac)


def test_galeri_karar_akisla_ayni_ve_yalniz_test(akislar):
    akis = akislar["gercek"]
    test_adimlari = {a["indeks"]: a for a in akis.adimlar if not a["egitimde"]}
    g = galeri(akis)
    assert len(g) == 200 and {f["indeks"] for f in g} == set(test_adimlari)
    for f in g[:20]:
        assert dene_test_fotografi(akis, f["indeks"])["karar"] == test_adimlari[f["indeks"]]["karar"]
    egitim_foto = next(a["indeks"] for a in akis.adimlar if a["egitimde"])
    with pytest.raises(ValueError):
        dene_test_fotografi(akis, egitim_foto)


def test_degisen_baglar_yalniz_egitimde_ve_aktif_kclerde(akislar):
    for a in akislar["bizim"].adimlar:
        if a["egitimde"]:
            assert set(a["degisen"]) == set(a["aktif"])
        else:
            assert a["degisen"] == []


def test_agirlik_kayitlari_son_devreyle_ayni(akislar):
    akis = akislar["bizim"]
    assert np.allclose(akis.agirlik_kac[-1], akis.son.kc_kac, atol=1e-3)


def test_foto_yolu_kacisi_engellenir():
    assert guvenli_foto_yolu("/foto/veri/kedi/0000.jpg") is not None
    assert guvenli_foto_yolu("/foto/veri/kedi/../../devre.py") is None
    assert guvenli_foto_yolu("/foto/veri/clip.npz") is None


def test_sunucu_uclari(akislar):
    sahne = Sahne(mb_yukle(), {("kedi-kopek", ad): a for ad, a in akislar.items()})
    sunucu = ThreadingHTTPServer(("127.0.0.1", 0), isleyici_kur(sahne))
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    taban = f"http://127.0.0.1:{sunucu.server_address[1]}"
    al = lambda yol: json.loads(urllib.request.urlopen(taban + yol).read())
    try:
        assert set(al("/api/ozet")) == {"bizim", "gercek", "bizim-evrim", "gercek-evrim"}
        assert len(al("/api/gorevler")) == 7
        assert len(al("/api/akis?kol=bizim&bas=0&adet=5")) == 5
        indeks = al("/api/galeri?kol=gercek")[0]["indeks"]
        assert set(al(f"/api/dene?indeks={indeks}")) == {"bizim", "gercek", "bizim-evrim", "gercek-evrim"}
        assert len(al("/api/agirlik?kol=gercek&adim=10")["kac"]) == 2597
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(taban + "/foto/devre.py")
    finally:
        sunucu.shutdown()


def test_zor_mod_deneyle_ayni_sonucu_verir():
    """Zor mod: gösterimdeki akışın test başarısı deney scriptiyle birebir (tohum 0)."""
    from gosterim.gorevler import gorev_yukle
    from tests.test_deney_bekcisi import IKI_KOL_ZOR
    mb = mb_yukle()
    zor = gorev_yukle("kedi-kopek-zor")
    assert ozet(akis_kur("bizim", mb, zor))["test_basari"] == IKI_KOL_ZOR[0]["1. bizim devre (rastgele)"]
    assert ozet(akis_kur("gercek", mb, zor))["test_basari"] == IKI_KOL_ZOR[0]["3. gerçek, sıralı eşleme"]


def test_irk_cifti_deneyle_ayni_sonucu_verir():
    """Irk çifti (indirmesiz çalışır): gösterimdeki akışın test başarısı deney_irk ile birebir (tohum 0)."""
    import os

    import deney_irk
    from gosterim.gorevler import PETS_PARQUET, gorev_yukle
    mb = mb_yukle()
    irk = gorev_yukle("birman-ragdoll")
    deney = deney_irk.tek_tur(mb, irk.vektorler, irk.etiketler, 0)
    assert ozet(akis_kur("bizim", mb, irk))["test_basari"] == deney["bizim devre"]
    assert ozet(akis_kur("gercek", mb, irk))["test_basari"] == deney["gerçek devre (sıralı)"]
    if any(PETS_PARQUET.glob("*.parquet")):  # fotoğraflar yalnız parquet indirildiyse çıkarılır
        assert all(os.path.exists(y) for y in irk.yollar[:5])
