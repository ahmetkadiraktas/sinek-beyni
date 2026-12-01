import numpy as np

from gercek_devre import mb_yukle
from gosterim.evrimli import KOLLAR, tarif
from gosterim.gorevler import gorev_yukle
from gosterim.sahne import akis_kur, ozet


def test_tarif_irk_ciftinde_o_cifti_gormeyen_kosudan():
    genom, aciklama = tarif("birman-ragdoll", "gercek-evrim")
    assert "hiç görmeden" in aciklama and 0 < genom.hiz < 0.5


def test_evrimli_akis_tarifi_uygular_ve_kablolar_sinekte_sabit():
    mb = mb_yukle()
    gorev = gorev_yukle("birman-ragdoll")
    duz, evrimli = akis_kur("gercek", mb, gorev), akis_kur("gercek-evrim", mb, gorev)
    genom, _ = tarif("birman-ragdoll", "gercek-evrim")
    assert (evrimli.kol.devre.pn_kc == duz.kol.devre.pn_kc).all()
    assert evrimli.hiz == genom.hiz and evrimli.son.dereceli == genom.dereceli
    assert ozet(evrimli)["tarif"] and set(KOLLAR) >= {"bizim-evrim", "gercek-evrim"}


def test_reels_gorevi_dengeli_ve_kapaklar_var():
    import os
    g = gorev_yukle("reels-kapak")
    assert len(g.etiketler) == 2500 and g.etiketler.sum() == 1250 and g.siniflar == ("tutmaz", "tutar")
    assert all(os.path.exists(y) for y in g.yollar[:10])


def test_skor_tablosu_dort_kol_ve_lojistik():
    from gosterim.skor import deney_ortalamasi, skor
    mb = mb_yukle()
    gorev = gorev_yukle("birman-ragdoll")
    kollar = {k: akis_kur(k, mb, gorev) for k in KOLLAR}
    t = skor("birman-ragdoll", kollar)
    assert [s["kol"] for s in t["satirlar"]] == ["gercek", "bizim", "gercek-evrim", "bizim-evrim", "lojistik"]
    assert all(0 <= s["ekran"] <= 1 for s in t["satirlar"]) and t["test_sayisi"] == 80
    d = deney_ortalamasi("birman-ragdoll")
    assert set(d) >= {"bizim", "gercek", "lojistik", "bizim-evrim", "gercek-evrim"}
    assert abs(d["bizim"][0] - 0.817) < 0.01  # SONUCLAR.md 5: %81,7
