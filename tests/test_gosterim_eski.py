import os

import numpy as np

from gosterim.eski.gorunum_model import (FAZLAR, Iz, atimlar, faz, iz_ilerle, mbon_aktivitesi, oranlar, yerlesim_kur)


def _mb(n_kc=50):
    rng = np.random.default_rng(0)
    return {"kc_mbon": rng.integers(0, 4, (n_kc, 5)).astype(np.float32),
            "mbon_grup": np.array(["yaklas", "kac", "notr", "yaklas", "kac"]),
            "mbon_tip": np.array(["A", "B", "C", "D", "E"]),
            "kc_tip": np.array(["KCg-m"] * 20 + ["KCab"] * 20 + ["KCapbp-m"] * 10)}


def test_fazlar_sirali():
    assert [faz(t) for t in (0.0, 0.3, 0.6, 0.9)] == ["koku", "kc", "mbon", "dopamin"]
    assert [b for b, _ in FAZLAR] == sorted(b for b, _ in FAZLAR)


def test_yerlesim_gercek_ve_bizim():
    mb = _mb()
    gercek = yerlesim_kur(56, mb["kc_tip"], mb)
    assert gercek.kc.shape == (50, 2) and len(gercek.mbon) == 4  # nötr MBON çıkarılır
    assert set(gercek.kc_bolge) == {"γ", "αβ", "α'β'"}
    bizim = yerlesim_kur(56, None, None)
    assert len(bizim.kc) == 2597 and list(bizim.mbon_grup) == ["yaklas", "kac"]


def test_mbon_aktivitesi_havuz_toplami_modelle_ayni():
    mb = _mb()
    yer = yerlesim_kur(56, mb["kc_tip"], mb)
    rng = np.random.default_rng(1)
    kod = (rng.random(50) < 0.2).astype(np.float32)
    w_y, w_k = rng.random(50), rng.random(50)
    akt = mbon_aktivitesi(yer, kod, w_y, w_k)
    assert np.isclose(akt[yer.mbon_grup == "yaklas"].sum(), kod @ w_y)
    assert np.isclose(akt[yer.mbon_grup == "kac"].sum(), kod @ w_k)


def test_atim_orani_istatistigi():
    rng = np.random.default_rng(2)
    toplam = sum(atimlar(rng, np.full(1000, 40.0), 0.01).sum() for _ in range(50))
    assert abs(toplam / (1000 * 50) - 0.4) < 0.02


def test_dopamin_yalniz_egitimde_ve_dogru_grupta():
    koku, kod, akt = np.full(56, 0.5), np.zeros(10), np.ones(3)
    odul = oranlar(0.9, koku, kod, akt, egitimde=True, odul=True)
    ceza = oranlar(0.9, koku, kod, akt, egitimde=True, odul=False)
    test = oranlar(0.9, koku, kod, akt, egitimde=False, odul=True)
    assert odul["pam"] > odul["ppl1"] and ceza["ppl1"] > ceza["pam"] and test["pam"] == test["ppl1"]
    assert all(np.ndim(v) == 1 for k, v in oranlar(0.95, koku, kod, akt, True, True).items() if k in ("pn", "kc", "mbon"))


def test_iz_atimda_zirve_yapip_sifirlanir():
    rng = np.random.default_rng(3)
    iz = iz_ilerle(Iz(), 0.5, True, rng)
    assert iz.noktalar[-2:] == (30.0, -78.0) and iz.v == -78.0


def test_gorunum_ekransiz_bir_kare_cizer():
    import pytest
    pytest.importorskip("pygame", reason="isteğe bağlı paket: pip install -r requirements-clip.txt")
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from gosterim.eski.beyin_gorunumu import Gorunum
    g = Gorunum("bizim", [])
    for _ in range(40):
        g.adim_at(1 / 60)
    g.ciz()
    assert g.durum.adim >= 1
    g.pg.quit()
