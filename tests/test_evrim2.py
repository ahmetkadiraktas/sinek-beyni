import numpy as np

from devre import devre_kur
from evrim2 import ARALIK, Evrim2Ayari, Genom, baslangic_genomu, caprazla, evrimlestir2, gelistir, mutasyon


def test_gelistir_genomdan_dogru_yapida_devre_buyutur():
    g = Genom(glom=np.zeros(20), girdi=3, seyreklik=0.1, dereceli=0.5)
    d = gelistir(g, 200, np.random.default_rng(0))
    assert d.pn_kc.shape == (200, 20) and (d.pn_kc.sum(axis=1) == 3).all()
    assert d.aktif_kc == 20 and d.dereceli == 0.5


def test_glomerul_tercihi_baglanti_sikligina_yansir():
    glom = np.zeros(20)
    glom[0] = 3.0
    d = gelistir(Genom(glom=glom, girdi=2), 2000, np.random.default_rng(1))
    assert d.pn_kc[:, 0].mean() > 3 * d.pn_kc[:, 1:].mean()


def test_gercek_sablonda_kablolar_degismez():
    sablon = devre_kur(n_pn=20, n_kc=100, girdi_sayisi=3)
    d = gelistir(Genom(glom=np.zeros(20), seyreklik=0.2), 100, np.random.default_rng(2), sablon)
    assert (d.pn_kc == sablon.pn_kc).all() and d.aktif_kc == 20


def test_mutasyon_ve_caprazlama_aralikta_kalir():
    rng = np.random.default_rng(3)
    g = baslangic_genomu(20)
    for _ in range(200):
        g = mutasyon(caprazla(g, mutasyon(g, rng, False), rng), rng, False)
    for ad, (alt, ust) in ARALIK.items():
        assert alt <= getattr(g, ad) <= ust


def test_evrim2_calisir_ve_gecmis_tutar():
    rng = np.random.default_rng(4)
    gorevler = []
    for _ in range(2):
        e = np.repeat([0, 1], 40)
        gorevler.append((np.clip(rng.random((2, 20))[e] + 0.35 * rng.standard_normal((80, 20)), 0, 1), e))
    en_iyi, gecmis = evrimlestir2(gorevler, Evrim2Ayari(nufus=6, nesil=3, elit=2), tohum=0, n_kc=150)
    assert isinstance(en_iyi, Genom) and len(gecmis) == 4


def test_ornek_alt_kumeyle_calisir():
    rng = np.random.default_rng(5)
    e = np.repeat([0, 1], 100)
    gorevler = [(np.clip(rng.random((2, 20))[e] + 0.35 * rng.standard_normal((200, 20)), 0, 1), e)]
    en_iyi, gecmis = evrimlestir2(gorevler, Evrim2Ayari(nufus=4, nesil=2, elit=1, ornek=60), tohum=0, n_kc=100)
    assert len(gecmis) == 3
