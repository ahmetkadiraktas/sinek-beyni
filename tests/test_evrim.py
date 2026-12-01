import numpy as np

from devre import devre_kur
from evrim import EvrimAyari, caprazla, evrimlestir, mutasyon


def test_mutasyon_girdi_sayisini_ve_agirliklari_korur():
    rng = np.random.default_rng(0)
    m = devre_kur(n_pn=20, n_kc=100, girdi_sayisi=4).pn_kc * rng.random((100, 1)).astype(np.float32)
    yeni = mutasyon(m, rng, 0.1)
    assert ((yeni > 0).sum(axis=1) == 4).all()
    assert np.allclose(np.sort(yeni, axis=1), np.sort(m, axis=1))
    assert (yeni != m).any(axis=1).sum() == 10


def test_caprazla_satirlari_ebeveynlerden_alir():
    a, b = np.zeros((50, 5)), np.ones((50, 5))
    c = caprazla(a, b, np.random.default_rng(1))
    assert all(r.min() == r.max() for r in c) and 0 < c[:, 0].sum() < 50


def test_evrim_dogrulama_puanini_dusurmez():
    rng = np.random.default_rng(2)
    etiketler = np.repeat([0, 1], 60)
    kokular = np.clip(rng.random((2, 20))[etiketler] + 0.35 * rng.standard_normal((120, 20)), 0, 1)
    sablon = devre_kur(n_pn=20, n_kc=200, girdi_sayisi=3, tohum=0)
    _, gecmis = evrimlestir(sablon, kokular, etiketler, EvrimAyari(nufus=8, nesil=5, elit=2), tohum=0)
    enler = [g[0] for g in gecmis]
    assert enler == sorted(enler)  # elitizm: en iyi puan hiç düşmez


def test_cok_gorevli_evrim_tek_gorevle_ayni_arayuz():
    from evrim import evrimlestir_cok
    rng = np.random.default_rng(3)
    gorevler = []
    for _ in range(2):
        e = np.repeat([0, 1], 40)
        gorevler.append((np.clip(rng.random((2, 20))[e] + 0.35 * rng.standard_normal((80, 20)), 0, 1), e))
    sablon = devre_kur(n_pn=20, n_kc=150, girdi_sayisi=3, tohum=0)
    en_iyi, gecmis = evrimlestir_cok(sablon, gorevler, EvrimAyari(nufus=6, nesil=3, elit=2, ic_bolme=1), tohum=0)
    assert en_iyi.shape == sablon.pn_kc.shape and len(gecmis) == 4
