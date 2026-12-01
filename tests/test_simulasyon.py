import numpy as np

from devre import egit, tahmin
from simulasyon import Durum, adim, bitti, izgara, kosu, veri_kur


def _veri():
    rng = np.random.default_rng(0)
    etiketler = np.repeat([0, 1], 50)
    vektorler = rng.standard_normal((2, 64))[etiketler] + 0.8 * rng.standard_normal((100, 64))
    return veri_kur(vektorler, etiketler, [f"x/{i}.jpg" for i in range(100)])


def test_simulasyon_deneyle_ayni_sonucu_verir():
    veri, devre = _veri()
    durum, _ = kosu(veri, Durum(devre), len(veri.sira))
    egitim, test = veri.sira[:veri.n_egitim], veri.sira[veri.n_egitim:]
    beklenen = tahmin(egit(devre, veri.kokular[egitim], veri.etiketler[egitim], 0.2), veri.kokular[test])
    assert bitti(veri, durum)
    assert np.mean(durum.test_dogru) == np.mean(beklenen == veri.etiketler[test])
    assert len(durum.egitim_dogru) == 80 and len(durum.test_dogru) == 20


def test_testte_devre_degismez():
    veri, devre = _veri()
    durum, _ = kosu(veri, Durum(devre), veri.n_egitim)
    sonraki, kayit = adim(veri, durum)
    assert not kayit.egitimde
    assert sonraki.devre is durum.devre


def test_adim_eski_durumu_degistirmez():
    veri, devre = _veri()
    durum = Durum(devre)
    adim(veri, durum)
    assert durum.adim == 0 and (durum.devre.kc_kac == 1).all()


def test_izgara_tum_hucreleri_dizer():
    for n in (500, 2000, 5000):
        r, c = izgara(n)
        assert r * c == n
    assert izgara(2000) == (40, 50)


def test_zor_mod_ve_ayarlar_devreye_gecer():
    rng = np.random.default_rng(0)
    etiketler = np.repeat([0, 1], 50)
    vektorler = rng.standard_normal((100, 64))
    veri, devre = veri_kur(vektorler, etiketler, [f"x/{i}.jpg" for i in range(100)],
                           ogrenme_hizi=0.05, seyreklik=0.02, n_kc=500, atla=1)
    assert veri.kokular.shape[1] == 49 and devre.pn_kc.shape == (500, 49)
    assert devre.aktif_kc == 10 and veri.ogrenme_hizi == 0.05
