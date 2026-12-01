import numpy as np

from devre import devre_kur, egit, kc_kodu, mbon, ogren, tahmin
from sahte_veri import bol, iki_sinif


def test_her_kc_tam_girdi_sayisi_kadar_pn_dinler():
    devre = devre_kur(girdi_sayisi=7)
    assert (devre.pn_kc.sum(axis=1) == 7).all()


def test_kc_kodu_tam_yuzde_bes_seyrek():
    devre = devre_kur(n_kc=2000, seyreklik=0.05)
    kokular = np.random.default_rng(1).random((10, 50))
    assert (kc_kodu(devre, kokular).sum(axis=1) == 100).all()


def test_benzer_kokular_benzer_kod_alir():
    devre = devre_kur()
    rng = np.random.default_rng(2)
    a = rng.random(50)
    benzer = np.clip(a + 0.05 * rng.standard_normal(50), 0, 1)
    farkli = rng.random(50)
    ortak = lambda x, y: (kc_kodu(devre, x) * kc_kodu(devre, y)).sum()
    assert ortak(a, benzer) > 2 * ortak(a, farkli)


def test_odul_yalniz_aktif_kc_kac_baglantisini_zayiflatir():
    devre = devre_kur()
    koku = np.random.default_rng(3).random(50)
    yeni = ogren(devre, koku, odul=True)
    aktif = kc_kodu(devre, koku).astype(bool)
    assert (yeni.kc_kac[aktif] < 1).all()
    assert (yeni.kc_kac[~aktif] == 1).all()
    assert (yeni.kc_yaklas == 1).all()


def test_ogren_eski_devreyi_degistirmez():
    devre = devre_kur()
    ogren(devre, np.random.default_rng(4).random(50), odul=False)
    assert (devre.kc_yaklas == 1).all() and (devre.kc_kac == 1).all()


def test_odulden_sonra_ayni_koku_yaklas_tepkisi_verir():
    devre = devre_kur()
    koku = np.random.default_rng(5).random(50)
    yaklas, kac = mbon(ogren(devre, koku, odul=True), kc_kodu(devre, koku))
    assert yaklas > kac


def test_kolay_veride_ogrenir():
    kokular, etiketler = iki_sinif(gurultu=0.3)
    x_eg, y_eg, x_te, y_te = bol(kokular, etiketler)
    assert (tahmin(egit(devre_kur(), x_eg, y_eg), x_te) == y_te).mean() > 0.9


def test_karisik_etikette_ortalama_sans_duzeyinde():
    def karisik_basari(tohum):
        kokular, etiketler = iki_sinif(gurultu=0.3, tohum=tohum)
        x_eg, y_eg, x_te, y_te = bol(kokular, etiketler)
        karisik = np.random.default_rng(tohum + 1).permutation(y_eg)
        return (tahmin(egit(devre_kur(tohum=tohum), x_eg, karisik), x_te) == y_te).mean()

    assert 0.3 < np.mean([karisik_basari(t) for t in range(10)]) < 0.7


def test_mekanizmalar_kapaliyken_eski_kuralla_ayni():
    devre = devre_kur()
    koku = np.random.default_rng(7).random(50)
    yeni = ogren(devre, koku, odul=True, hiz=0.2, guclendirme=0.0, geri=0.0)
    aktif = kc_kodu(devre, koku).astype(bool)
    assert np.allclose(yeni.kc_kac[aktif], 0.8) and (yeni.kc_yaklas == 1).all()


def test_karsi_guclendirme_zayiflamis_bagi_toparlar():
    devre = devre_kur()
    koku = np.random.default_rng(8).random(50)
    aktif = kc_kodu(devre, koku).astype(bool)
    cezali = ogren(devre, koku, odul=False)              # yaklaş 0,8'e iner
    odullu = ogren(cezali, koku, odul=True, guclendirme=1.0)
    assert np.allclose(odullu.kc_yaklas[aktif], 0.8 + 0.2 * 0.2)
    assert np.allclose(odullu.kc_kac[aktif], 0.8)


def test_geri_donus_tum_baglari_bire_yaklastirir():
    devre = devre_kur()
    koku = np.random.default_rng(9).random(50)
    once = ogren(devre, koku, odul=True)
    sonra = ogren(once, np.random.default_rng(10).random(50), odul=False, hiz=0.0, geri=0.5)
    aktif = kc_kodu(devre, koku).astype(bool)
    assert np.allclose(sonra.kc_kac[aktif], 0.9)


def test_guclendirmeyle_bag_birin_ustune_cikmaz():
    devre = devre_kur()
    koku = np.random.default_rng(11).random(50)
    sonuc = egit(devre, np.tile(koku, (50, 1)), np.tile([0, 1], 25), hiz=0.5, guclendirme=1.0, geri=0.1)
    assert sonuc.kc_yaklas.max() <= 1 and sonuc.kc_kac.max() <= 1


def test_homeostaz_kapaliyken_kod_degismez_acikken_seyreklik_korunur():
    devre = devre_kur()
    kokular = np.random.default_rng(12).random((30, 50))
    from devre import homeostaz
    ayarli = homeostaz(devre, kokular)
    assert devre.kc_ort is None
    assert (kc_kodu(ayarli, kokular).sum(axis=1) == devre.aktif_kc).all()


def test_homeostaz_girdisiz_kc_ateslemez():
    devre = devre_kur(n_kc=200)
    pn_kc = devre.pn_kc.copy()
    pn_kc[0] = 0
    from dataclasses import replace
    from devre import homeostaz
    kokular = np.random.default_rng(13).random((30, 50))
    ayarli = homeostaz(replace(devre, pn_kc=pn_kc), kokular)
    assert kc_kodu(ayarli, kokular)[:, 0].sum() == 0


def test_dereceli_kod_aktif_hucrelerde_0_1_arasi_pasiflerde_sifir():
    from dataclasses import replace
    devre = devre_kur()
    kokular = np.random.default_rng(14).random((5, 50))
    acik = kc_kodu(devre, kokular)
    dereceli = kc_kodu(replace(devre, dereceli=1.0), kokular)
    assert ((dereceli > 0) <= (acik > 0)).all() and dereceli.max() <= 1 and np.isclose(dereceli.max(axis=1), 1).all()
    yarim = kc_kodu(replace(devre, dereceli=0.5), kokular)
    assert np.allclose(yarim[acik > 0].min(), 0.5, atol=0.01)
