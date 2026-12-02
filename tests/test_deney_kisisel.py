import numpy as np

from deney_kisisel import (cv_tekrari, cv_yeterli, dengele, esli, grup_cogunlugu, karisik_konumu, karistir,
                           ozetle, zaman_bolmesi)


def test_dengele_siniflari_esitler_ve_egitim_disina_cikmaz():
    y = np.array([0] * 7 + [1] * 3 + [1] * 5)
    egitim = np.arange(10)
    sira = dengele(egitim, y, np.random.default_rng(0))
    assert np.bincount(y[sira]).tolist() == [7, 7] and set(sira) == set(egitim)
    assert len(sira) == 14


def test_grup_cogunlugu_gorulmeyen_grup_genel_cogunluk():
    y = np.array([1, 1, 0, 0, 0, 0])
    g = np.array([0, 0, 0, 1, 1, 1])
    assert grup_cogunlugu(y, g, np.array([0, 1, 2])).tolist() == [1, 0, 0]


def test_karistir_kayit_icinde_kalir():
    y = np.array([1, 1, 1, 0, 0, 1, 0, 0, 0, 0])
    kayit = np.array(["a"] * 5 + ["b"] * 5)
    yeni = karistir(y, kayit, np.random.default_rng(3))
    assert yeni[:5].sum() == 3 and yeni[5:].sum() == 1 and y.tolist() == [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]


def test_zaman_bolmesi_ayni_grubu_testten_atar():
    zaman = np.arange(10)
    grup = np.array([0, 1, 2, 3, 4, 5, 6, 7, 7, 9])  # 7 hem eğitimde (indeks 7) hem testte (8)
    egitim, test = zaman_bolmesi(zaman, grup)
    assert egitim.tolist() == list(range(8)) and test.tolist() == [9]


def test_karisik_konumu():
    k = karisik_konumu(0.6, [0.5, 0.55, 0.7, np.nan])
    assert k["p"] == (1 + 1) / (1 + 3) and abs(k["karisik_ort"] - 0.5833) < 1e-3
    assert karisik_konumu(0.6, [])["p"] is None


def test_karisik_konumu_sabit_kolda_p_bir():
    # sabit tahminli kol: gerçek ve karışık aynı değer; kayan nokta farkı p'yi küçültmemeli
    deger = float(np.mean([102 / 173] * 20)) + 1e-15
    assert karisik_konumu(deger, [102 / 173] * 4)["p"] == 1.0


def test_esli_ve_ozet():
    gercek = [{"sinek": {"basari": 0.6, "auc": 0.7, "kat_basari": [0.5, 0.7]},
               "lojistik": {"basari": 0.5, "auc": 0.7, "kat_basari": [0.5, 0.5]}},
              {"sinek": {"basari": 0.4, "auc": 0.6, "kat_basari": [0.4, 0.4]},
               "lojistik": {"basari": 0.5, "auc": 0.5, "kat_basari": [0.5, 0.5]}}]
    e = esli(gercek)
    assert e["basari"]["a_onde"] == 1 and abs(e["basari"]["ort"]) < 1e-12 and e["auc"]["esit"] == 1
    o = ozetle(gercek, [])
    assert abs(o["sinek"]["basari"]["ort"] - 0.5) < 1e-12 and o["sinek"]["basari"]["p"] is None
    assert abs(o["sinek"]["basari"]["kat_std"] - np.std([0.5, 0.7, 0.4, 0.4])) < 1e-12


def test_cv_yeterli():
    assert cv_yeterli(np.array([0] * 5 + [1] * 5)) and not cv_yeterli(np.array([0] * 9 + [1] * 4))


def test_cv_tekrari_ayrilabilir_veride_ogrenir():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 30)
    v = rng.standard_normal((60, 16)) + 2.5 * y[:, None] * (np.arange(16) < 4)
    ek = {"kayit": np.array(["a", "b"] * 30), "reklam": np.zeros(60, dtype=int)}
    sonuc = cv_tekrari(v, y, np.arange(60), ek, tekrar=0)
    assert sonuc["lojistik"]["auc"] > 0.9 and sonuc["sinek (dengeli)"]["auc"] > 0.8
    assert abs(sonuc["çoğunluk"]["basari"] - 0.5) < 0.2 and len(sonuc["sinek"]["kat_basari"]) == 5
