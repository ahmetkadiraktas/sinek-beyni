import numpy as np
import pytest

from bagimlilik import (
    TELEFON, YEMEK, YOLDA, Ayar, calistir, ikramiye, kod_tablosu, kova, ogrenme, olc, telefon_odulu,
)
from devre import devre_kur, ogren


@pytest.mark.parametrize("p", [1.0, 0.5, 0.2, 0.05])
def test_her_belirsizlikte_telefon_ortalamasi_ayni(p):
    ayar = Ayar(p=p)
    rng = np.random.default_rng(0)
    oduller = np.array([telefon_odulu(ayar, rng) for _ in range(200_000)])
    assert oduller.mean() == pytest.approx(0.2, abs=0.01)
    assert p * ikramiye(ayar) + (1 - p) * (ayar.kucuk if p < 1 else 0) == pytest.approx(0.2)


def test_belirsizlik_yoksa_her_kaydirma_ayni():
    rng = np.random.default_rng(0)
    assert {telefon_odulu(Ayar(p=1.0), rng) for _ in range(100)} == {0.2}


@pytest.mark.parametrize("hata", [0.4, -0.4, 5.0])
def test_ogrenme_devre_ogren_ile_ayni_kural(hata):
    devre = devre_kur(n_pn=50, tohum=3)
    koku = np.random.default_rng(4).random(50).astype(np.float32)
    from devre import kc_kodu
    kod = kc_kodu(devre, koku)
    yaklas, kac = ogrenme(devre.kc_yaklas, devre.kc_kac, kod, hata, 0.05)
    beklenen = ogren(devre, koku, hata > 0, hiz=0.05 * min(abs(hata), 3.0), guclendirme=1.0)
    np.testing.assert_allclose(yaklas, beklenen.kc_yaklas, rtol=1e-6)
    np.testing.assert_allclose(kac, beklenen.kc_kac, rtol=1e-6)


def test_ogrenme_girdileri_degistirmez():
    y, k = np.ones(10, dtype=np.float32), np.ones(10, dtype=np.float32)
    ogrenme(y, k, np.ones(10, dtype=np.float32), -0.5, 0.1)
    assert (y == 1).all() and (k == 1).all()


def test_yemek_ve_telefon_kodlari_ayrisiyor():
    devre = devre_kur(n_pn=50, tohum=0)
    kodlar = kod_tablosu(devre)
    for kv in (0, 10, 20):
        ortak = (kodlar[YEMEK, kv] * kodlar[TELEFON, kv]).sum() / devre.aktif_kc
        assert ortak < 0.5


def test_kova_sinirlari():
    assert kova(-0.1) == 0 and kova(0.0) == 0 and kova(1.0) == 20 and kova(1.5) == 20


def test_belirsizliksiz_telefonda_sinek_aclikla_yasar():
    """Akıl sağlığı: telefon ortalaması 0,2 ve belirsizlik yokken sinek ölmeden yemeğe gider."""
    kayit = calistir(Ayar(p=1.0, adim=12_000, tohum=0))
    son = olc(kayit, 6_000, 12_000)
    assert son["olum"] == 0
    assert son["yemek_payi"] > 0.05
    assert set(np.unique(kayit["yer"])) <= {YEMEK, TELEFON, YOLDA}
    assert son["yol_payi"] < 0.5  # her adım karar verilince %88 yolda geçiyordu (oturum düzeltmesi)


def test_ayni_tohum_ayni_sonuc():
    a = calistir(Ayar(p=0.2, adim=3_000, tohum=5))
    b = calistir(Ayar(p=0.2, adim=3_000, tohum=5))
    assert (a["yer"] == b["yer"]).all()


def test_varinca_oturum_boyunca_kalir():
    kayit = calistir(Ayar(adim=3_000, tohum=2))
    yer = kayit["yer"]
    varis = [t for t in range(1, len(yer)) if yer[t - 1] == YOLDA and yer[t] != YOLDA]
    assert varis
    assert all((yer[t:t + 20] == yer[t]).all() for t in varis if t + 20 <= len(yer))


# --- Deney 11: aşamalar ve ekranda besleme ---
import json
from pathlib import Path

from bagimlilik import KARMA, asama, desen, ilk_yemek

BESLEME = ((20_000, 20, False), (30_000, 0, True), (40_000, 40, False))


def test_deney_10_sonuclari_degismedi():
    """Aşama eklemesi deney 10'u bozmamalı: kayıtlı ham sonuçlarla birebir."""
    ham = json.loads(Path("sonuclar/10_bagimlilik.json").read_text())["ham"]
    for p, k, tohum in ((0.05, 1.0, 0), (1.0, 0.0, 3), (0.2, 0.5, 7)):
        kayitli = next(s for s in ham if s["p"] == p and s["k"] == k and s["tohum"] == tohum)
        ayar = Ayar(p=p, k=k, tohum=tohum)
        yeni = olc(calistir(ayar), ayar.adim - ayar.olcum, ayar.adim)
        assert yeni == {a: kayitli[a] for a in yeni}


def test_asama_takvimi():
    ayar = Ayar(asamalar=BESLEME)
    assert asama(ayar, 19_999) == (20, False)
    assert asama(ayar, 20_000) == (0, True)
    assert asama(ayar, 30_000) == (40, False)
    assert asama(Ayar(), 5) == (20, False)


def test_karma_desen_iki_desenin_ortalamasi():
    np.testing.assert_allclose(desen(KARMA), (desen(YEMEK) + desen(TELEFON)) / 2)


def test_ekranda_beslemede_yol_yok_ve_uzaklastirmada_yol_var():
    kayit = calistir(Ayar(p=0.05, k=1.0, adim=40_000, asamalar=BESLEME, tohum=0))
    yer = kayit["yer"]
    assert not (yer[20_000:30_000] == YOLDA).any()
    assert (yer[20_000:30_000] == YEMEK).any()
    assert yer[30_000] != YEMEK  # yemek uzaklaşınca sinek ekranın başında kalır
    yolculuk = [t for t in range(30_001, 40_000) if yer[t] == YOLDA and yer[t - 1] != YOLDA]
    assert yolculuk


def test_ilk_yemek():
    kayit = {"yer": np.array([1, 1, 2, 0, 0], dtype=np.int8), "aclik": np.array([0, 0.1, 0.2, 0.3, 0.2])}
    assert ilk_yemek(kayit, 1) == {"ilk_yemek_adim": 2, "ilk_yemek_aclik": pytest.approx(0.3)}
    assert ilk_yemek({"yer": np.array([1, 1], dtype=np.int8), "aclik": np.zeros(2)}, 0)["ilk_yemek_adim"] is None


# --- Deney 12: gerçek akış ödülleri ---
from bagimlilik import gercek_oduller


@pytest.mark.parametrize("telefon, ortalama", [("rastgele", 0.227), ("algoritma", 0.420)])
def test_gercek_akis_odulleri_veriden(telefon, ortalama):
    rng = np.random.default_rng(0)
    cekilen = np.array([telefon_odulu(Ayar(telefon=telefon), rng) for _ in range(100_000)])
    assert cekilen.mean() == pytest.approx(ortalama, abs=0.01)
    assert cekilen.min() >= 0 and cekilen.max() <= 3.0
    assert np.isin(cekilen[:200], gercek_oduller()[telefon]).all()


def test_kumar_telefonu_varsayilan_ve_degismedi():
    assert Ayar().telefon == "kumar"
    rng = np.random.default_rng(1)
    assert {telefon_odulu(Ayar(p=1.0, ortalama=0.42), rng) for _ in range(50)} == {0.42}
