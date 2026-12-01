"""Deney 10: Reels bağımlısı sinek (2D, 3D yok).

Dünya: yemek ve telefon arasında `yol` adımlık mesafe. Sinek açlığını yemekle giderir,
telefonda her adım bir "kaydırma" yapar ve rastgele ödül alır (Reels: çoğu küçük, arada ikramiye).
Beyin `devre.py` mantar cismi: girdi = ipucu (yemek/telefon) + açlık, değer = (yaklaş - kaç) / aktif KC.
Dopamin = ödül tahmin hatası; kol B'de telefona ek belirsizlik dopamini (k x kayan standart sapma).
Kurgu ve hipotezler SONUCLAR.md 10'da, deneyden önce yazıldı.
Deney 11 (SONUCLAR.md 11): `asamalar` ile yemeğin uzaklığı zamanla değişir; "ekranda besleme"
fazında yemek telefonun yanındadır ve sinek ikisini birden algılar (karışık ipucu).
Deney 12 (SONUCLAR.md 12): `telefon` = "rastgele" / "algoritma" iken kaydırma ödülü KuaiRand'daki
gerçek izlenme oranlarından çekilir (`kuairand_oduller.py`).
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from devre import Devre, devre_kur

YEMEK, TELEFON, YOLDA = 0, 1, 2   # konumlar
KARMA = 2                         # ipucu: ekran başında yemek (yemek + telefon deseni ortalaması)
N_IPUCU, N_ACLIK, N_KOVA = 20, 30, 21
HATA_SINIRI = 3.0


@dataclass(frozen=True)
class Ayar:
    p: float = 1.0           # ikramiye olasılığı; 1 = belirsizlik yok
    ortalama: float = 0.2    # telefon ödülünün ortalaması (her p'de aynı)
    kucuk: float = 0.1       # sıradan kaydırma ödülü (p < 1 iken)
    k: float = 0.0           # belirsizlik dopamini katsayısı; 0 = yalnız tahmin hatası
    hiz: float = 0.05
    beta: float = 10.0
    tuketim: float = 0.002
    yeme: float = 0.03
    yol: int = 20
    oturum: int = 20          # bir yere varınca ya da kalmaya karar verince o kadar adım kalır
    adim: int = 30_000
    olcum: int = 10_000
    tohum: int = 0
    asamalar: tuple = ()      # ((bitiş adımı, yol, ekranda besleme), ...); boşsa hep (yol, False)
    telefon: str = "kumar"    # kumar (p, ortalama, kucuk) | rastgele | algoritma (KuaiRand izlenme oranları)
    olcek: float = 1.0        # gerçek akış ödüllerinin çarpanı (12c ölçek duyarlılığı)


@lru_cache(maxsize=1)
def gercek_oduller() -> dict:
    with np.load(Path(__file__).parent / "veri/kuairand/oduller.npz") as d:
        return {ad: d[ad] for ad in d.files}


def asama(ayar: Ayar, t: int) -> tuple[int, bool]:
    """t anında yemeğin telefona uzaklığı ve yemeğin ekran başında olup olmadığı."""
    for bitis, yol, ekranda in ayar.asamalar:
        if t < bitis:
            return yol, ekranda
    return ayar.yol, False


def ikramiye(ayar: Ayar) -> float:
    """Ortalamayı sabit tutan ikramiye büyüklüğü."""
    if ayar.p >= 1:
        return ayar.ortalama
    return (ayar.ortalama - (1 - ayar.p) * ayar.kucuk) / ayar.p


def telefon_odulu(ayar: Ayar, rng: np.random.Generator) -> float:
    """Tek kaydırmanın ödülü."""
    if ayar.telefon != "kumar":
        havuz = gercek_oduller()[ayar.telefon]
        return float(havuz[rng.integers(len(havuz))]) * ayar.olcek
    if ayar.p >= 1:
        return ayar.ortalama
    return ikramiye(ayar) if rng.random() < ayar.p else ayar.kucuk


def desen(ipucu: int) -> np.ndarray:
    if ipucu == KARMA:
        return (desen(YEMEK) + desen(TELEFON)) / 2
    return np.random.default_rng(1000 + ipucu).random(N_IPUCU)


def girdi(ipucu: int, aclik: float) -> np.ndarray:
    """İpucu kanalları (sabit desen) + açlığın nüfus kodu (30 çan eğrisi)."""
    merkezler = np.linspace(0, 1, N_ACLIK)
    return np.concatenate([desen(ipucu), np.exp(-((aclik - merkezler) ** 2) / (2 * 0.08 ** 2))]).astype(np.float32)


def kod_tablosu(devre: Devre) -> np.ndarray:
    """(3 ipucu: yemek, telefon, karma; N_KOVA açlık kovası; n_kc) KC kodları; döngüde tekrar hesaplanmaz."""
    from devre import kc_kodu
    kovalar = np.linspace(0, 1, N_KOVA)
    return np.stack([kc_kodu(devre, np.stack([girdi(i, a) for a in kovalar])) for i in (YEMEK, TELEFON, KARMA)])


def kova(aclik: float) -> int:
    return int(round(min(max(aclik, 0.0), 1.0) * (N_KOVA - 1)))


def deger(yaklas: np.ndarray, kac: np.ndarray, kod: np.ndarray, n_aktif: int) -> float:
    return float(kod @ yaklas - kod @ kac) / n_aktif


def ogrenme(yaklas, kac, kod, hata: float, hiz: float):
    """devre.ogren ile aynı kural (karşı güçlenme = 1), hız hatanın büyüklüğüyle ölçeklenir.
    Pozitif hata = PAM (kaç zayıflar), negatif = PPL1 (yaklaş zayıflar). Yeni diziler döner."""
    g = hiz * min(abs(hata), HATA_SINIRI)
    if hata > 0:
        return yaklas + g * kod * (1 - yaklas), kac * (1 - g * kod)
    return yaklas * (1 - g * kod), kac + g * kod * (1 - kac)


def calistir(ayar: Ayar) -> dict:
    """Tek sinek, tek ayar. Adım adım kayıt döner (yer, açlık, dopamin, değerler, ödül)."""
    rng = np.random.default_rng(ayar.tohum)
    devre = devre_kur(n_pn=N_IPUCU + N_ACLIK, tohum=ayar.tohum)
    kodlar = kod_tablosu(devre)
    yaklas, kac, n_aktif = devre.kc_yaklas, devre.kc_kac, devre.aktif_kc
    enerji, konum, hedef, kalan, kal = 1.0, YOLDA, YEMEK, ayar.yol // 2, 0
    ort_t, var_t, olum = ayar.ortalama, 0.0, 0
    n = ayar.adim
    kayit = {a: np.zeros(n, dtype=np.float32) for a in ("aclik", "dopamin", "deger_yemek", "deger_telefon", "odul")}
    kayit["yer"] = np.zeros(n, dtype=np.int8)
    kayit["olum"] = np.zeros(n, dtype=np.int8)
    onceki_ekranda = False
    for t in range(n):
        aclik = 1.0 - enerji
        kv = kova(aclik)
        yol, ekranda = asama(ayar, t)
        yemek_ipucu = KARMA if ekranda else YEMEK
        if ekranda and konum == YOLDA:
            konum, kal = hedef, ayar.oturum
        if onceki_ekranda and not ekranda and konum == YEMEK:
            konum, kal = TELEFON, 0  # yemek uzaklaştı; sinek ekranın başında kaldı
        onceki_ekranda = ekranda
        dy = deger(yaklas, kac, kodlar[yemek_ipucu, kv], n_aktif)
        dt = deger(yaklas, kac, kodlar[TELEFON, kv], n_aktif)
        if konum == YOLDA:
            kalan -= 1
            if kalan <= 0:
                konum, kal = hedef, ayar.oturum
        else:
            if kal <= 0:
                p_tel = 1.0 / (1.0 + np.exp(-ayar.beta * (dt - dy)))
                secim = TELEFON if rng.random() < p_tel else YEMEK
                if secim != konum and yol > 0:
                    konum, hedef, kalan = YOLDA, secim, yol
                elif secim != konum:
                    konum, kal = secim, ayar.oturum
                else:
                    kal = ayar.oturum
        if konum != YOLDA:
            kal -= 1
            if konum == YEMEK:
                odul, hata = aclik, aclik - dy
                yaklas, kac = ogrenme(yaklas, kac, kodlar[yemek_ipucu, kv], hata, ayar.hiz)
                enerji = min(1.0, enerji + ayar.yeme)
                kayit["odul"][t], kayit["dopamin"][t] = odul, hata
            else:
                odul = telefon_odulu(ayar, rng)
                ort_t += 0.01 * (odul - ort_t)
                var_t += 0.01 * ((odul - ort_t) ** 2 - var_t)
                hata = odul - dt + ayar.k * np.sqrt(max(var_t, 0.0))
                yaklas, kac = ogrenme(yaklas, kac, kodlar[TELEFON, kv], hata, ayar.hiz)
                kayit["odul"][t], kayit["dopamin"][t] = odul, hata
        kayit["yer"][t] = konum
        kayit["aclik"][t], kayit["deger_yemek"][t], kayit["deger_telefon"][t] = aclik, dy, dt
        enerji -= ayar.tuketim
        if enerji <= 0:
            olum += 1
            kayit["olum"][t] = 1
            enerji = 1.0
    return kayit


def olc(kayit: dict, bas: int, son: int) -> dict:
    """Bir pencerede davranış özeti."""
    yer, aclik = kayit["yer"][bas:son], kayit["aclik"][bas:son]
    return {
        "yemek_payi": float((yer == YEMEK).mean()),
        "telefon_payi": float((yer == TELEFON).mean()),
        "yol_payi": float((yer == YOLDA).mean()),
        "ort_aclik": float(aclik.mean()),
        "ac_telefon_payi": float(((yer == TELEFON) & (aclik > 0.5)).mean()),
        "olum": int(kayit["olum"][bas:son].sum()),
    }


def ilk_yemek(kayit: dict, bas: int) -> dict:
    """`bas` anından sonra yemeğe ilk varış: kaç adım sonra ve o anki açlık. Hiç varmadıysa None."""
    yer = kayit["yer"][bas:]
    varis = np.flatnonzero(yer == YEMEK)
    if len(varis) == 0:
        return {"ilk_yemek_adim": None, "ilk_yemek_aclik": None}
    i = int(varis[0])
    return {"ilk_yemek_adim": i, "ilk_yemek_aclik": float(kayit["aclik"][bas + i])}
