"""Nöron görünümü için çizimsiz mantık: yerleşim, deneme fazları, atım üretimi, voltaj izi.

Önemli: model atım üretmez; her nöronun bir aktivite değeri var. Atımlar bu değerden Poisson ile üretilir
(aktif nöron sık atar). Öğrenme ve kararlar birebir modelden gelir; atımların zamanlaması görseldir.
"""
from dataclasses import dataclass

import numpy as np

GENISLIK, YUKSEKLIK = 1440, 900
BIYO_SURE = 0.5  # bir fotoğrafın biyolojik süresi (sn)

# faz: (başlangıç, ad) — denemenin 0-1 arasındaki zamanında
FAZLAR = ((0.0, "koku"), (0.28, "kc"), (0.52, "mbon"), (0.74, "dopamin"))
FAZ_METNI = {
    "koku": "1 · Koku geliyor: 56 glomerül (PN) fotoğrafın kokusuyla ateşliyor",
    "kc": "2 · Kenyon hücreleri: en güçlü %5 ateşliyor, APL gerisini bastırıyor",
    "mbon": "3 · Çıkış nöronları oyluyor: yaklaş (köpek) mı, kaç (kedi) mı?",
    "dopamin_odul": "4 · Dopamin PAM (ödül): aktif KC'lerin 'kaç' bağlantıları zayıflıyor",
    "dopamin_ceza": "4 · Dopamin PPL1 (ceza): aktif KC'lerin 'yaklaş' bağlantıları zayıflıyor",
    "dopamin_test": "4 · Test: dopamin yok, sinek kendi başına karar veriyor",
}

# Hz cinsinden atım oranları
ORAN = {"pn_taban": 2.0, "pn_koku": 70.0, "kc_aktif": 45.0, "kc_taban": 0.3, "mbon_taban": 3.0, "mbon_max": 70.0,
        "dan_taban": 1.0, "dan_aktif": 90.0, "apl": 60.0}


def faz(t: float) -> str:
    """t: denemenin 0-1 arası zamanı."""
    return [ad for bas, ad in FAZLAR if t >= bas][-1]


@dataclass(frozen=True)
class Yerlesim:
    pn: np.ndarray          # (n_pn, 2) ekran konumu
    kc: np.ndarray          # (n_kc, 2)
    kc_bolge: np.ndarray    # (n_kc,) "γ", "α'β'", "αβ"
    mbon: np.ndarray        # (n_mbon, 2)
    mbon_grup: np.ndarray   # (n_mbon,) "yaklas" / "kac"
    mbon_ad: np.ndarray     # (n_mbon,)
    kc_mbon: np.ndarray     # (n_kc, n_mbon): KC'nin havuz içindeki sinaps payı (görsel dağıtım)
    pam: np.ndarray         # (n, 2)
    ppl1: np.ndarray        # (n, 2)
    apl: tuple
    bolge_merkez: dict      # bölge adı -> (x, y, yarıçap_x, yarıçap_y)


BOLGELER = {"γ": (700, 215, 230, 52), "α'β'": (700, 330, 230, 44), "αβ": (700, 440, 230, 56)}


def _kc_bolgesi(tip: str) -> str:
    if tip.startswith("KCg"):
        return "γ"
    return "α'β'" if tip.startswith("KCapb") else "αβ"


def _elips_noktalari(rng, n: int, merkez: tuple) -> np.ndarray:
    x, y, rx, ry = merkez
    aci, r = rng.random(n) * 2 * np.pi, np.sqrt(rng.random(n))
    return np.column_stack([x + rx * r * np.cos(aci), y + ry * r * np.sin(aci)])


def _havuz_paylari(kc_mbon: np.ndarray, grup: np.ndarray) -> np.ndarray:
    """Her KC'nin sinapslarını kendi havuzunda paya çevir; havuza hiç sinaps yoksa havuza eşit dağıt."""
    pay = np.zeros_like(kc_mbon, dtype=np.float32)
    for g in ("yaklas", "kac"):
        m = grup == g
        toplam = kc_mbon[:, m].sum(axis=1, keepdims=True)
        esit = np.full((1, m.sum()), 1 / m.sum(), dtype=np.float32)
        pay[:, m] = np.where(toplam > 0, kc_mbon[:, m] / np.maximum(toplam, 1e-9), esit)
    return pay


def _mbon_sutunu(grup: np.ndarray) -> np.ndarray:
    """Yaklaş MBON'ları üstte, kaç MBON'ları altta iki dikey sütun."""
    konum = np.zeros((len(grup), 2))
    for g, (y0, y1) in (("yaklas", (150, 300)), ("kac", (375, 500))):
        idx = np.flatnonzero(grup == g)
        sira = np.arange(len(idx)) // 2
        satir_sayisi = max(1, int(np.ceil(len(idx) / 2)))
        konum[idx, 0] = 1135 + 42 * (np.arange(len(idx)) % 2)
        konum[idx, 1] = y0 + (y1 - y0) * (sira + 0.5) / satir_sayisi
    return konum


def yerlesim_kur(n_pn: int, kc_tip: np.ndarray | None, mb: dict | None, tohum=0) -> Yerlesim:
    """kc_tip/mb verilirse gerçek devre (KC'ler bölgelerine, 43 MBON); yoksa bizim devre (2 MBON havuzu)."""
    rng = np.random.default_rng(tohum)
    aci = np.linspace(-np.pi / 2, 1.5 * np.pi, n_pn, endpoint=False)
    pn = np.column_stack([240 + 120 * np.cos(aci), 330 + 120 * np.sin(aci)])
    n_kc = len(kc_tip) if kc_tip is not None else 2597
    bolge = np.array([_kc_bolgesi(t) for t in kc_tip]) if kc_tip is not None else \
        rng.choice(list(BOLGELER), n_kc, p=[0.49, 0.18, 0.33])
    kc = np.zeros((n_kc, 2))
    for ad, merkez in BOLGELER.items():
        kc[bolge == ad] = _elips_noktalari(rng, int((bolge == ad).sum()), merkez)

    if mb is not None:
        m = mb["mbon_grup"] != "notr"
        grup, ad, kc_mbon = mb["mbon_grup"][m], mb["mbon_tip"][m], _havuz_paylari(mb["kc_mbon"][:, m], mb["mbon_grup"][m])
        n_pam, n_ppl1 = 153, 8
    else:
        grup, ad = np.array(["yaklas", "kac"]), np.array(["yaklaş havuzu", "kaç havuzu"])
        kc_mbon, n_pam, n_ppl1 = np.ones((n_kc, 2), dtype=np.float32), 40, 8
    return Yerlesim(
        pn=pn, kc=kc, kc_bolge=bolge, mbon=_mbon_sutunu(grup), mbon_grup=grup, mbon_ad=ad, kc_mbon=kc_mbon,
        pam=_elips_noktalari(rng, n_pam, (1000, 445, 38, 48)),   # PAM: kaç bölmelerine (alt) yakın
        ppl1=_elips_noktalari(rng, n_ppl1, (1000, 215, 16, 30)),  # PPL1: yaklaş bölmelerine (üst) yakın
        apl=(700, 528), bolge_merkez=BOLGELER,
    )


def mbon_aktivitesi(yer: Yerlesim, kod: np.ndarray, kc_yaklas: np.ndarray, kc_kac: np.ndarray) -> np.ndarray:
    """Her MBON'un girdisi: aktif KC'lerin havuz ağırlığı, sinaps payına göre MBON'lara dağıtılmış.
    Havuz toplamı modeldeki yaklaş/kaç değerine eşittir."""
    agirlik = np.where(yer.mbon_grup == "yaklas", 1.0, 0.0)[None, :] * kc_yaklas[:, None] + \
        np.where(yer.mbon_grup == "kac", 1.0, 0.0)[None, :] * kc_kac[:, None]
    return kod @ (yer.kc_mbon * agirlik)


def atimlar(rng, oranlar: np.ndarray, dt: float) -> np.ndarray:
    """Poisson atım: her nöron dt içinde oran*dt olasılıkla atar."""
    return rng.random(len(oranlar)) < np.asarray(oranlar) * dt


def oranlar(t: float, koku: np.ndarray, kod: np.ndarray, mbon_akt: np.ndarray, egitimde: bool, odul: bool) -> dict:
    """Denemenin t anında (0-1) her nöron grubunun atım oranı (Hz)."""
    f = faz(t)
    sonra = {ad: t >= bas for bas, ad in FAZLAR}
    pn = ORAN["pn_taban"] + ORAN["pn_koku"] * koku * (t < 0.92)
    kc = np.where(kod > 0, ORAN["kc_aktif"], ORAN["kc_taban"]) if sonra["kc"] and t < 0.92 else \
        np.full(len(kod), ORAN["kc_taban"])
    olcek = mbon_akt / max(mbon_akt.max(), 1e-9)
    mb = ORAN["mbon_taban"] + ORAN["mbon_max"] * olcek * (sonra["mbon"] and t < 0.95)
    dopamin = egitimde and f == "dopamin"
    return {"pn": pn, "kc": kc, "mbon": mb, "apl": ORAN["apl"] if f == "kc" else 2.0,
            "pam": ORAN["dan_aktif"] if dopamin and odul else ORAN["dan_taban"],
            "ppl1": ORAN["dan_aktif"] if dopamin and not odul else ORAN["dan_taban"]}


@dataclass(frozen=True)
class Iz:
    """Osiloskop için basit sızıntılı entegre-ateşle görünümlü voltaj izi (mV)."""
    v: float = -70.0
    noktalar: tuple = ()


def iz_ilerle(iz: Iz, surus: float, atti: bool, rng, uzunluk=360) -> Iz:
    hedef = -70.0 + 18.0 * surus
    v = iz.v + 0.25 * (hedef - iz.v) + rng.normal(0, 0.8)
    yeni = (30.0, -78.0) if atti else (min(v, -52.0),)
    return Iz(v=-78.0 if atti else v, noktalar=(iz.noktalar + yeni)[-uzunluk:])
