"""Mushroom body mini devresi: PN -> KC -> MBON, dopaminle öğrenme.

Biyolojik kural: dopamin, o anda aktif olan Kenyon hücrelerinin karşı
taraftaki MBON'a giden bağlantısını zayıflatır.
- Ödül (PAM): aktif KC -> "kaç" MBON bağlantısı zayıflar, yaklaşma baskın çıkar.
- Ceza (PPL1): aktif KC -> "yaklaş" MBON bağlantısı zayıflar, kaçma baskın çıkar.
"""
from dataclasses import dataclass, replace
from functools import reduce

import numpy as np


@dataclass(frozen=True)
class Devre:
    pn_kc: np.ndarray      # (n_kc, n_pn), 0/1: hangi koku kanalı hangi KC'ye bağlı
    kc_yaklas: np.ndarray  # (n_kc,): KC -> yaklaş MBON ağırlıkları
    kc_kac: np.ndarray     # (n_kc,): KC -> kaç MBON ağırlıkları
    aktif_kc: int          # APL inhibisyonu: her kokuda ateşleyen KC sayısı
    kc_ort: np.ndarray | None = None  # homeostaz (isteğe bağlı): KC'nin olağan girdisi
    kc_std: np.ndarray | None = None  # ve yayılımı; varsa girdi bunlara göre ölçeklenir
    dereceli: float = 0.0  # 0 = açık/kapalı kod (varsayılan); 1 = aktif KC uyarılma gücünü de iletir


def _siralar(m: np.ndarray) -> np.ndarray:
    """Her satırda elemanın küçükten büyüğe sırası (0 = en küçük)."""
    return m.argsort(axis=-1).argsort(axis=-1)


def devre_kur(n_pn=50, n_kc=2000, girdi_sayisi=7, seyreklik=0.05, tohum=0) -> Devre:
    """Rastgele bağlantılı devre: her KC tam `girdi_sayisi` PN dinler."""
    rng = np.random.default_rng(tohum)
    pn_kc = (_siralar(rng.random((n_kc, n_pn))) < girdi_sayisi).astype(np.float32)
    return Devre(
        pn_kc=pn_kc,
        kc_yaklas=np.ones(n_kc, dtype=np.float32),
        kc_kac=np.ones(n_kc, dtype=np.float32),
        aktif_kc=int(n_kc * seyreklik),
    )


def kc_kodu(devre: Devre, koku: np.ndarray) -> np.ndarray:
    """Koku (n_pn,) ya da (n, n_pn) -> seyrek 0/1 KC kodu; en güçlü `aktif_kc` hücre ateşler."""
    surus = koku @ devre.pn_kc.T
    if devre.kc_ort is not None:
        surus = (surus - devre.kc_ort) / devre.kc_std
    n_kc = devre.pn_kc.shape[0]
    acik = (_siralar(surus) >= n_kc - devre.aktif_kc).astype(np.float32)
    if devre.dereceli == 0:
        return acik
    # dereceli: aktif hücrenin değeri, eşiği (en güçlü pasif hücre) ne kadar aştığına göre 0-1
    esik = np.partition(surus, n_kc - devre.aktif_kc - 1, axis=-1)[..., n_kc - devre.aktif_kc - 1, None]
    guc = np.clip((surus - esik) / (surus.max(axis=-1, keepdims=True) - esik + 1e-9), 0, 1)
    return (acik * ((1 - devre.dereceli) + devre.dereceli * guc)).astype(np.float32)


def homeostaz(devre: Devre, kokular: np.ndarray) -> Devre:
    """Her KC eşiğini kendi olağan girdisine göre ayarlar (etiket kullanılmaz).
    Girdisi hiç değişmeyen KC (ör. koku girdisi olmayan) hiç ateşlemez."""
    surus = kokular @ devre.pn_kc.T
    std = surus.std(axis=0)
    return replace(devre, kc_ort=surus.mean(axis=0), kc_std=np.where(std > 0, std, np.inf))


def mbon(devre: Devre, kod: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """KC kodundan (yaklaş, kaç) MBON tepkileri."""
    return kod @ devre.kc_yaklas, kod @ devre.kc_kac


def ogren(devre: Devre, koku: np.ndarray, odul: bool, hiz=0.2, guclendirme=0.0, geri=0.0) -> Devre:
    """Tek koku + dopamin: aktif KC'lerin karşı MBON bağlantısı zayıflar. Yeni devre döner.

    Doygunluğa karşı iki isteğe bağlı mekanizma (0 = kapalı, eski kural):
    - guclendirme: aynı anda aktif KC'nin öbür taraftaki bağlantısı 1'e doğru toparlanır (oran hiz * guclendirme).
    - geri: her adımda tüm bağlantılar 1'e doğru biraz döner (unutma).
    """
    kod = kc_kodu(devre, koku)
    zayif, guclu = (devre.kc_kac, devre.kc_yaklas) if odul else (devre.kc_yaklas, devre.kc_kac)
    zayif = zayif * (1 - hiz * kod)
    guclu = guclu + hiz * guclendirme * kod * (1 - guclu)
    zayif, guclu = (w + geri * (1 - w) for w in (zayif, guclu))
    if odul:
        return replace(devre, kc_kac=zayif, kc_yaklas=guclu)
    return replace(devre, kc_yaklas=zayif, kc_kac=guclu)


def egit(devre: Devre, kokular: np.ndarray, etiketler: np.ndarray, hiz=0.2, guclendirme=0.0,
         geri=0.0) -> Devre:
    """Kokuları sırayla koklat; etiket 1 -> PAM (ödül), 0 -> PPL1 (ceza)."""
    return reduce(
        lambda d, ornek: ogren(d, ornek[0], bool(ornek[1]), hiz, guclendirme, geri),
        zip(kokular, etiketler),
        devre,
    )


def tahmin(devre: Devre, kokular: np.ndarray) -> np.ndarray:
    """Dopaminsiz koklat: yaklaş - kaç > 0 ise 1."""
    yaklas, kac = mbon(devre, kc_kodu(devre, kokular))
    return (yaklas - kac > 0).astype(int)
