"""Sahte koku verisi: iki sınıf, her biri bir prototip koku etrafında gürültülü örnekler."""
import numpy as np


def iki_sinif(n_sinif=300, n_pn=50, gurultu=0.3, tohum=0) -> tuple[np.ndarray, np.ndarray]:
    """(kokular, etiketler): karıştırılmış, 0-1 arasına kırpılmış."""
    rng = np.random.default_rng(tohum)
    prototipler = rng.random((2, n_pn))
    etiketler = np.repeat([0, 1], n_sinif)
    kokular = np.clip(prototipler[etiketler] + gurultu * rng.standard_normal((2 * n_sinif, n_pn)), 0, 1)
    sira = rng.permutation(2 * n_sinif)
    return kokular[sira], etiketler[sira]


def bol(kokular: np.ndarray, etiketler: np.ndarray, egitim_orani=0.8):
    """Sırayı koruyarak eğitim/test ayrımı (veri zaten karışık)."""
    k = int(len(kokular) * egitim_orani)
    return kokular[:k], etiketler[:k], kokular[k:], etiketler[k:]
