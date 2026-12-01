"""CLIP vektörü -> 50 boyutlu "koku": her boyut bir PN'nin 0-1 arası ateşleme hızı.

PCA ve ölçek yalnız eğitim verisinden öğrenilir; test verisi aynı dönüşümle koklatılır.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KokuDonusumu:
    ortalama: np.ndarray  # (d,)
    eksenler: np.ndarray  # (boyut, d): PCA eksenleri
    alt: np.ndarray       # (boyut,): %1'lik değer -> 0
    ust: np.ndarray       # (boyut,): %99'luk değer -> 1


def donusum_ogren(vektorler: np.ndarray, boyut=50) -> KokuDonusumu:
    ortalama = vektorler.mean(axis=0)
    _, _, vt = np.linalg.svd(vektorler - ortalama, full_matrices=False)
    eksenler = vt[:boyut]
    izdusum = (vektorler - ortalama) @ eksenler.T
    alt, ust = np.percentile(izdusum, [1, 99], axis=0)
    return KokuDonusumu(ortalama=ortalama, eksenler=eksenler, alt=alt, ust=ust)


def koklat(donusum: KokuDonusumu, vektorler: np.ndarray) -> np.ndarray:
    izdusum = (vektorler - donusum.ortalama) @ donusum.eksenler.T
    return np.clip((izdusum - donusum.alt) / (donusum.ust - donusum.alt), 0, 1)


def katmanli_bol(etiketler: np.ndarray, egitim_orani=0.8, tohum=0) -> tuple[np.ndarray, np.ndarray]:
    """Her sınıftan aynı oranda eğitim/test indeksi; ikisi de karışık sırada."""
    rng = np.random.default_rng(tohum)
    siniflar = [rng.permutation(np.flatnonzero(etiketler == s)) for s in np.unique(etiketler)]
    kesimler = [int(len(s) * egitim_orani) for s in siniflar]
    egitim = np.concatenate([s[:k] for s, k in zip(siniflar, kesimler)])
    test = np.concatenate([s[k:] for s, k in zip(siniflar, kesimler)])
    return rng.permutation(egitim), rng.permutation(test)
