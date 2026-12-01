"""Aşama 4.2b: FlyWire matrislerinden Devre kur (rastgele devreyle aynı yapı, aynı öğrenme kuralı).

48 MBON iki havuza toplanır (yaklaş / kaç). Aynı havuzdaki MBON'lar dopaminden aynı oranda etkilendiği için
doğrusal okumada bu kayıpsız. Dopamin almayan (nötr) MBON'lar karara katılmaz.
"""
import numpy as np

from devre import Devre, devre_kur


def mb_yukle(yol="veri/flywire/mb_sag.npz") -> dict:
    return dict(np.load(yol, allow_pickle=False))


def _satir_normalize(m: np.ndarray) -> np.ndarray:
    toplam = m.sum(axis=1, keepdims=True)
    return np.divide(m, toplam, out=np.zeros_like(m), where=toplam > 0)


def _havuz(mb: dict, grup: str) -> np.ndarray:
    agirlik = mb["kc_mbon"][:, mb["mbon_grup"] == grup].sum(axis=1)
    return (agirlik / agirlik.mean()).astype(np.float32)


def gercek_devre(mb: dict, seyreklik=0.05, normalize=True, gercek_mbon=False) -> Devre:
    """normalize: her KC'nin girdisi toplam 1 (çok sinapslı KC hep kazanmasın).
    gercek_mbon: KC -> MBON başlangıç ağırlıkları sinaps sayısı (havuz ortalaması 1); değilse hepsi 1."""
    pn_kc = _satir_normalize(mb["pn_kc"]) if normalize else mb["pn_kc"].astype(np.float32)
    n_kc = pn_kc.shape[0]
    birler = np.ones(n_kc, dtype=np.float32)
    return Devre(
        pn_kc=pn_kc.astype(np.float32),
        kc_yaklas=_havuz(mb, "yaklas") if gercek_mbon else birler,
        kc_kac=_havuz(mb, "kac") if gercek_mbon else birler.copy(),
        aktif_kc=int(n_kc * seyreklik),
    )


def karisik_devre(mb: dict, tohum: int, seyreklik=0.05) -> Devre:
    """Kontrol: her KC'nin girdi ağırlıkları korunur, hangi glomerülden geldiği karıştırılır."""
    gercek = gercek_devre(mb, seyreklik)
    karisik = np.random.default_rng(tohum).permuted(gercek.pn_kc, axis=1)
    return Devre(karisik, gercek.kc_yaklas, gercek.kc_kac, gercek.aktif_kc)


def esdeger_rastgele(mb: dict, tohum: int, seyreklik=0.05) -> Devre:
    """Kontrol: aynı boyutta (KC, glomerül) rastgele devre; KC başına glomerül sayısı gerçeğin ortalaması."""
    n_kc, n_pn = mb["pn_kc"].shape
    girdi = int(round((mb["pn_kc"] > 0).sum(axis=1).mean()))
    return devre_kur(n_pn=n_pn, n_kc=n_kc, girdi_sayisi=girdi, seyreklik=seyreklik, tohum=tohum)


def sirali_esleme(devre: Devre) -> np.ndarray:
    """esleme[i] = PCA kanalı i'nin gittiği glomerül: en bilgili kanal en çok temsil edilen glomerüle."""
    return np.argsort(-devre.pn_kc.sum(axis=0))


def rastgele_esleme(n: int, tohum: int) -> np.ndarray:
    return np.random.default_rng(tohum + 100).permutation(n)


def eslestir(kokular: np.ndarray, esleme: np.ndarray) -> np.ndarray:
    """PCA sırasındaki kokuları glomerül sırasına diz (sütun esleme[i] <- PCA kanalı i)."""
    return kokular[:, np.argsort(esleme)]
