"""Aşama 6: PN -> KC bağlantılarının evrimi.

Evrim yalnız kabloları (hangi KC hangi glomerülleri dinliyor) değiştirir. Her bireyin "hayatında" öğrenme
deneydeki dopamin kuralıyla aynen olur. Uygunluk: eğitim setinin içinden ayrılan doğrulama fotoğraflarındaki başarı.
Test fotoğrafları evrime hiç gösterilmez.
"""
from dataclasses import dataclass, replace

import numpy as np

from devre import Devre, egit, tahmin
from koku import katmanli_bol


@dataclass(frozen=True)
class EvrimAyari:
    nufus: int = 30
    nesil: int = 50
    elit: int = 4
    mutasyon: float = 0.02   # her çocukta yeniden bağlanan KC oranı
    turnuva: int = 3
    ic_bolme: int = 2        # uygunluk kaç farklı eğitim/doğrulama bölmesinin ortalaması
    hiz: float = 0.05


def mutasyon(pn_kc: np.ndarray, rng, oran: float) -> np.ndarray:
    """Seçilen KC'lerin bir girdisi başka bir glomerüle taşınır; KC başına girdi sayısı ve ağırlıklar korunur."""
    yeni = pn_kc.copy()
    adaylar = np.flatnonzero((yeni > 0).any(axis=1) & (yeni == 0).any(axis=1))
    for k in rng.choice(adaylar, size=min(len(adaylar), max(1, int(oran * len(yeni)))), replace=False):
        eski, bos = rng.choice(np.flatnonzero(yeni[k] > 0)), rng.choice(np.flatnonzero(yeni[k] == 0))
        yeni[k, bos], yeni[k, eski] = yeni[k, eski], 0
    return yeni


def caprazla(a: np.ndarray, b: np.ndarray, rng) -> np.ndarray:
    """Her KC'nin bağlantıları ebeveynlerden birinden bütün olarak gelir."""
    return np.where(rng.random(len(a))[:, None] < 0.5, a, b)


def ic_bolmeler(etiketler: np.ndarray, adet: int, tohum: int) -> list:
    return [katmanli_bol(etiketler, egitim_orani=0.75, tohum=1000 + tohum * 10 + i) for i in range(adet)]


def uygunluk(pn_kc: np.ndarray, sablon: Devre, kokular, etiketler, bolmeler, hiz: float) -> float:
    devre = replace(sablon, pn_kc=pn_kc)
    return float(np.mean([(tahmin(egit(devre, kokular[e], etiketler[e], hiz), kokular[d]) == etiketler[d]).mean()
                          for e, d in bolmeler]))


def turnuva_sec(rng, nufus: list, puan: np.ndarray, k: int) -> np.ndarray:
    adaylar = rng.choice(len(nufus), size=k, replace=False)
    return nufus[adaylar[np.argmax(puan[adaylar])]]


def evrimlestir(sablon: Devre, kokular, etiketler, ayar: EvrimAyari, tohum: int) -> tuple[np.ndarray, list]:
    """Tek görev. (en iyi pn_kc, nesil geçmişi [(en iyi, ortalama)]). kokular/etiketler yalnız eğitim seti."""
    return evrimlestir_cok(sablon, [(kokular, etiketler)], ayar, tohum)


def evrimlestir_cok(sablon: Devre, gorevler: list, ayar: EvrimAyari, tohum: int) -> tuple[np.ndarray, list]:
    """Çok görev: uygunluk, her görevin doğrulama başarılarının ortalaması (tek göreve ezberi azaltır)."""
    rng = np.random.default_rng(tohum)
    bolmeli = [(k, e, ic_bolmeler(e, ayar.ic_bolme, tohum)) for k, e in gorevler]
    puanla = lambda m: float(np.mean([uygunluk(m, sablon, k, e, b, ayar.hiz) for k, e, b in bolmeli]))
    nufus = [sablon.pn_kc] + [mutasyon(sablon.pn_kc, rng, ayar.mutasyon) for _ in range(ayar.nufus - 1)]
    puan = np.array([puanla(m) for m in nufus])
    gecmis = [(float(puan.max()), float(puan.mean()))]
    for _ in range(ayar.nesil):
        sira = np.argsort(-puan)[:ayar.elit]
        cocuklar = [mutasyon(caprazla(turnuva_sec(rng, nufus, puan, ayar.turnuva),
                                      turnuva_sec(rng, nufus, puan, ayar.turnuva), rng), rng, ayar.mutasyon)
                    for _ in range(ayar.nufus - ayar.elit)]
        nufus = [nufus[i] for i in sira] + cocuklar
        puan = np.concatenate([puan[sira], [puanla(c) for c in cocuklar]])
        gecmis.append((float(puan.max()), float(puan.mean())))
    return nufus[int(np.argmax(puan))], gecmis
