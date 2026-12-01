"""Aşama 6d: Evrim 2.0. Kablolar yerine genler (genel kurallar) evrimleşir.

Genom: glomerül bağlanma tercihi (56), KC başına girdi sayısı, seyreklik, öğrenme hızı, dereceli çıkış.
- Gelişim gürültüsü: aynı genomdan her değerlendirmede yeni bir rastgele kablolama büyür (ezberlenecek kablo yok).
- Her nesilde yeni doğrulama bölmesi (ezberlenecek sabit sınav yok); elitler de yeniden puanlanır.
- Puan: doğruluk + güven_ağırlığı x doğru tarafa verilen ortalama güven. 6d'de 0,5 idi: evrim sert öğrenmeyle
  "emin görünmeyi" seçip görmediği çiftte başarıyı düşürdü (ödül istismarı). 6e: 0 (yalnız doğruluk).
Gerçek devrede kablolar FlyWire'dan sabit; yalnız kablo dışı genler evrimleşir.
"""
from dataclasses import dataclass, replace

import numpy as np

from devre import Devre, egit, kc_kodu, mbon
from koku import katmanli_bol

ARALIK = {"girdi": (1, 12), "seyreklik": (0.01, 0.25), "hiz": (0.005, 0.4), "dereceli": (0.0, 1.0)}


@dataclass(frozen=True)
class Genom:
    glom: np.ndarray        # (n_pn,) log bağlanma tercihi (yalnız bizim devre)
    girdi: int = 4          # KC başına glomerül (yalnız bizim devre)
    seyreklik: float = 0.05
    hiz: float = 0.05
    dereceli: float = 0.0


@dataclass(frozen=True)
class Evrim2Ayari:
    nufus: int = 20
    nesil: int = 30
    elit: int = 3
    turnuva: int = 3
    guven_agirligi: float = 0.5
    ornek: int | None = None  # her nesilde görev başına rastgele bu kadar örnek (büyük veride hız ve ezbere karşı)


def baslangic_genomu(n_pn=56) -> Genom:
    return Genom(glom=np.zeros(n_pn))


def gelistir(genom: Genom, n_kc: int, rng, sablon: Devre | None = None) -> Devre:
    """Genomdan devre büyüt. sablon verilirse (gerçek devre) kablolar sablondan, yalnız diğer genler."""
    if sablon is not None:
        return replace(sablon, aktif_kc=max(1, int(n_kc * genom.seyreklik)), dereceli=genom.dereceli)
    n_pn = len(genom.glom)
    p = np.exp(genom.glom - genom.glom.max())
    anahtar = np.log(p / p.sum())[None, :] + rng.gumbel(size=(n_kc, n_pn))  # tercihe göre girdi seçimi
    pn_kc = (np.argsort(np.argsort(-anahtar, axis=1), axis=1) < genom.girdi).astype(np.float32)
    birler = np.ones(n_kc, dtype=np.float32)
    return Devre(pn_kc, birler, birler.copy(), max(1, int(n_kc * genom.seyreklik)), dereceli=genom.dereceli)


def _sinirla(ad: str, deger):
    alt, ust = ARALIK[ad]
    return type(deger)(min(max(deger, alt), ust))


def mutasyon(genom: Genom, rng, gercek: bool) -> Genom:
    log_degisim = lambda v: float(v * np.exp(rng.normal(0, 0.25)))
    yeni = replace(genom, seyreklik=_sinirla("seyreklik", log_degisim(genom.seyreklik)),
                   hiz=_sinirla("hiz", log_degisim(genom.hiz)),
                   dereceli=_sinirla("dereceli", float(genom.dereceli + rng.normal(0, 0.12))))
    if gercek:
        return yeni
    glom = genom.glom + rng.normal(0, 0.3, len(genom.glom)) * (rng.random(len(genom.glom)) < 0.2)
    girdi = _sinirla("girdi", int(genom.girdi + rng.choice([-1, 0, 0, 0, 1])))
    return replace(yeni, glom=glom, girdi=girdi)


def caprazla(a: Genom, b: Genom, rng) -> Genom:
    sec = lambda x, y: x if rng.random() < 0.5 else y
    return Genom(glom=np.where(rng.random(len(a.glom)) < 0.5, a.glom, b.glom), girdi=sec(a.girdi, b.girdi),
                 seyreklik=sec(a.seyreklik, b.seyreklik), hiz=sec(a.hiz, b.hiz), dereceli=sec(a.dereceli, b.dereceli))


def puan(devre: Devre, hiz: float, kokular, etiketler, egitim, dogrulama, guven_agirligi=0.5) -> float:
    """Doğruluk + guven_agirligi x doğru tarafa ortalama güven (-1..1)."""
    egitilmis = egit(devre, kokular[egitim], etiketler[egitim], hiz)
    yaklas, kac = mbon(egitilmis, kc_kodu(egitilmis, kokular[dogrulama]))
    isaret = 2 * etiketler[dogrulama] - 1
    guven = (yaklas - kac) / np.maximum(yaklas + kac, 1e-9)
    return float(((yaklas - kac > 0).astype(int) == etiketler[dogrulama]).mean()
                 + guven_agirligi * (isaret * guven).mean())


def genom_puani(genom, gorevler, bolmeler, rng, n_kc, sablon, guven_agirligi=0.5) -> float:
    """Her görevde yeni bir kablolama büyür; görevlerin ortalaması."""
    return float(np.mean([puan(gelistir(genom, n_kc, rng, sablon), genom.hiz, k, e, eg, do, guven_agirligi)
                          for (k, e), (eg, do) in zip(gorevler, bolmeler)]))


def evrimlestir2(gorevler: list, ayar: Evrim2Ayari, tohum: int, n_kc=2597, sablon: Devre | None = None):
    """(en iyi genom, geçmiş [(nesil en iyi, nesil ortalama)]). gorevler: [(kokular, etiketler)]."""
    rng = np.random.default_rng(tohum)
    n_pn = gorevler[0][0].shape[1]
    gercek = sablon is not None
    nufus = [baslangic_genomu(n_pn)] + [mutasyon(baslangic_genomu(n_pn), rng, gercek) for _ in range(ayar.nufus - 1)]
    gecmis = []
    for nesil in range(ayar.nesil + 1):
        bolmeler = []
        for _, e in gorevler:
            alt = np.sort(rng.choice(len(e), min(ayar.ornek or len(e), len(e)), replace=False))
            eg, do = katmanli_bol(e[alt], egitim_orani=0.75, tohum=int(rng.integers(1e9)))
            bolmeler.append((alt[eg], alt[do]))
        puanlar = np.array([genom_puani(g, gorevler, bolmeler, rng, n_kc, sablon, ayar.guven_agirligi) for g in nufus])
        gecmis.append((float(puanlar.max()), float(puanlar.mean())))
        if nesil == ayar.nesil:
            break
        sira = np.argsort(-puanlar)
        sec = lambda: nufus[max(rng.choice(len(nufus), ayar.turnuva, replace=False), key=lambda i: puanlar[i])]
        nufus = [nufus[i] for i in sira[:ayar.elit]] + \
            [mutasyon(caprazla(sec(), sec(), rng), rng, gercek) for _ in range(ayar.nufus - ayar.elit)]
    return nufus[int(np.argmax(puanlar))], gecmis
