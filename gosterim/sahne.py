"""Gösterim sahnesi: eğitim akışını ve denemeleri deney fonksiyonlarıyla (kollar, simulasyon.adim) hesaplar.

Yalnız okur ve çağırır; deney dosyalarına, veri/ ve sonuclar/ klasörlerine yazmaz.
"""
from dataclasses import dataclass

import numpy as np

from dataclasses import replace

from devre import Devre
from evrim2 import gelistir
from gercek_devre import esdeger_rastgele, gercek_devre, sirali_esleme
from gosterim.evrimli import evrimli_mi, taban, tarif
from gosterim.gorevler import Gorev, gorev_yukle
from kollar import HIZ, N_KANAL, Kol, karar, kokla, kol_kur
from koku import KokuDonusumu, donusum_ogren, katmanli_bol
from simulasyon import Durum, Veri, adim


FOTO_YOK = "/web/foto-yok.svg"


def resim_adresi(yol: str) -> str:
    """Fotoğrafın sunucu adresi; fotoğraf yoksa (yol boş) yer tutucu."""
    return "/foto/" + yol if yol else FOTO_YOK


@dataclass(frozen=True)
class Akis:
    ad: str
    gorev: Gorev
    kol: Kol
    veri: Veri
    son: Devre                # eğitim bittikten sonraki devre (testte değişmez)
    adimlar: tuple            # her fotoğraf için bir sözlük (JSON'a hazır)
    agirlik_yaklas: np.ndarray  # (adım+1, n_kc) float16: her adımdan sonraki bağlantı gücü
    agirlik_kac: np.ndarray
    hiz: float = HIZ
    tarif: str = ""


def _yuvarla(dizi, basamak=3) -> list:
    return [round(float(x), basamak) for x in dizi]


def gorev_kolu(ad: str, mb: dict, gorev: Gorev, egitim: np.ndarray, tohum=0) -> Kol:
    """Deneydeki kol kurulumu. Zor mod (atla > 0): deney_uc_yontem gibi PCA 1+atla ... 56+atla kanalları."""
    if gorev.atla == 0:
        return kol_kur(ad, mb, gorev.vektorler, egitim, tohum)
    d = donusum_ogren(gorev.vektorler[egitim], boyut=N_KANAL + gorev.atla)
    kaydirilmis = KokuDonusumu(d.ortalama, d.eksenler[gorev.atla:], d.alt[gorev.atla:], d.ust[gorev.atla:])
    if ad == "bizim":
        return Kol(ad, esdeger_rastgele(mb, tohum), np.arange(N_KANAL), kaydirilmis)
    devre = gercek_devre(mb)
    return Kol(ad, devre, sirali_esleme(devre), kaydirilmis)


def akis_kur(ad: str, mb: dict, gorev: Gorev | None = None, tohum=0) -> Akis:
    gorev = gorev or gorev_yukle("kedi-kopek")
    egitim, test = katmanli_bol(gorev.etiketler, tohum=tohum)
    kol = gorev_kolu(taban(ad), mb, gorev, egitim, tohum)
    hiz, aciklama = HIZ, ""
    if evrimli_mi(ad):  # evrimli sürüm: aynı koku, devre tariften büyür (gerçek devrede kablolar sabit)
        genom, aciklama = tarif(gorev.ad, ad, kol.devre.pn_kc.shape[1])
        sablon = kol.devre if taban(ad) == "gercek" else None
        kol = replace(kol, ad=ad, devre=gelistir(genom, kol.devre.pn_kc.shape[0], np.random.default_rng(tohum), sablon))
        hiz = genom.hiz
    veri = Veri(gorev.vektorler, kokla(kol, gorev.vektorler), gorev.etiketler, gorev.yollar,
                np.concatenate([egitim, test]), len(egitim), hiz)
    devre = kol.devre
    durum, adimlar = Durum(devre), []
    yaklas, kac = [devre.kc_yaklas], [devre.kc_kac]
    for n in range(len(veri.sira)):
        onceki = durum.devre
        durum, k = adim(veri, durum)
        degisen = np.flatnonzero((durum.devre.kc_yaklas != onceki.kc_yaklas) | (durum.devre.kc_kac != onceki.kc_kac))
        adimlar.append({
            "n": n, "indeks": k.indeks, "resim": resim_adresi(veri.yollar[k.indeks]), "etiket": k.etiket,
            "egitimde": k.egitimde, "karar": k.karar, "dogru": k.karar == k.etiket,
            "yaklas": round(k.yaklas, 3), "kac": round(k.kac, 3),
            "aktif": np.flatnonzero(k.kod).tolist(), "koku": _yuvarla(veri.kokular[k.indeks]),
            "degisen": degisen.tolist(), "yeni_yaklas": _yuvarla(durum.devre.kc_yaklas[degisen], 4),
            "yeni_kac": _yuvarla(durum.devre.kc_kac[degisen], 4),
        })
        yaklas.append(durum.devre.kc_yaklas)
        kac.append(durum.devre.kc_kac)
    return Akis(ad, gorev, kol, veri, durum.devre, tuple(adimlar),
                np.array(yaklas, dtype=np.float16), np.array(kac, dtype=np.float16), hiz, aciklama)


def galeri(akis: Akis) -> list[dict]:
    """Sineğin eğitimde görmediği test fotoğrafları."""
    test = akis.veri.sira[akis.veri.n_egitim:]
    return [{"indeks": int(i), "resim": resim_adresi(akis.veri.yollar[i]), "etiket": int(akis.veri.etiketler[i])}
            for i in test]


def _karar_sozlugu(akis: Akis, koku: np.ndarray, etiket: int | None) -> dict:
    s = karar(akis.son, koku)
    return {"kol": akis.ad, "karar": s["karar"], "yaklas": round(s["yaklas"], 3), "kac": round(s["kac"], 3),
            "guven": round(s["guven"], 3), "aktif": np.flatnonzero(s["kod"]).tolist(), "koku": _yuvarla(koku),
            "etiket": etiket, "dogru": None if etiket is None else s["karar"] == etiket}


def dene_test_fotografi(akis: Akis, indeks: int) -> dict:
    if indeks not in set(akis.veri.sira[akis.veri.n_egitim:].tolist()):
        raise ValueError("yalnız test fotoğrafları denenebilir")
    return _karar_sozlugu(akis, akis.veri.kokular[indeks], int(akis.veri.etiketler[indeks]))


def dene_vektor(akis: Akis, clip_vektoru: np.ndarray) -> dict:
    """Yüklenen fotoğrafın CLIP vektörü: bu kolun koku dönüşümüyle koklatılır."""
    return _karar_sozlugu(akis, kokla(akis.kol, clip_vektoru[None, :])[0], None)


def ozet(akis: Akis) -> dict:
    test = [a["dogru"] for a in akis.adimlar if not a["egitimde"]]
    return {"kol": akis.ad, "gorev": akis.gorev.ad, "baslik": akis.gorev.baslik, "siniflar": list(akis.gorev.siniflar),
            "n_egitim": akis.veri.n_egitim, "toplam": len(akis.adimlar),
            "test_basari": float(np.mean(test)), "n_kc": int(akis.son.kc_kac.shape[0]),
            "hiz": round(akis.hiz, 3), "seyreklik": round(akis.son.aktif_kc / akis.son.kc_kac.shape[0], 3),
            "dereceli": round(float(akis.son.dereceli), 2), "tarif": akis.tarif}
