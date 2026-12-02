"""Aşama 13: kişisel Reels deneyinin verisi. Etiket, gruplar, dışlamalar, ilk kare vektörleri.

Girdi: veri/kisisel/reels.csv, veri/kisisel/clip.npz (kisisel_clip.py), sonuclar/13_isaretler.csv (kisisel_isaret.py),
       veri/kisisel/dislananlar.csv (isteğe bağlı; gözle bulunan, Reels sanılmış bölümler: kayit,sira,neden)
- İçerik süresi = izleme_sn + hiz2_sn (basılı 2x'te geçen süre iki kat sayılır). Kilitli 2x ölçülmediği için sayılmaz.
- Etiket = içerik süresi >= eşik (sn) -> 1 "izledi", altı 0 "geçti".
- Girdi yalnız her Reels'te bulunan en erken kare (a0.3: oturmadan 0,3 sn sonra; 0,3 sn'den kısa izlenende kaydırmadan
  hemen önceki kare). Kare sayısı etiketi ele verdiği için başka kare kullanılmaz.
- Dışarıda: Reels olmayan bölümler, kayıt başında/sonunda kesik bölümler (süre ve ilk kare eksik),
  dislananlar.csv'deki bölümler (gözle bulunan, Reels sanılmış ekranlar; paylaşılan sette "önerilen hesaplar" kartı).
- Grup: aynı Reels'e dönüşler (ayni_reels_sira) tek grup; bölmelerde ayrılmaz.
- Reklam: arayüzdeki "Sponsorlu" yazısı (a0.3 ya da son karede NCC >= SPONSOR_ESIGI). CLIP'e girmez, yalnız kontrol.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TABLO = Path("veri/kisisel/reels.csv")
CLIP = Path("veri/kisisel/clip.npz")
ISARET = Path("sonuclar/13_isaretler.csv")
ILK_KARE = "a0.3"
SPONSOR_ESIGI = 0.7  # puanlar iki tepeli (< 0,53 / > 0,72); 0,72-0,86 arası 6 kare gözle "Sponsorlu" doğrulandı
DISLANANLAR = Path("veri/kisisel/dislananlar.csv")


def dislananlari_oku(yol: Path = DISLANANLAR) -> set:
    """{(kayit, sira)}: elle dışlanan bölümler; dosya yoksa boş küme."""
    if not Path(yol).exists():
        return set()
    t = pd.read_csv(yol)
    return {(str(k), int(s)) for k, s in zip(t["kayit"], t["sira"])}


def icerik_suresi(izleme_sn: np.ndarray, hiz2_sn: np.ndarray) -> np.ndarray:
    """Basılı 2x'te geçen saniye içerikte iki saniyedir: izleme + hiz2."""
    return np.asarray(izleme_sn, dtype=float) + np.nan_to_num(np.asarray(hiz2_sn, dtype=float))


def etiketle(icerik: np.ndarray, esik: float) -> np.ndarray:
    return (np.asarray(icerik) >= esik).astype(int)


def gruplar(kayit: np.ndarray, sira: np.ndarray, ayni_reels_sira: np.ndarray) -> np.ndarray:
    """Aynı Reels'in tekrarları aynı grup numarasını alır (zincirler birleşir); diğerleri tek başına."""
    anahtar = list(zip(kayit, np.asarray(sira, dtype=int)))
    ebeveyn = {a: a for a in anahtar}

    def kok(a):
        while ebeveyn[a] != a:
            a = ebeveyn[a]
        return a

    for (k, s), onceki in zip(anahtar, ayni_reels_sira):
        hedef = (k, int(onceki)) if pd.notna(onceki) else None
        if hedef in ebeveyn:
            ebeveyn[kok((k, s))] = kok(hedef)
    kokler = [kok(a) for a in anahtar]
    numara = {a: i for i, a in enumerate(dict.fromkeys(kokler))}
    return np.array([numara[a] for a in kokler])


def secim_maskesi(tablo: pd.DataFrame, reels_degil: set | None = None) -> np.ndarray:
    """Deneye giren satırlar: Reels, kesik değil, elle dışlananlar değil (verilmezse dislananlar.csv)."""
    reels_degil = dislananlari_oku() if reels_degil is None else reels_degil
    elle = np.array([(k, int(s)) in reels_degil for k, s in zip(tablo["kayit"], tablo["sira"])], dtype=bool)
    kesik = tablo["kesik"].fillna("").astype(str).str.len().to_numpy() > 0
    return (tablo["bolum_turu"].to_numpy() == "reels") & ~kesik & ~elle


def ilk_kare_satirlari(clip_kayit: np.ndarray, clip_sira: np.ndarray, clip_etiket: np.ndarray,
                       kayit: np.ndarray, sira: np.ndarray, ilk=ILK_KARE) -> np.ndarray:
    """Her (kayıt, sıra) için clip.npz'deki ilk kare satırının indeksi; eksikse hata."""
    yer = {(k, int(s)): i for i, (k, s, e) in enumerate(zip(clip_kayit, clip_sira, clip_etiket)) if e == ilk}
    eksik = [(k, s) for k, s in zip(kayit, sira) if (k, int(s)) not in yer]
    if eksik:
        raise ValueError(f"ilk karesi olmayan Reels: {eksik[:5]}")
    return np.array([yer[(k, int(s))] for k, s in zip(kayit, sira)])


def reklam_isareti(isaret: pd.DataFrame, kayit: np.ndarray, sira: np.ndarray, esik=SPONSOR_ESIGI) -> np.ndarray:
    puan = isaret.set_index(["kayit", "sira"])[["sponsor_ilk", "sponsor_son"]].max(axis=1)
    return np.array([puan.loc[(k, int(s))] >= esik for k, s in zip(kayit, sira)], dtype=bool)


def yukle(surum="kirpik") -> dict:
    """Deney verisi: vektor (n, 512), icerik, kayit, sira, grup, zaman (sıralama), reklam, izlenen_oran."""
    tablo = pd.read_csv(TABLO)
    grup_tum = gruplar(tablo["kayit"].to_numpy(), tablo["sira"].to_numpy(), tablo["ayni_reels_sira"].to_numpy())
    secili = secim_maskesi(tablo)
    t = tablo[secili].reset_index(drop=True)
    clip = np.load(CLIP)
    satir = ilk_kare_satirlari(clip["kayit"], clip["sira"], clip["kare_etiketi"], t["kayit"].to_numpy(),
                               t["sira"].to_numpy())
    kayit_sirasi = {k: i for i, k in enumerate(sorted(t["kayit"].unique()))}
    return {"vektor": clip[surum][satir], "icerik": icerik_suresi(t["izleme_sn"], t["hiz2_sn"]),
            "kayit": t["kayit"].to_numpy(str), "sira": t["sira"].to_numpy(int), "grup": grup_tum[secili],
            "zaman": np.array([kayit_sirasi[k] * 1e6 + o for k, o in zip(t["kayit"], t["oturma_sn"])]),
            "reklam": reklam_isareti(pd.read_csv(ISARET), t["kayit"].to_numpy(), t["sira"].to_numpy()),
            "izlenen_oran": t["izlenen_oran"].to_numpy(float)}
