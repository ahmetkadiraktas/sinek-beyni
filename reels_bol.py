"""Kare özelliklerinden Reels kaydırmalarını ve ekran tipini bulur (saf fonksiyonlar).

Kaydırma ile video içi kesmeyi ayırma ölçütü:
- Kaydırmada içerik VE arayüz katmanı (hesap adı, ikonlar) birlikte dikey kayar. Ardışık iki
  kare arasında en iyi dikey kayma s aranır; s kaydırılmış önceki kare sonrakiyle iyi örtüşür
  (hem düz ortalama hatada hem de yalnız parlak/yazı piksellerinde).
- Video içi sert kesmede hiçbir s iyi örtüşmez ya da yalnız karanlık alanlar örtüşür; sabit
  duran beyaz arayüz katmanı kaydırılınca boşluğa düştüğü için parlak piksel hatası yüksek kalır.
- Tam kaydırmada ardışık kaymaların toplamı yaklaşık bir ekran boyu (içerik yüksekliği) eder.
  Toplamı küçük olan koşu yarım kalan kaydırmadır (parmak geri bırakılmış); işareti ters olan
  koşu önceki Reels'e geri dönüştür. Döngüye giren video kayma üretmez, sınır sayılmaz.
"""
import numpy as np

ICERIK = (9, 179)          # kucuk dizisinde içerik satırları (y ~54..1074 proxy)
ALT_BANT = (183, 201)      # kucuk dizisinde alt gezinme / yorum çubuğu satırları
EKRAN_BOYU = ICERIK[1] - ICERIK[0]
EN_AZ_ORTUSME = 25         # kayma ararken en az örtüşen satır
TAM_KAYMA = (135, 215)     # tam kaydırma için beklenen net kayma (satır)
EMIN_KAYMA = (155, 195)
YARIM_KAYMA = 25
EN_AZ_TAM = 90          # bundan küçük tek yönlü toplam yarım kaydırmadır
GUVENILIR_UST = 133     # bu kaymada örtüşme ~37 satır; tahmin güvenilmez


def kayma_hatalari(onceki: np.ndarray, simdiki: np.ndarray) -> np.ndarray:
    """Her dikey kayma s için ortalama mutlak hata; dizin s + azami. s>0: içerik yukarı kaydı."""
    yuk = onceki.shape[0]
    azami = yuk - EN_AZ_ORTUSME
    hatalar = np.empty(2 * azami + 1, np.float32)
    for s in range(-azami, azami + 1):
        a, b = (onceki[s:], simdiki[:yuk - s]) if s >= 0 else (onceki[:yuk + s], simdiki[-s:])
        hatalar[s + azami] = np.abs(a - b).mean()
    return hatalar


def kaydir(onceki: np.ndarray, simdiki: np.ndarray, s: int) -> tuple[np.ndarray, np.ndarray]:
    """s kadar kaymada örtüşen iki parça."""
    yuk = onceki.shape[0]
    return (onceki[s:], simdiki[:yuk - s]) if s >= 0 else (onceki[:yuk + s], simdiki[-s:])


def parlak_hata(a: np.ndarray, b: np.ndarray, esik: float = 60) -> float:
    """Yalnız iki kareden birinde parlak olan piksellerde ortalama hata (arayüz yazıları, ikonlar)."""
    maske = (a > esik) | (b > esik)
    return float(np.abs(a - b)[maske].mean()) if maske.sum() > 20 else float("nan")


def kayma_olc(onceki: np.ndarray, simdiki: np.ndarray, degisim_esigi: float = 4) -> np.ndarray:
    """Bir kare çifti için [s, hata_s, hata_0, parlak_hata_s, parlak_hata_0]."""
    onceki, simdiki = onceki.astype(np.float32), simdiki.astype(np.float32)
    hata0 = float(np.abs(onceki - simdiki).mean())
    if hata0 < degisim_esigi:
        return np.array([0, hata0, hata0, np.nan, np.nan], np.float32)
    hatalar = kayma_hatalari(onceki, simdiki)
    s = int(np.argmin(hatalar)) - (len(hatalar) - 1) // 2
    return np.array([s, hatalar[s + (len(hatalar) - 1) // 2], hata0,
                     parlak_hata(*kaydir(onceki, simdiki, s)), parlak_hata(onceki, simdiki)], np.float32)


def kayma_dizisi(kucuk: np.ndarray) -> np.ndarray:
    """(N, 5) dizi; satır i, kare i-1 -> i çiftinin ölçümü (satır 0 sıfır)."""
    icerik = kucuk[:, ICERIK[0]:ICERIK[1]]
    olcum = np.zeros((len(kucuk), 5), np.float32)
    for i in range(1, len(kucuk)):
        olcum[i] = kayma_olc(icerik[i - 1], icerik[i])
    return olcum


def iyi_kayma(olcum: np.ndarray) -> np.ndarray:
    """Gerçek dikey kaymaya benzeyen çiftler (içerik + arayüz birlikte kaymış)."""
    s, hs, h0, ps, p0 = olcum.T
    parlak_iyi = np.where(np.isnan(ps), True, ps <= np.minimum(0.55 * np.nan_to_num(p0, nan=255), 50))
    return (np.abs(s) >= 2) & (h0 >= 4) & (hs <= 0.6 * h0) & parlak_iyi


def kosular(iyi: np.ndarray, bosluk: int = 2) -> list[tuple[int, int]]:
    """İyi kayma çiftlerini, aralarında en çok `bosluk` kare olan koşulara gruplar."""
    dizin = np.flatnonzero(iyi)
    if not len(dizin):
        return []
    bolme = np.flatnonzero(np.diff(dizin) > bosluk + 1)
    baslar = np.r_[dizin[0], dizin[bolme + 1]]
    sonlar = np.r_[dizin[bolme], dizin[-1]]
    return list(zip(baslar.tolist(), sonlar.tolist()))


def yon_toplami(kaymalar: np.ndarray, iyi: np.ndarray, isaret: int, baskin: bool) -> tuple[float, bool]:
    """Bir yöndeki kaymaların toplamı ve ekran boyuna tamamlama yapılıp yapılmadığı.

    Güvenilir: iyi ve |s| < GUVENILIR_UST. Baskın yönde, ölçütü geçemeyen ama makul kayma
    gösteren çiftler de eklenir (koyu/tekdüze karelerde eşleşme zayıflar). Çok büyük kaymalar
    (örtüşme çok az) yalnız toplam bir ekran boyuna yetmiyorsa ve en çok ekran boyuna kadar eklenir.
    """
    yonlu = kaymalar * isaret
    makul = (yonlu >= 2) & (yonlu < GUVENILIR_UST) & (iyi | baskin)
    cekirdek = float(yonlu[makul].sum())
    buyuk = (yonlu >= GUVENILIR_UST) & (iyi | baskin)
    if baskin and cekirdek < TAM_KAYMA[0] and buyuk.any():
        return min(cekirdek + float(yonlu[buyuk].sum()), float(EKRAN_BOYU)), True
    return cekirdek, False


def kosu_turu(ileri: float, geri: float) -> str:
    """Koşudaki ileri/geri toplamlarına göre tür: ileri, geri, yarim ya da ''."""
    if ileri >= EN_AZ_TAM and geri < 0.35 * ileri:
        return "ileri"
    if geri >= EN_AZ_TAM and ileri < 0.35 * geri:
        return "geri"
    return "yarim" if max(ileri, geri) >= YARIM_KAYMA else ""


def tek_cift_gecerli(olcum: np.ndarray, i: int, esik: float = 15) -> bool:
    """Tek çiftlik koşu: gerçek kaydırmada komşu çiftler de büyük değişim gösterir."""
    once = olcum[i - 1, 2] if i >= 1 else 0
    sonra = olcum[i + 1, 2] if i + 1 < len(olcum) else 0
    return bool(once >= esik and sonra >= esik and abs(olcum[i, 0]) < GUVENILIR_UST)


def kosu_olayi(olcum: np.ndarray, iyi: np.ndarray, bas: int, son: int) -> dict | None:
    """Bir kayma koşusunu olaya çevirir; önemsizse None."""
    dilim = slice(bas, son + 1)
    if bas == son and not tek_cift_gecerli(olcum, bas):
        return None
    kayma, iyi_d = olcum[dilim, 0], iyi[dilim]
    guvenli = iyi_d & (np.abs(kayma) < GUVENILIR_UST)
    ileri_baskin = kayma[guvenli & (kayma > 0)].sum() >= -kayma[guvenli & (kayma < 0)].sum()
    ileri, tahmin_i = yon_toplami(kayma, iyi_d, 1, ileri_baskin)
    geri, tahmin_g = yon_toplami(kayma, iyi_d, -1, not ileri_baskin)
    tur = kosu_turu(ileri, geri)
    if not tur:
        return None
    net = ileri if tur == "ileri" else -geri if tur == "geri" else ileri - geri
    emin = (tur == "yarim" or (EMIN_KAYMA[0] <= abs(net) <= EMIN_KAYMA[1] and bas < son
                                and not (tahmin_i if tur == "ileri" else tahmin_g)))
    return {"bas": bas - 1, "son": son, "net": net, "tur": tur, "emin": bool(emin)}


def hiz2_engeli(hiz2: np.ndarray | None, bas: int, son: int, emin: bool) -> bool:
    """2x basılıyken kaydırma olamaz: koşu boyunca 2x sürüyorsa ya da 2x bırakılırken başlayan
    belirsiz bir koşuysa (arayüzün geri belirmesi kayma gibi görünür) olay atılır."""
    if hiz2 is None:
        return False
    sur = hiz2[max(bas - 2, 0)] and hiz2[min(son + 1, len(hiz2) - 1)]
    birakma = hiz2[max(bas - 3, 0):bas + 2].any() and not emin
    return bool(sur or birakma)


def kaydirma_olaylari(olcum: np.ndarray, hiz2: np.ndarray | None = None) -> list[dict]:
    """Kayma koşularını olaylara çevirir; hiz2 (kare başına 2x basılı mı) verilirse 2x engeli uygulanır."""
    iyi = iyi_kayma(olcum)
    olaylar = []
    for bas, son in kosular(iyi):
        olay = kosu_olayi(olcum, iyi, bas, son)
        if olay and not hiz2_engeli(hiz2, bas, son, olay["emin"]):
            olaylar.append(olay)
    return olaylar
