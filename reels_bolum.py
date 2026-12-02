"""Kaydırma olayları ve ekran tiplerinden bölümleri (Reels / Reels dışı) kurar (saf fonksiyonlar)."""
import numpy as np

ANA_TIPLER = ("reels_sekmesi", "reels_tekil", "kesfet_izgara")
REELS_TIPLERI = ("reels_sekmesi", "reels_tekil")
EN_AZ_KOSU = 8          # ekran tipi değişimi sayılması için en az kare
DEGISIM_PAYI = 3        # ekran değişimi bir kaydırmanın başına/oturmasına bu kadar yakınsa ayrı sınır açılmaz


def ana_tip_dizisi(tipler: np.ndarray, en_az: int = EN_AZ_KOSU) -> np.ndarray:
    """Yorum/diğer karelerini ve kısa koşuları önceki ana tiple doldurur (katman açılması bölmez)."""
    sonuc = np.empty(len(tipler), dtype=object)
    gecerli, aday, aday_uzunluk = None, None, 0
    for i, t in enumerate(tipler):
        if t in ANA_TIPLER:
            aday_uzunluk = aday_uzunluk + 1 if t == aday else 1
            aday = t
            if gecerli is None or aday_uzunluk >= en_az:
                gecerli = t
        sonuc[i] = gecerli
    ilk = next((t for t in sonuc if t is not None), "diger")
    return np.array([t if t is not None else ilk for t in sonuc], dtype=object)


def geri_al_kosu_basi(ana: np.ndarray, en_az: int = EN_AZ_KOSU) -> list[int]:
    """Ana tipin değiştiği kareler (yeni tip en_az kare sürdükten sonra kesinleşir; başına geri alınır)."""
    degisim = np.flatnonzero(ana[1:] != ana[:-1]) + 1
    return [max(int(d) - en_az + 1, 0) for d in degisim]


def olaylari_suz(olaylar: list[dict], ana: np.ndarray) -> list[dict]:
    """Reels ekranı dışında (Keşfet ızgarası) olan kaydırmaları atar; yalnız tam kaydırmalar kalır."""
    son = len(ana) - 1
    return [o for o in olaylar if o["tur"] in ("ileri", "geri")
            and ana[max(o["bas"], 0)] in REELS_TIPLERI and ana[min(o["son"] + 1, son)] in REELS_TIPLERI]


def sinirlar(olaylar: list[dict], ana: np.ndarray) -> list[dict]:
    """Kaydırma sınırları + yakınında kaydırma olmayan ekran değişimi sınırları, sıralı."""
    kaydirma = [{"bas": max(o["bas"], 0), "oturma": o["son"] + 1, "tur": o["tur"], "emin": o["emin"]}
                for o in olaylar]
    degisim = [{"bas": d, "oturma": d, "tur": "ekran_degisimi", "emin": True}
               for d in geri_al_kosu_basi(ana)
               if all(min(abs(d - k["bas"]), abs(d - k["oturma"])) > DEGISIM_PAYI for k in kaydirma)]
    return sorted(kaydirma + degisim, key=lambda s: s["bas"])


def bolumleri_kur(sinir_listesi: list[dict], kare_sayisi: int) -> list[dict]:
    """Sınırlardan, kaydı boşluksuz örten bölümler: [baslangic, bitis) ve oturma karesi."""
    bolumler = []
    girisler = [{"bas": 0, "oturma": 0, "tur": "kayit_basi", "emin": True}] + sinir_listesi
    for i, giris in enumerate(girisler):
        bitis = girisler[i + 1]["bas"] if i + 1 < len(girisler) else kare_sayisi
        if bitis <= giris["bas"]:
            continue
        bolumler.append({"bas": giris["bas"], "oturma": min(giris["oturma"], bitis), "bitis": bitis,
                         "sinir_turu": giris["tur"], "sinir_emin": giris["emin"]})
    return bolumler


def bolum_turu(ana: np.ndarray, bolum: dict) -> str:
    """Bölümdeki karelerin çoğunluk ana tipi."""
    parca = ana[bolum["oturma"]:bolum["bitis"]] if bolum["bitis"] > bolum["oturma"] else ana[bolum["bas"]:bolum["bitis"]]
    adlar, sayilar = np.unique(parca.astype(str), return_counts=True)
    return str(adlar[sayilar.argmax()])


def benzer_onceki(kucuk: np.ndarray, bolumler: list[dict], k: int, geriye: int = 4,
                  esik: float = 13.0, en_az_parlaklik: float = 35.0) -> int:
    """k. bölümün başındaki kare, önceki birkaç bölümden birinin karelerine çok benziyorsa onun sırası; yoksa -1.

    Geri kaydırma ya da aynı Reels'e yeniden gelme durumunu yakalar (arayüz ve içerik aynı).
    Çok karanlık karelerde (siyah ekranlar birbirine benzer) karar verilmez."""
    b = bolumler[k]
    ornek_no = min(b["oturma"] + 5, b["bitis"] - 1)
    ornek = kucuk[ornek_no, 9:179].astype(np.float32)
    if ornek.mean() < en_az_parlaklik:
        return -1
    for j in range(k - 2, max(k - 2 - geriye, -1), -1):
        onceki = bolumler[j]
        aday = kucuk[onceki["oturma"]:onceki["bitis"]:3, 9:179].astype(np.float32)
        if len(aday) and np.abs(aday - ornek).mean(axis=(1, 2)).min() < esik:
            return j
    return -1


def yazi_ortusmesi(yazi: np.ndarray, a: int, b: int) -> float:
    """İki karenin arayüz yazı maskelerinin kesişim/birleşim oranı (paketli bit dizileri)."""
    ma, mb = np.unpackbits(yazi[a]).astype(bool), np.unpackbits(yazi[b]).astype(bool)
    birlesim = (ma | mb).sum()
    return float((ma & mb).sum() / birlesim) if birlesim else 1.0


def yarimlari_dogrula(olaylar: list[dict], yazi: np.ndarray, esik: float = 0.4) -> list[dict]:
    """Yarım görünen kaydırmalardan, öncesi ve sonrasında arayüz yazısı (hesap adı, sayılar)
    değişenleri belirsiz tam kaydırmaya çevirir (koyu karelerde kayma toplamı eksik ölçülür)."""
    son = len(yazi) - 1
    return [o | {"tur": "ileri", "emin": False}
            if o["tur"] == "yarim" and yazi_ortusmesi(yazi, max(o["bas"] - 1, 0), min(o["son"] + 3, son)) < esik
            else o for o in olaylar]
