"""Kare özelliklerinden ek sinyaller: ekran tipi, ilerleme çubuğu, 2x hız, beğeni (saf fonksiyonlar)."""
import numpy as np

from reels_bol import ALT_BANT

# Alt bant şablonları, her ekran tipinin gözle seçilmiş bir kayıt aralığındaki karelerin ortancasından kurulur.
# Aralıklar kayda özgüdür: {tip: (kayit, baslangic_sn, bitis_sn)}; reels_hazirla.py bir CSV'den okur.
# Tipler: reels_sekmesi (altta gezinme çubuğu), kesfet_izgara (Keşfet ızgarası), reels_tekil ("Yorum Ekle..."
# çubuğu), yorumlar (yorum paneli açık).
EKRAN_TIPLERI = ("reels_sekmesi", "kesfet_izgara", "reels_tekil", "yorumlar")
TIP_ESIGI = 8.0          # en yakın şablona ortalama fark bundan büyükse "diger"
CUBUK_SIRASI = {"reels_tekil": (0, 2, 1), "reels_sekmesi": (1, 0, 2)}
HIZ2_ESIGI = 0.4


def alt_bant(kucuk: np.ndarray) -> np.ndarray:
    return kucuk[..., ALT_BANT[0]:ALT_BANT[1], :].astype(np.float32)


def sablon_kur(kucukler: dict, araliklar: dict, fps: int = 15) -> dict:
    """{kayit: kucuk dizisi}, {tip: (kayit, t0, t1)} -> {tip: alt bant şablonu (ortanca)}."""
    return {tip: np.median(alt_bant(kucukler[kayit][int(t0 * fps):int(t1 * fps)]), axis=0)
            for tip, (kayit, t0, t1) in araliklar.items() if kayit in kucukler}


def ekran_tipleri(kucuk: np.ndarray, sablonlar: dict) -> np.ndarray:
    """Kare başına en yakın şablonun adı; hiçbirine yakın değilse "diger"."""
    adlar = list(sablonlar)
    bant = alt_bant(kucuk)
    uzaklik = np.stack([np.abs(bant - sablonlar[a]).mean(axis=(1, 2)) for a in adlar], axis=1)
    tip = np.array(adlar, dtype=object)[uzaklik.argmin(axis=1)]
    return np.where(uzaklik.min(axis=1) > TIP_ESIGI, "diger", tip)


def cubuk_orani(profil: np.ndarray) -> float:
    """İlerleme çubuğu satırından dolu oran (0..1); çubuk yoksa nan.

    Çubuk: soldan açık gri dolu kısım (~165) ve sağda tekdüze koyu iz (~52)."""
    p = profil.astype(np.float32)
    dolu = p >= 120
    if dolu.all():  # baştan sona açık gri satır içerikten de gelebilir; tam dolu çubuk sayılmaz
        return float("nan")
    b = int(np.argmin(dolu))
    sol, sag = p[:max(b - 1, 0)], p[b + 2:]
    if len(sag) < 3 and len(sol) < 3:
        return float("nan")
    sol_iyi = len(sol) == 0 or (sol.min() >= 110 and 140 <= np.median(sol) <= 200 and
                                np.mean(np.abs(sol - np.median(sol)) < 12) >= 0.95)
    sag_iyi = len(sag) == 0 or (30 <= np.median(sag) <= 75 and
                                np.mean(np.abs(sag - np.median(sag)) < 10) >= 0.97)
    return b / len(p) if sol_iyi and sag_iyi else float("nan")


def kare_cubuk_orani(cubuk: np.ndarray, tip: str) -> float:
    """Bir karenin üç olası çubuk satırından, ekran tipine göre ilk geçerli oran."""
    for satir in CUBUK_SIRASI.get(tip, (0, 1, 2)):
        oran = cubuk_orani(cubuk[satir])
        if not np.isnan(oran):
            return oran
    return float("nan")


def parcalara_bol(oran: np.ndarray, dusus: float = 0.3) -> list[np.ndarray]:
    """Geçerli oran dizinlerini, oran büyük düştüğünde (başa sarma) parçalara böler."""
    gecerli = np.flatnonzero(~np.isnan(oran))
    if not len(gecerli):
        return []
    kesik = np.flatnonzero(np.diff(oran[gecerli]) < -dusus) + 1
    return np.split(gecerli, kesik)


def dongu_sayisi(oran: np.ndarray) -> int:
    """Sondan (>0.7) başa (<0.3) dönüş sayısı."""
    g = oran[~np.isnan(oran)]
    return int(np.sum((g[:-1] > 0.7) & (g[1:] < 0.3)))


def video_suresi(oran: np.ndarray, etkin_zaman: np.ndarray, en_az_sure: float = 1.5) -> float:
    """Oranın etkin zamana (1x=1, 2x=2 sayılır) göre eğiminden video uzunluğu (sn); yoksa nan."""
    egimler, agirlik = [], []
    for parca in parcalara_bol(oran):
        t, o = etkin_zaman[parca], oran[parca]
        if len(parca) < 8 or t[-1] - t[0] < en_az_sure or o[-1] - o[0] < 0.03:
            continue
        egim, kesisim = np.polyfit(t, o, 1)
        artik = o - (egim * t + kesisim)
        if egim > 0 and np.sqrt(np.mean(artik ** 2)) < 0.03:
            egimler.append(egim)
            agirlik.append(t[-1] - t[0])
    return float(1 / np.average(egimler, weights=agirlik)) if egimler else float("nan")


def etkin_zaman(hiz2: np.ndarray, fps: int = 15) -> np.ndarray:
    """2x basılı karelerde iki kat ilerleyen birikimli içerik zamanı (sn)."""
    return np.cumsum(np.where(hiz2, 2.0, 1.0)) / fps


def begeni_bul(kalp: np.ndarray, en_az: int = 4, oynama: int = 2) -> int:
    """Kalp lekesinin aynı yerde (y farkı en çok `oynama` px) en az `en_az` ardışık karede durduğu
    ilk kare; yoksa -1. Video içindeki kırmızı nesneler hareket eder; beğeni kalbi sabit durur."""
    for i in range(len(kalp) - en_az + 1):
        pencere = kalp[i:i + en_az]
        if (pencere[:, 0] > 0).all() and np.ptp(pencere[:, 1]) <= oynama:
            return i
    return -1


def yuvarla(x: float, basamak: int = 2):
    """nan -> '' (CSV'de boş), değilse yuvarlanmış sayı."""
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), basamak)


def cubuk_sinyalleri(oran: np.ndarray, hiz2: np.ndarray, fps: int = 15, atla: int = 8) -> dict:
    """İzlenen aralıktaki ilerleme çubuğundan video uzunluğu, izlenen oran ve döngü sayısı.

    Oturmadan sonraki ilk `atla` kare (~0,5 sn) çubuk önceki durumu gösterebildiği için
    döngü ve ilk oran hesabına katılmaz."""
    gecerli = ~np.isnan(oran)
    sonra = oran[atla:] if len(oran) > atla + 3 else oran
    sonra_gecerli = sonra[~np.isnan(sonra)]
    if gecerli.sum() < 3:
        return {"cubuk_oran": round(float(gecerli.mean()), 2) if len(oran) else 0.0, "video_suresi_sn": "",
                "izlenen_icerik_sn": "", "izlenen_oran": "", "dongu_sayisi": "", "ilk_oran": "", "son_oran": ""}
    zaman = etkin_zaman(hiz2, fps)
    sure = video_suresi(oran, zaman)
    icerik = float(zaman[-1]) if len(zaman) else 0.0
    return {"cubuk_oran": round(float(gecerli.mean()), 2), "video_suresi_sn": yuvarla(sure, 1),
            "izlenen_icerik_sn": round(icerik, 2), "izlenen_oran": yuvarla(icerik / sure if sure else np.nan),
            "dongu_sayisi": dongu_sayisi(sonra),
            "ilk_oran": yuvarla(sonra_gecerli[0], 3) if len(sonra_gecerli) else "",
            "son_oran": yuvarla(oran[gecerli][-1], 3)}


def bolum_sinyalleri(bolum: dict, tipler: np.ndarray, oran: np.ndarray, hiz2: np.ndarray,
                     kalp: np.ndarray, fps: int = 15) -> dict:
    """Bir bölümün izleme aralığındaki (oturma..bitis) sinyaller."""
    a, b = bolum["oturma"], bolum["bitis"]
    begeni = begeni_bul(kalp[a:b])
    arayuz_kare = int((~hiz2[a:b]).sum())  # 2x basılıyken ikonlar gizli, beğeni görülemez
    return {"izleme_sn": round((b - a) / fps, 2),
            "hiz2_sn": round(hiz2[a:b].sum() / fps, 2),
            "yorum_acik_sn": round(float(np.sum(tipler[a:b] == "yorumlar")) / fps, 2),
            "diger_ekran_sn": round(float(np.sum(tipler[a:b] == "diger")) / fps, 2),
            "begeni": 1 if begeni >= 0 else (0 if arayuz_kare >= 5 else ""), "begeni_ani_sn": round(begeni / fps, 2) if begeni >= 0 else ""} \
        | cubuk_sinyalleri(oran[a:b], hiz2[a:b], fps)
