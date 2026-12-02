"""Ekran kayıtlarının proxy'lerinden Reels tablosu, kareler ve kontrol sayfası üretir.

Kullanım (önce proxy ve özellikler hazır olmalı, bkz. veri/kisisel/OKU.md):
    python reels_hazirla.py            # proxy/ içindeki bütün kayıtlar: tablo + kareler + kontrol.html
    python reels_hazirla.py --karesiz  # yalnız tablo + kontrol.html (kareler varsa)
    python reels_hazirla.py --kayit <ad1> <ad2>   # yalnız bu kayıtlar (ad = proxy dosya adı, uzantısız)

Girdi: veri/kisisel/proxy/<kayit>.mp4, veri/kisisel/ara/<kayit>_ozellik.npz,
       veri/kisisel/sablon_araliklari.csv (tip,kayit,baslangic_sn,bitis_sn: her ekran tipi için gözle seçilmiş,
       yalnız o tipin göründüğü bir aralık; tipler reels_sinyal.EKRAN_TIPLERI),
       veri/kisisel/duzeltmeler.csv (isteğe bağlı; gözle denetimde bulunan sınır düzeltmeleri:
       kayit,zaman_sn,islem,oturma_kare,aciklama; islem = sinir_sil / sinir_ekle)
Çıktı: veri/kisisel/reels.csv, veri/kisisel/kareler/<klasor>/*.jpg, veri/kisisel/kontrol.html
Kayıt adı "screen-YYYYMMDD-HHMMSS" biçimindeyse (ekran kaydedicinin adlandırması; saat kaydın bitişi) `saat` sütunu
doldurulur ve kareler <YYYYMMDD> klasörüne yazılır; başka adlarda `saat` boş kalır, klasör kaydın adıdır.
"""
import argparse
import csv
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

from reels_bol import kayma_dizisi, kaydirma_olaylari
from reels_bolum import (ana_tip_dizisi, benzer_onceki, bolum_turu, bolumleri_kur, olaylari_suz,
                         sinirlar, yarimlari_dogrula)
from reels_kontrol import html_yaz
from reels_ozellik import GENISLIK, YUKSEKLIK, sure_sn
from reels_sinyal import (EKRAN_TIPLERI, HIZ2_ESIGI, bolum_sinyalleri, ekran_tipleri, kare_cubuk_orani,
                          sablon_kur)

KOK = Path(__file__).parent / "veri" / "kisisel"
FPS = 15
ILK_SAHNE = (0.3, 1.0, 2.0)
SEYREK_ARALIK = 5.0
ALANLAR = ["kayit", "sira", "bolum_turu", "ekran_tipi", "saat", "baslangic_sn", "oturma_sn", "bitis_sn",
           "sure_sn", "izleme_sn", "sinir_turu", "sinir_emin", "kesik", "ayni_reels_sira", "hiz2_sn",
           "yorum_acik_sn", "diger_ekran_sn", "begeni", "begeni_ani_sn", "cubuk_oran", "video_suresi_sn",
           "izlenen_icerik_sn", "izlenen_oran", "dongu_sayisi", "ilk_oran", "son_oran", "yarim_kaydirma",
           "notlar", "kareler"]


def kayit_baslangici(kayit: str, sure: float) -> datetime | None:
    """Dosya adındaki saat kaydın bitişidir (ekrandaki saatle denetlendi); başlangıç = bitiş - süre.
    Ad "screen-YYYYMMDD-HHMMSS" biçiminde değilse None."""
    try:
        return datetime.strptime(kayit, "screen-%Y%m%d-%H%M%S") - timedelta(seconds=sure)
    except ValueError:
        return None


def kare_klasoru(kayit: str) -> str:
    """Karelerin alt klasörü: "screen-YYYYMMDD-HHMMSS" -> "YYYYMMDD", başka adlarda adın kendisi."""
    parca = kayit.split("-")
    return parca[1] if len(parca) == 3 and parca[0] == "screen" and parca[1].isdigit() else kayit


def kayitlari_bul(proxy_klasoru: Path) -> tuple[str, ...]:
    """proxy/ içindeki .mp4 adları (uzantısız), ada göre sıralı (sıra deneyde zaman sırası sayılır)."""
    return tuple(sorted(p.stem for p in proxy_klasoru.glob("*.mp4")))


def araliklari_oku(yol: Path) -> dict:
    """sablon_araliklari.csv -> {tip: (kayit, baslangic_sn, bitis_sn)}."""
    if not yol.exists():
        raise SystemExit(f"{yol} yok: her ekran tipi için tip,kayit,baslangic_sn,bitis_sn satırı yazın "
                         f"(tipler: {', '.join(EKRAN_TIPLERI)}); bkz. reels_hazirla.py başı")
    with yol.open(encoding="utf-8") as f:
        return {s["tip"]: (s["kayit"], float(s["baslangic_sn"]), float(s["bitis_sn"])) for s in csv.DictReader(f)}


def kayma_yukle(kayit: str, kucuk: np.ndarray) -> np.ndarray:
    """Kayma ölçümlerini önbellekten okur, yoksa hesaplayıp yazar."""
    yol = KOK / "ara" / f"{kayit}_kayma.npy"
    if yol.exists():
        return np.load(yol)
    olcum = kayma_dizisi(kucuk)
    np.save(yol, olcum)
    return olcum


def duzeltmeler_oku(yol: Path) -> list[dict]:
    if not yol.exists():
        return []
    with yol.open(encoding="utf-8") as f:
        return [s for s in csv.DictReader(f) if s.get("kayit")]


def duzeltme_uygula(sinir_listesi: list[dict], duzeltmeler: list[dict], kayit: str) -> list[dict]:
    """Elle düzeltmeler: sinir_sil (zamana 0,5 sn içindeki sınır), sinir_ekle (o anda yeni sınır)."""
    sonuc = list(sinir_listesi)
    for d in (d for d in duzeltmeler if d["kayit"] == kayit):
        kare = int(round(float(d["zaman_sn"]) * FPS))
        if d["islem"] == "sinir_sil":
            sonuc = [s for s in sonuc if abs(s["bas"] - kare) > FPS // 2]
        elif d["islem"] == "sinir_ekle":
            sonuc.append({"bas": kare, "oturma": kare + int(d.get("oturma_kare") or 0), "tur": "elle",
                          "emin": True})
    return sorted(sonuc, key=lambda s: s["bas"])


def kare_plani(bolum: dict) -> list[tuple[str, int]]:
    """Bölümden alınacak kareler: ilk sahne (0,3/1/2 sn), 5 sn'de bir seyrek kareler, son kare."""
    a, b = bolum["oturma"], bolum["bitis"]
    plan = [(f"a{t:g}", a + int(round(t * FPS))) for t in ILK_SAHNE if a + int(round(t * FPS)) < b]
    if not plan:
        plan = [("a0.3", min(a + int(round(0.3 * FPS)), b - 1))]
    t = SEYREK_ARALIK
    while a + int(round(t * FPS)) < b - 1:
        plan.append((f"s{t:g}", a + int(round(t * FPS))))
        t += SEYREK_ARALIK
    plan.append(("son", max(b - 2, bolum["bas"])))
    return plan


def kareleri_yaz(proxy: Path, istek: dict, klasor: Path) -> None:
    """Proxy'yi bir kez sırayla çözer, istenen kare numaralarını JPEG olarak yazar."""
    klasor.mkdir(parents=True, exist_ok=True)
    komut = ["nice", "-n", "15", "ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
             "-hwaccel", "videotoolbox", "-i", str(proxy), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    boyut = GENISLIK * YUKSEKLIK * 3
    son_istek = max(istek)
    with subprocess.Popen(komut, stdout=subprocess.PIPE) as surec:
        for no in range(son_istek + 1):
            tampon = surec.stdout.read(boyut)
            if len(tampon) < boyut:
                break
            for ad in istek.get(no, ()):
                Image.frombuffer("RGB", (GENISLIK, YUKSEKLIK), tampon).save(klasor / ad, quality=85)
        surec.kill()


def kayit_sinyalleri(kayit: str, ozellik, sablonlar: dict) -> dict:
    """Kare başına tip, ana tip, 2x, çubuk oranı ve kaydırma olayları."""
    tipler = ekran_tipleri(ozellik["kucuk"], sablonlar)
    hiz2 = ozellik["ipucu"].max(axis=1) > HIZ2_ESIGI
    oran = np.array([kare_cubuk_orani(c, t) for c, t in zip(ozellik["cubuk"], tipler)])
    olaylar = yarimlari_dogrula(kaydirma_olaylari(kayma_yukle(kayit, ozellik["kucuk"]), hiz2), ozellik["yazi"])
    return {"tipler": tipler, "ana": ana_tip_dizisi(tipler), "hiz2": hiz2, "oran": oran, "olaylar": olaylar}


def notlar(bolum: dict, ayni: int, sinir_emin: bool) -> str:
    parca = []
    if not sinir_emin:
        parca.append("sinir_belirsiz")
    if bolum["sinir_turu"] == "geri" and ayni < 0:
        parca.append("geri_dogrulanmadi")
    if bolum["sinir_turu"] == "elle":
        parca.append("elle_eklendi")
    return ";".join(parca)


def bolum_satiri(kayit: str, sira: int, bolum: dict, ctx: dict) -> dict:
    """Bir bölümün CSV satırı (kareler sütunu sonra doldurulur)."""
    s = ctx["sinyal"]
    yarim = sum(1 for o in ctx["yarimlar"] if bolum["bas"] <= o["bas"] < bolum["bitis"])
    ayni = ctx["ayni"]
    tur = bolum_turu(s["ana"], bolum)
    kesik = "kayit_basi" if bolum["bas"] == 0 else "kayit_sonu" if bolum["bitis"] >= ctx["n"] else ""
    saat = "" if ctx["baslangic"] is None else \
        (ctx["baslangic"] + timedelta(seconds=bolum["oturma"] / FPS)).strftime("%H:%M:%S")
    return {"kayit": kayit, "sira": sira, "bolum_turu": "reels" if tur.startswith("reels") else tur,
            "ekran_tipi": tur, "saat": saat,
            "baslangic_sn": round(bolum["bas"] / FPS, 2), "oturma_sn": round(bolum["oturma"] / FPS, 2),
            "bitis_sn": round(bolum["bitis"] / FPS, 2), "sure_sn": round((bolum["bitis"] - bolum["bas"]) / FPS, 2),
            "sinir_turu": bolum["sinir_turu"], "sinir_emin": int(bolum["sinir_emin"]), "kesik": kesik,
            "ayni_reels_sira": ayni + 1 if ayni >= 0 else "", "yarim_kaydirma": yarim,
            "notlar": notlar(bolum, ayni, bolum["sinir_emin"])} \
        | bolum_sinyalleri(bolum, s["tipler"], s["oran"], s["hiz2"], ctx["kalp"], FPS)


def kayit_isle(kayit: str, ozellik, sablonlar: dict, duzeltmeler: list[dict]) -> tuple[list[dict], dict]:
    """Bir kaydın satırları ve kare istekleri {kare_no: [dosya adı]}."""
    s = kayit_sinyalleri(kayit, ozellik, sablonlar)
    n = len(s["tipler"])
    sinir = duzeltme_uygula(sinirlar(olaylari_suz(s["olaylar"], s["ana"]), s["ana"]), duzeltmeler, kayit)
    bolumler = bolumleri_kur(sinir, n)
    ctx = {"sinyal": s, "n": n, "kalp": ozellik["kalp"],
           "yarimlar": [o for o in s["olaylar"] if o["tur"] == "yarim"],
           "baslangic": kayit_baslangici(kayit, sure_sn(KOK / "proxy" / f"{kayit}.mp4"))}
    gun = kare_klasoru(kayit)
    satirlar, istek = [], {}
    for k, bolum in enumerate(bolumler):
        ctx["ayni"] = benzer_onceki(ozellik["kucuk"], bolumler, k) if k >= 2 else -1
        satir = bolum_satiri(kayit, k + 1, bolum, ctx)
        adlar = [(f"{k + 1:03d}_{etiket}.jpg", no) for etiket, no in kare_plani(bolum)]
        for ad, no in adlar:
            istek.setdefault(min(no, n - 1), []).append(ad)
        satirlar.append(satir | {"kareler": ";".join(f"kareler/{gun}/{ad}" for ad, _ in adlar)})
    return satirlar, istek


def csv_yaz(satirlar: list[dict], yol: Path) -> None:
    with yol.open("w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=ALANLAR)
        yazici.writeheader()
        yazici.writerows(satirlar)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--karesiz", action="store_true", help="JPEG kareleri yeniden yazma")
    ap.add_argument("--kayit", nargs="+", help="işlenecek kayıtlar (varsayılan: proxy/ içindeki hepsi)")
    args = ap.parse_args()
    kayitlar = tuple(args.kayit) if args.kayit else kayitlari_bul(KOK / "proxy")
    if not kayitlar:
        raise SystemExit(f"kayıt yok: {KOK / 'proxy'} içinde .mp4 bulunamadı (bkz. veri/kisisel/OKU.md)")
    ozellikler = {k: np.load(KOK / "ara" / f"{k}_ozellik.npz") for k in kayitlar}
    sablonlar = sablon_kur({k: o["kucuk"] for k, o in ozellikler.items()},
                           araliklari_oku(KOK / "sablon_araliklari.csv"), FPS)
    duzeltmeler = duzeltmeler_oku(KOK / "duzeltmeler.csv")
    tum = []
    for kayit in kayitlar:
        satirlar, istek = kayit_isle(kayit, ozellikler[kayit], sablonlar, duzeltmeler)
        if not args.karesiz:
            kareleri_yaz(KOK / "proxy" / f"{kayit}.mp4", istek, KOK / "kareler" / kare_klasoru(kayit))
        tum.extend(satirlar)
    csv_yaz(tum, KOK / "reels.csv")
    html_yaz(tum, KOK / "kontrol.html")
    print(f"{len(tum)} bölüm yazıldı: {KOK / 'reels.csv'}")


if __name__ == "__main__":
    main()
