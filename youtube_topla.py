"""Bir YouTube kanalının videolarını, thumbnail'larını ve izlenmelerini toplar.

Kullanım:
    .venv/bin/python youtube_topla.py @veritasium
    .venv/bin/python youtube_topla.py @kanal --tarih --baslangic 2020-11-03
    .venv/bin/python youtube_topla.py @kanal1 @kanal2 --adet 300 --tarih

Çıktı: veri/youtube/<kanal>/
    kanal.json        kanal adı, kimliği, abone sayısı, toplama zamanı
    videolar.csv      sira (0 = en yeni), id, baslik, izlenme, sure_sn, yukleme_tarihi, thumbnail
    thumbs/<id>.jpg
    ayrinti.jsonl     --tarih önbelleği (her video açılınca hemen yazılır; yeniden çalıştırınca atlanır)

Shorts ve canlı yayınlar alınmaz (yalnız "Videolar" sekmesi).
Hızlı liste izlenmeyi yuvarlak verir ve tarih vermez; --tarih her videoyu ayrı açar
(tam izlenme + yükleme tarihi). --baslangic verilirse o tarihten eskiye inince durur.
Başlıklar ayrı bir hızlı geçişle --dil dilinde alınır (varsayılan tr). Sayılar hep
dilsiz geçişten gelir: yt-dlp Türkçe sayfada "350 B" (bin) izlenmeyi milyar okuyor.

Engellenmemek için (giriş yapılmıyor; risk hesap değil, IP'nin geçici kısıtlanması):
- Video sayfaları tek tek, aralarında rastgele 3-7 sn; her 40 videoda 1-2 dk mola.
- Liste sayfaları arasında 1,5 sn.
- "Bot musun" / 429 gelirse 15 dk bekleyip bir kez dener; yine gelirse durur.
  İnenler kayıtlı kalır, aynı komutla sonra devam edilir.
"""
import argparse
import csv
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yt_dlp

KOK = Path(__file__).parent / "veri" / "youtube"
ALANLAR = ["sira", "id", "baslik", "izlenme", "sure_sn", "yukleme_tarihi", "thumbnail"]
THUMB_ADAYLARI = ("hq720.jpg", "mqdefault.jpg")  # ikisi de 16:9, siyah bant yok
SAYFA_ARASI = 1.5            # liste sayfaları arası (sn)
VIDEO_ARASI = (3.0, 7.0)     # video sayfaları arası rastgele (sn)
MOLA_HER = 40                # kaç videoda bir uzun mola
MOLA = (60.0, 120.0)         # uzun mola (sn)
THUMB_ARASI = (0.3, 0.8)     # thumbnail (CDN) arası (sn)
ENGEL_BEKLE = 15 * 60        # engel gelince bekleme (sn)
ESKI_ARDISIK = 3             # başlangıç tarihinden eski kaç video üst üste gelince dur
ENGEL_IZLERI = ("not a bot", "429", "too many requests")  # "confirm your age" engel değil
KALICI_IZLER = ("confirm your age", "private video", "video unavailable", "members-only")


class Engellendi(Exception):
    """YouTube istekleri kısıtladı; şimdilik durmak gerekiyor."""


def kanal_url(girdi: str) -> str:
    """@isim, kanal linki ya da düz isimden kanalın Videolar sekmesi linkini üretir."""
    girdi = girdi.strip().rstrip("/")
    if girdi.startswith("http"):
        taban = re.sub(r"/(videos|shorts|streams|featured|playlists)$", "", girdi)
        return f"{taban}/videos"
    isim = girdi if girdi.startswith("@") else f"@{girdi}"
    return f"https://www.youtube.com/{isim}/videos"


def klasor_adi(kanal: dict) -> str:
    """Kanal için dosya sistemine uygun klasör adı."""
    ham = kanal.get("uploader_id") or kanal.get("channel_id") or kanal.get("channel") or "kanal"
    return re.sub(r"[^\w.-]", "_", ham.lstrip("@"))


def tarih_bicimle(yyyymmdd: str) -> str:
    """YYYYMMDD -> YYYY-MM-DD; geçersizse boş."""
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:]}" if len(yyyymmdd or "") == 8 else ""


def video_satiri(sira: int, kayit: dict) -> dict:
    """yt-dlp kaydından CSV satırı."""
    return {
        "sira": sira,
        "id": kayit["id"],
        "baslik": kayit.get("title") or "",
        "izlenme": kayit.get("view_count") if kayit.get("view_count") is not None else "",
        "sure_sn": kayit.get("duration") if kayit.get("duration") is not None else "",
        "yukleme_tarihi": tarih_bicimle(kayit.get("upload_date") or ""),
        "thumbnail": f"thumbs/{kayit['id']}.jpg",
    }


def engel_mi(mesaj: str) -> bool:
    return any(iz in mesaj.lower() for iz in ENGEL_IZLERI)


def eskiye_ulasti(tarihler: list, baslangic: str, ardisik: int = ESKI_ARDISIK) -> bool:
    """Son `ardisik` videonun hepsi başlangıçtan eskiyse True (YYYYMMDD karşılaştırması).

    Liste en yeniden eskiye sıralı; tek tük sıra kayması yüzünden ilk eskide durmuyoruz.
    """
    son = tarihler[-ardisik:]
    return bool(baslangic) and len(son) == ardisik and all(t and t < baslangic for t in son)


def basliklari_degistir(kayitlar: list, baslik_listesi: dict) -> list:
    """Kayıtların başlığını id eşleşmesiyle diğer listedeki başlıkla değiştirir (yeni liste)."""
    basliklar = {e["id"]: e.get("title") for e in baslik_listesi.get("entries") or [] if e and e.get("id")}
    return [{**k, "title": basliklar.get(k["id"]) or k.get("title")} for k in kayitlar]


def kanali_listele(url: str, adet: int, dil: str = "") -> dict:
    """Hızlı liste: kanal bilgisi + en yeni `adet` video (0 = hepsi). İzlenme yuvarlak, tarih yok.

    dil verilirse yalnız başlıklar için kullan; o dilde sayılar yanlış ayrıştırılabilir.
    """
    ayar = {"extract_flat": "in_playlist", "quiet": True, "no_warnings": True,
            "sleep_interval_requests": SAYFA_ARASI, "extractor_retries": 3}
    ayar = {**ayar, "playlistend": adet} if adet else ayar
    ayar = {**ayar, "extractor_args": {"youtube": {"lang": [dil]}}} if dil else ayar
    with yt_dlp.YoutubeDL(ayar) as ydl:
        return ydl.extract_info(url, download=False)


def video_ayrintisi(video_id: str) -> dict:
    """Tek videoyu açar: tam izlenme, yükleme tarihi, süre. Engel gelirse Engellendi fırlatır."""
    ayar = {"quiet": True, "no_warnings": True, "skip_download": True, "extractor_retries": 2}
    try:
        with yt_dlp.YoutubeDL(ayar) as ydl:
            bilgi = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
        return {"id": video_id, **{k: bilgi.get(k) for k in ("view_count", "upload_date", "duration")}}
    except yt_dlp.utils.DownloadError as e:
        if engel_mi(str(e)):
            raise Engellendi(str(e)) from e
        if any(iz in str(e).lower() for iz in KALICI_IZLER):
            return {"id": video_id, "atla": str(e)[:200]}  # tekrar denenmez
        return {"id": video_id, "hata": str(e)[:200]}


def onbellek_oku(yol: Path) -> dict:
    if not yol.exists():
        return {}
    satirlar = (json.loads(s) for s in yol.read_text(encoding="utf-8").splitlines() if s.strip())
    return {a["id"]: a for a in satirlar}


def bekle(aralik: tuple) -> None:
    time.sleep(random.uniform(*aralik))


def ayrinti_al_engelli(video_id: str) -> dict:
    """Engel gelirse bir kez uzun bekleyip tekrar dener; yine gelirse Engellendi."""
    try:
        return video_ayrintisi(video_id)
    except Engellendi:
        print(f"  YouTube kısıtladı, {ENGEL_BEKLE // 60} dk bekleniyor...", flush=True)
        time.sleep(ENGEL_BEKLE)
        return video_ayrintisi(video_id)


def ayrintilari_topla(kayitlar: list, onbellek_yolu: Path, baslangic: str) -> dict:
    """Videoları sırayla açar, her sonucu hemen önbelleğe yazar. id -> ayrıntı döner."""
    onbellek = onbellek_oku(onbellek_yolu)
    tarihler, yeni = [], 0
    with open(onbellek_yolu, "a", encoding="utf-8") as f:
        for i, k in enumerate(kayitlar):
            if k["id"] not in onbellek or "hata" in onbellek[k["id"]]:
                if yeni and yeni % MOLA_HER == 0:
                    print(f"  {yeni} video açıldı, mola...", flush=True)
                    bekle(MOLA)
                elif yeni:
                    bekle(VIDEO_ARASI)
                ayrinti = ayrinti_al_engelli(k["id"])
                f.write(json.dumps(ayrinti, ensure_ascii=False) + "\n")
                f.flush()
                onbellek = {**onbellek, k["id"]: ayrinti}
                yeni += 1
                if yeni % 10 == 0:
                    print(f"  {i + 1}/{len(kayitlar)} ({ayrinti.get('upload_date')})", flush=True)
            tarihler.append(onbellek[k["id"]].get("upload_date") or "")
            if eskiye_ulasti(tarihler, baslangic):
                print(f"  {tarih_bicimle(baslangic)} öncesine inildi, durdu ({i + 1}. video).")
                break
    return onbellek


def thumbnail_indir(video_id: str, hedef: Path) -> bool:
    """Thumbnail'ı indirir; varsa atlar. Başarılıysa True."""
    if hedef.exists() and hedef.stat().st_size > 0:
        return True
    for ad in THUMB_ADAYLARI:
        try:
            with urllib.request.urlopen(f"https://i.ytimg.com/vi/{video_id}/{ad}", timeout=20) as yanit:
                hedef.write_bytes(yanit.read())
            bekle(THUMB_ARASI)
            return True
        except urllib.error.HTTPError:
            continue
    return False


def kanal_topla(girdi: str, adet: int, tarih: bool, dil: str = "tr", baslangic: str = "",
                kok: Path = KOK) -> Path:
    url = kanal_url(girdi)
    liste = kanali_listele(url, adet)
    kayitlar = [e for e in liste.get("entries") or [] if e and e.get("id")]
    klasor = kok / klasor_adi(liste)
    (klasor / "thumbs").mkdir(parents=True, exist_ok=True)
    print(f"{liste.get('channel')}: listede {len(kayitlar)} video, abone {liste.get('channel_follower_count')}",
          flush=True)
    if dil:
        kayitlar = basliklari_degistir(kayitlar, kanali_listele(url, adet, dil))

    if tarih:
        ayrintilar = ayrintilari_topla(kayitlar, klasor / "ayrinti.jsonl", baslangic.replace("-", ""))
        kayitlar = [{**k, **{a: d for a, d in ayrintilar[k["id"]].items() if d is not None and a not in ("hata", "atla")}}
                    for k in kayitlar if k["id"] in ayrintilar]
        if baslangic:
            kayitlar = [k for k in kayitlar if (k.get("upload_date") or "") >= baslangic.replace("-", "")]

    inenler = [thumbnail_indir(k["id"], klasor / "thumbs" / f"{k['id']}.jpg") for k in kayitlar]

    satirlar = [video_satiri(i, k) for i, k in enumerate(kayitlar)]
    with open(klasor / "videolar.csv", "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=ALANLAR)
        yazici.writeheader()
        yazici.writerows(satirlar)

    kanal = {
        "kanal": liste.get("channel"),
        "kanal_id": liste.get("channel_id"),
        "handle": liste.get("uploader_id"),
        "abone": liste.get("channel_follower_count"),
        "video_sayisi": len(satirlar),
        "thumbnail_inen": sum(inenler),
        "tam_izlenme_ve_tarih": tarih,
        "baslangic": baslangic or None,
        "toplama_zamani": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (klasor / "kanal.json").write_text(json.dumps(kanal, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  {sum(inenler)}/{len(satirlar)} thumbnail -> {klasor}", flush=True)
    return klasor


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="YouTube kanalından thumbnail + izlenme topla")
    p.add_argument("kanallar", nargs="+", help="@isim ya da kanal linki")
    p.add_argument("--adet", type=int, default=200, help="kanal başına en yeni kaç video (0 = hepsi)")
    p.add_argument("--tarih", action="store_true", help="tam izlenme + yükleme tarihi (yavaş)")
    p.add_argument("--baslangic", default="", help="YYYY-MM-DD; bundan eski videolar alınmaz (--tarih gerekir)")
    p.add_argument("--dil", default="tr", help="başlık dili (varsayılan tr, boş = YouTube'un verdiği)")
    a = p.parse_args(argv)
    if a.baslangic and not a.tarih:
        p.error("--baslangic için --tarih gerekir")
    adet = 0 if a.baslangic and a.adet == 200 else a.adet  # tarihle sınırlıysa hepsini listele
    hatalar = 0
    for girdi in a.kanallar:
        try:
            kanal_topla(girdi, adet, a.tarih, a.dil, a.baslangic)
        except Engellendi:
            print(f"{girdi}: YouTube kısıtlamaya devam ediyor. İnenler kayıtlı; birkaç saat sonra "
                  "aynı komutla devam et.", file=sys.stderr)
            return 2
        except yt_dlp.utils.DownloadError as e:
            hatalar += 1
            print(f"{girdi}: alınamadı ({e})", file=sys.stderr)
        bekle((5.0, 10.0))
    return 1 if hatalar else 0


if __name__ == "__main__":
    sys.exit(main())
