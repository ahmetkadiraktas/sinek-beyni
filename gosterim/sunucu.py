"""Gösterim sunucusu: yalnız bu bilgisayarda (127.0.0.1) çalışır, tarayıcıya veri ve sayfa verir.

Kullanım (sinek-beyni klasöründen): .venv/bin/python -m gosterim.sunucu   ->  http://127.0.0.1:8765
Model ve kararlar deney fonksiyonlarından (gosterim/sahne.py); tarayıcı yalnız çizer.
"""
import argparse
import hashlib
import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from gercek_devre import mb_yukle
from gosterim.evrimli import KOLLAR
from gosterim.gorevler import GOREVLER, PETS_FOTO, REELS_FOTO, gorev_listesi, gorev_yukle
from gosterim.sahne import akis_kur, dene_test_fotografi, dene_vektor, galeri, ozet
from gosterim.skor import skor
from gosterim.yapi import yapi_al

KOK = Path(__file__).resolve().parent.parent
WEB = KOK / "gosterim" / "web"
IZINLI_FOTO = [KOK / "veri" / "kedi", KOK / "veri" / "kopek", KOK / "gosterim" / "onbellek" / "yuklenen",
               (KOK / PETS_FOTO).resolve(), (KOK / REELS_FOTO).resolve()]
EN_BUYUK_YUKLEME = 10 * 1024 * 1024


class Sahne:
    """(görev, kol) -> Akis; ilk istendiğinde deney fonksiyonlarıyla kurulur, sonra bellekte kalır."""

    def __init__(self, mb: dict, hazir: dict | None = None):
        self.mb, self._akislar, self._kilit, self._clip = mb, dict(hazir or {}), threading.Lock(), None

    def akis(self, gorev: str, kol: str):
        if gorev not in GOREVLER or kol not in KOLLAR:
            raise KeyError(f"{gorev}/{kol}")
        with self._kilit:
            if (gorev, kol) not in self._akislar:
                self._akislar[(gorev, kol)] = akis_kur(kol, self.mb, gorev_yukle(gorev))
            return self._akislar[(gorev, kol)]

    def kollar(self, gorev: str) -> dict:
        return {kol: self.akis(gorev, kol) for kol in KOLLAR}

    def clip_vektoru(self, yol: Path) -> np.ndarray:
        if self._clip is None:
            from clip_cikar import model_yukle
            self._clip = model_yukle()
        from clip_cikar import vektorler
        return vektorler(*self._clip[:2], [str(yol)], self._clip[2])[0]


def guvenli_foto_yolu(istek_yolu: str) -> Path | None:
    """/foto/veri/kedi/0001.jpg -> dosya; izinli klasör dışına çıkmaya çalışırsa None."""
    yol = (KOK / istek_yolu.removeprefix("/foto/")).resolve()
    return yol if any(yol.is_relative_to(k) for k in IZINLI_FOTO) and yol.is_file() else None


def isleyici_kur(sahne: Sahne):
    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _json(self, veri, durum=200):
            govde = json.dumps(veri, ensure_ascii=False).encode()
            self.send_response(durum)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(govde)))
            self.end_headers()
            self.wfile.write(govde)

        def _dosya(self, yol: Path | None):
            if yol is None or not yol.is_file():
                return self._json({"hata": "bulunamadı"}, 404)
            govde = yol.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(yol.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(govde)))
            self.end_headers()
            self.wfile.write(govde)

        def _akis(self, q):
            return sahne.akis(self._gorev(q), q.get("kol", ["gercek"])[0])

        def _gorev(self, q):
            return q.get("gorev", ["kedi-kopek"])[0]

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path in ("/", "/index.html"):
                    return self._dosya(WEB / "index.html")
                if u.path.startswith("/web/"):
                    yol = (WEB / u.path.removeprefix("/web/")).resolve()
                    return self._dosya(yol if yol.is_relative_to(WEB) else None)
                if u.path.startswith("/foto/"):
                    return self._dosya(guvenli_foto_yolu(u.path))
                if u.path == "/api/gorevler":
                    return self._json(gorev_listesi())
                if u.path == "/api/ozet":
                    return self._json({ad: ozet(a) for ad, a in sahne.kollar(self._gorev(q)).items()})
                if u.path == "/api/skor":
                    return self._json(skor(self._gorev(q), sahne.kollar(self._gorev(q))))
                if u.path == "/api/akis":
                    a, bas = self._akis(q), int(q.get("bas", ["0"])[0])
                    return self._json(list(a.adimlar[bas:bas + int(q.get("adet", ["50"])[0])]))
                if u.path == "/api/agirlik":
                    a, n = self._akis(q), int(q.get("adim", ["0"])[0])
                    return self._json({"yaklas": a.agirlik_yaklas[n].astype(float).round(4).tolist(),
                                       "kac": a.agirlik_kac[n].astype(float).round(4).tolist()})
                if u.path == "/api/clip":
                    a, i = self._akis(q), int(q["indeks"][0])
                    return self._json([round(float(x), 4) for x in a.veri.vektorler[i]])
                if u.path == "/api/galeri":
                    return self._json(galeri(self._akis(q)))
                if u.path == "/api/dene":
                    indeks = int(q["indeks"][0])
                    return self._json({ad: dene_test_fotografi(a, indeks) for ad, a in sahne.kollar(self._gorev(q)).items()})
                if u.path == "/api/yapi":
                    a = self._akis(q)
                    return self._json(yapi_al(a.ad, a.kol.devre, sahne.mb))
                return self._json({"hata": "bilinmeyen adres"}, 404)
            except (KeyError, ValueError) as hata:
                return self._json({"hata": str(hata)}, 400)

        def do_POST(self):
            u = urlparse(self.path)
            if u.path != "/api/yukle":
                return self._json({"hata": "bilinmeyen adres"}, 404)
            boyut = int(self.headers.get("Content-Length", 0))
            if not 0 < boyut <= EN_BUYUK_YUKLEME:
                return self._json({"hata": "dosya boş ya da 10 MB'tan büyük"}, 400)
            govde = self.rfile.read(boyut)
            klasor = KOK / "gosterim" / "onbellek" / "yuklenen"
            klasor.mkdir(parents=True, exist_ok=True)
            uzanti = {"image/png": ".png", "image/webp": ".webp", "image/gif": ".gif"}.get(
                self.headers.get("Content-Type", ""), ".jpg")
            yol = klasor / f"{hashlib.sha256(govde).hexdigest()[:16]}{uzanti}"
            yol.write_bytes(govde)
            try:
                v = sahne.clip_vektoru(yol)
            except OSError:
                return self._json({"hata": "fotoğraf açılamadı"}, 400)
            try:
                kollar = sahne.kollar(parse_qs(u.query).get("gorev", ["kedi-kopek"])[0])
            except KeyError as hata:
                return self._json({"hata": str(hata)}, 400)
            sonuc = {ad: dene_vektor(a, v) for ad, a in kollar.items()}
            return self._json({"resim": "/foto/" + str(yol.relative_to(KOK)), "kararlar": sonuc,
                               "clip": [round(float(x), 4) for x in v]})

    return Isleyici


def sahne_kur() -> Sahne:
    sahne = Sahne(mb_yukle())
    sahne.kollar("kedi-kopek")  # ilk görev hazır başlasın; diğerleri seçilince kurulur
    return sahne


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    print("sahne hazırlanıyor (dört kol eğitiliyor)...")
    sahne = sahne_kur()
    for ad, a in sahne.kollar("kedi-kopek").items():
        print(f"  {ad}: test başarısı %{100 * ozet(a)['test_basari']:.1f}")
    sunucu = ThreadingHTTPServer(("127.0.0.1", args.port), isleyici_kur(sahne))
    print(f"hazır: http://127.0.0.1:{args.port}  (kapatmak için ctrl+c)")
    try:
        sunucu.serve_forever()
    except KeyboardInterrupt:
        sunucu.server_close()


if __name__ == "__main__":
    main()
