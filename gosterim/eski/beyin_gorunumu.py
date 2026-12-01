"""Nöron görünümü: sinek beyni öğrenirken atımları, bağlantıları, dopamini ve kararı izle (pygame).

Öğrenme ve kararlar birebir modelden (simulasyon.adim, kollar). Atımlar aktiviteden Poisson ile üretilir.
Kullanım:
  (sinek-beyni klasöründen)
  .venv/bin/python -m gosterim.eski.beyin_gorunumu                    # gerçek devre (sıralı eşleme)
  .venv/bin/python -m gosterim.eski.beyin_gorunumu --devre bizim      # bizim devre (rastgele)
  .venv/bin/python -m gosterim.eski.beyin_gorunumu --foto ~/kopek.jpg # test bitince senin fotoğrafların
  .venv/bin/python -m gosterim.eski.beyin_gorunumu --kaydet 120       # 120. denemenin görüntüsünü kaydet
Tuşlar: boşluk dur/oynat · yukarı/aşağı hız · t teste geç · n sonraki fotoğraf · esc çık
"""
import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from devre import Devre
from gosterim.eski.gorunum_model import (BIYO_SURE, FAZ_METNI, GENISLIK, YUKSEKLIK, Iz, atimlar, faz, iz_ilerle,
                           mbon_aktivitesi, oranlar, yerlesim_kur)
from kollar import ADLAR, karar, kokla, kol_verisi
from simulasyon import Durum, adim, bitti, kayan_ortalama, kosu

HIZLAR = (0.25, 0.5, 1.0, 2.0, 4.0, 40.0)  # deneme / sn; son değer animasyonsuz hızlı mod
SINIF = {0: "kedi", 1: "köpek"}
RASTER_PENCERE = 3.0  # sn (biyolojik)


@dataclass(frozen=True)
class Deneme:
    resim: str
    etiket: int | None  # None = kullanıcı fotoğrafı
    egitimde: bool
    koku: np.ndarray
    clip: np.ndarray
    kod: np.ndarray
    onceki: Devre       # dopaminden önceki bağlantılar
    sonraki: Devre      # dopaminden sonraki bağlantılar
    karar: int
    yaklas: float
    kac: float


def veri_denemesi(veri, durum: Durum) -> tuple[Durum, Deneme]:
    yeni, k = adim(veri, durum)
    return yeni, Deneme(veri.yollar[k.indeks], k.etiket, k.egitimde, veri.kokular[k.indeks],
                        veri.vektorler[k.indeks], k.kod, durum.devre, yeni.devre, k.karar, k.yaklas, k.kac)


def foto_denemesi(devre: Devre, yol: str, koku: np.ndarray, clip: np.ndarray) -> Deneme:
    s = karar(devre, koku)
    return Deneme(yol, None, False, koku, clip, s["kod"], devre, devre, s["karar"], s["yaklas"], s["kac"])


def raster_satirlari(yer, rng) -> dict:
    """grup -> (gösterilecek nöron indeksleri, ilk satır)"""
    secim = {"pn": np.arange(len(yer.pn)), "kc": np.sort(rng.choice(len(yer.kc), 64, replace=False)),
             "mbon": np.arange(len(yer.mbon)), "pam": np.arange(min(16, len(yer.pam))),
             "ppl1": np.arange(len(yer.ppl1)), "apl": np.arange(1)}
    bas, sonuc = 0, {}
    for grup, idx in secim.items():
        sonuc[grup] = (idx, bas)
        bas += len(idx)
    return sonuc


class Gorunum:
    """pygame döngüsünün değişen kabuğu; model durumu (Durum, Deneme) her adımda yeni nesne."""

    def __init__(self, devre_adi: str, fotolar: list[str]):
        import pygame
        from gosterim.eski.gorunum_ciz import RASTER, kc_katmani, statik_zemin, yazi_tipleri
        from gercek_devre import mb_yukle

        self.pg = pygame
        pygame.init()
        self.ekran = pygame.display.set_mode((GENISLIK, YUKSEKLIK))
        pygame.display.set_caption(f"Sinek beyni · {ADLAR[devre_adi]}")
        self.yazi = yazi_tipleri()
        mb = mb_yukle()
        self.veri, devre, self.kol = kol_verisi(devre_adi, mb=mb)
        gercek = devre_adi == "gercek"
        self.yer = yerlesim_kur(56, mb["kc_tip"] if gercek else None, mb if gercek else None)
        self.zemin = statik_zemin(self.yer, self.yazi, ADLAR[devre_adi])
        self.kc_katmani = kc_katmani
        self.rng = np.random.default_rng(1)
        self.raster = pygame.Surface(RASTER.size)
        self.raster.fill((12, 15, 30))
        self.satirlar = raster_satirlari(self.yer, self.rng)
        self.satir_yuk = RASTER.height / sum(len(i) for i, _ in self.satirlar.values())
        self.foto_yollari, self.foto_kuyrugu, self.foto_sira = fotolar, None, 0
        self.izler = [Iz(), Iz(), Iz()]
        self.parlak = {g: np.zeros(n) for g, n in (("pn", len(self.yer.pn)), ("kc", len(self.yer.kc)),
                                                   ("mbon", len(self.yer.mbon)), ("pam", len(self.yer.pam)),
                                                   ("ppl1", len(self.yer.ppl1)), ("apl", 1))}
        self.darbeler, self.bio, self.raster_artik = [], 0.0, 0.0
        self.hiz_sira, self.oynuyor, self.t = 2, True, 0.0
        self.durum, self.deneme = veri_denemesi(self.veri, Durum(devre))
        self.deneme_hazirla()

    # --- model ilerletme ------------------------------------------------------------------------
    def deneme_hazirla(self):
        d = self.deneme
        self.kc_yuzey = self.kc_katmani(self.yer, d.onceki.kc_yaklas, d.onceki.kc_kac)
        self.guncellendi = not d.egitimde
        self.aktif = np.flatnonzero(d.kod)
        self.mbon_akt = mbon_aktivitesi(self.yer, d.kod, d.onceki.kc_yaklas, d.onceki.kc_kac)
        self.girdiler = {k: np.flatnonzero(self.veri_devresi().pn_kc[k]) for k in self.aktif}
        self.hedefler = {k: [int(np.argmax(np.where(self.yer.mbon_grup == g, self.yer.kc_mbon[k], -1)))
                             for g in ("yaklas", "kac")] for k in self.aktif}
        self.resim = self.pg.transform.smoothscale(self.pg.image.load(d.resim).convert(), (118, 118))
        self.iz_noronlari = (int(np.argmax(d.koku)), int(self.aktif[0]) if len(self.aktif) else 0,
                             int(np.argmax(self.mbon_akt)))

    def veri_devresi(self) -> Devre:
        return self.deneme.onceki

    def sonraki_deneme(self):
        if not bitti(self.veri, self.durum):
            self.durum, self.deneme = veri_denemesi(self.veri, self.durum)
        elif self.foto_yollari:
            kuyruk = self.foto_kuyrugunu_al()
            self.deneme = kuyruk[self.foto_sira % len(kuyruk)]
            self.foto_sira += 1
        else:
            self.t = 1.0
            return
        self.t = 0.0
        self.deneme_hazirla()

    def foto_kuyrugunu_al(self) -> list[Deneme]:
        if self.foto_kuyrugu is None:
            from clip_cikar import model_yukle, vektorler
            model, on_isleme, aygit = model_yukle()
            v = vektorler(model, on_isleme, self.foto_yollari, aygit)
            kokular = kokla(self.kol, v)
            self.foto_kuyrugu = [foto_denemesi(self.durum.devre, y, k, c)
                                 for y, k, c in zip(self.foto_yollari, kokular, v)]
        return self.foto_kuyrugu

    def hizli_ilerle(self, deneme_sayisi: int):
        """Animasyonsuz: modeli ilerlet, son denemeyi göster."""
        if deneme_sayisi <= 0 or bitti(self.veri, self.durum):
            return
        self.durum, _ = kosu(self.veri, self.durum, deneme_sayisi - 1)
        if not bitti(self.veri, self.durum):
            self.durum, self.deneme = veri_denemesi(self.veri, self.durum)
            self.deneme_hazirla()

    # --- zaman adımı ----------------------------------------------------------------------------
    def adim_at(self, dt: float):
        hiz = HIZLAR[self.hiz_sira]
        if self.oynuyor and hiz >= 40 and not bitti(self.veri, self.durum):
            self.hizli_ilerle(max(1, int(hiz * dt)))
            self.t, bio_dt = 0.6, BIYO_SURE * dt
        elif self.oynuyor and self.t < 1.0:
            self.t = min(1.0, self.t + dt * hiz)
            bio_dt = BIYO_SURE * dt * hiz
        else:
            bio_dt = BIYO_SURE * dt * 0.5
        if self.oynuyor and self.t >= 1.0 and not (bitti(self.veri, self.durum) and not self.foto_yollari):
            self.sonraki_deneme()
        if self.deneme.egitimde and not self.guncellendi and self.t >= 0.86:
            self.kc_yuzey = self.kc_katmani(self.yer, self.deneme.sonraki.kc_yaklas, self.deneme.sonraki.kc_kac)
            self.guncellendi = True
        self.atim_uret(min(bio_dt, 0.03))

    def atim_uret(self, bio_dt: float):
        d = self.deneme
        odul = d.etiket == 1
        r = oranlar(self.t, d.koku, d.kod, self.mbon_akt, d.egitimde, odul)
        atim = {"pn": atimlar(self.rng, r["pn"], bio_dt), "kc": atimlar(self.rng, r["kc"], bio_dt),
                "mbon": atimlar(self.rng, r["mbon"], bio_dt),
                "pam": atimlar(self.rng, np.full(len(self.yer.pam), r["pam"]), bio_dt),
                "ppl1": atimlar(self.rng, np.full(len(self.yer.ppl1), r["ppl1"]), bio_dt),
                "apl": atimlar(self.rng, np.array([r["apl"]]), bio_dt)}
        for g, s in atim.items():
            self.parlak[g] = self.parlak[g] * 0.8 + s
        self.bio += bio_dt
        self.darbe_ekle(atim)
        self.raster_yaz(atim, bio_dt)
        surus = (d.koku[self.iz_noronlari[0]], 1.0 if faz(self.t) != "koku" else 0.05,
                 self.mbon_akt[self.iz_noronlari[2]] / max(self.mbon_akt.max(), 1e-9) if self.t > 0.52 else 0.1)
        atti = (atim["pn"][self.iz_noronlari[0]], atim["kc"][self.iz_noronlari[1]], atim["mbon"][self.iz_noronlari[2]])
        self.izler = [iz_ilerle(iz, s, bool(a), self.rng) for iz, s, a in zip(self.izler, surus, atti)]

    def darbe_ekle(self, atim: dict):
        """Atım, bağlantı çizgisi boyunca ilerleyen bir ışık olarak bir sonraki nörona gider."""
        if len(self.darbeler) > 700:
            return
        atan_pn = set(np.flatnonzero(atim["pn"]))
        for k in self.aktif:
            for g in self.girdiler[k]:
                if g in atan_pn:
                    self.darbeler.append((self.yer.pn[g], self.yer.kc[k], self.bio, "pn"))
            if atim["kc"][k] and self.t >= 0.28:
                for m in self.hedefler[k]:
                    self.darbeler.append((self.yer.kc[k], self.yer.mbon[m], self.bio, self.yer.mbon_grup[m]))

    def raster_yaz(self, atim: dict, bio_dt: float):
        from gosterim.eski.gorunum_ciz import RASTER, RENK, raster_isle, raster_kaydir
        self.raster_artik += bio_dt / RASTER_PENCERE * RASTER.width
        piksel = int(self.raster_artik)
        self.raster_artik -= piksel
        raster_kaydir(self.raster, piksel)
        x = RASTER.width - 1
        for grup, (idx, bas) in self.satirlar.items():
            renk = RENK["kc"] if grup == "kc" else RENK.get(grup, RENK["yaklas"])
            atanlar = np.flatnonzero(atim[grup][idx])
            if grup == "mbon":
                for g in ("yaklas", "kac"):
                    secili = atanlar[self.yer.mbon_grup[idx[atanlar]] == g]
                    raster_isle(self.raster, bas + secili, RENK[g], self.satir_yuk, x)
            else:
                raster_isle(self.raster, bas + atanlar, renk, self.satir_yuk, x)

    # --- çizim ----------------------------------------------------------------------------------
    def gosterilen_devre(self) -> Devre:
        return self.deneme.sonraki if self.guncellendi else self.deneme.onceki

    def ciz(self):
        from gosterim.eski.gorunum_ciz import RASTER, basari_paneli, osiloskop
        e, d = self.ekran, self.deneme
        e.blit(self.zemin, (0, 0))
        self.dopamin_ciz()
        e.blit(self.kc_yuzey, (0, 0))
        self.baglanti_ciz()
        self.darbe_ciz()
        self.noron_ciz()
        self.ust_bar_ciz()
        devre = self.gosterilen_devre()
        test = np.cumsum(self.durum.test_dogru) / np.arange(1, len(self.durum.test_dogru) + 1)
        basari_paneli(e, self.yazi, kayan_ortalama(self.durum.egitim_dogru) if self.durum.egitim_dogru else np.array([]),
                      test, self.veri.n_egitim, len(self.veri.sira), float(devre.kc_yaklas.mean()),
                      float(devre.kc_kac.mean()))
        e.blit(self.raster, RASTER.topleft)
        p, k, m = self.iz_noronlari
        osiloskop(e, self.yazi, self.izler, [f"PN · {p + 1}. glomerül", f"KC #{k} (bu kokuda aktif)",
                                             f"MBON · {self.yer.mbon_ad[m]}"])
        self.pg.display.flip()

    def dopamin_ciz(self):
        from gosterim.eski.gorunum_ciz import RENK, parlat
        d = self.deneme
        if not (d.egitimde and faz(self.t) == "dopamin"):
            return
        guc = np.sin(np.pi * (self.t - 0.74) / 0.26)
        odul = d.etiket == 1
        merkez = (1060, 445) if odul else (1060, 215)
        parlat(self.ekran, merkez, 190, RENK["pam" if odul else "ppl1"], 0.35 * guc)
        parlat(self.ekran, (700, 330), 260, RENK["pam" if odul else "ppl1"], 0.12 * guc)

    def baglanti_ciz(self):
        from gosterim.eski.gorunum_ciz import RENK, karistir
        d, yer, aa = self.deneme, self.yer, self.pg.draw.aaline
        gorunur_pn = 1.0 if self.t < 0.92 else max(0.0, (1 - self.t) / 0.08)
        for k in self.aktif:
            for g in self.girdiler[k]:
                aa(self.ekran, tuple(int(c * 0.22 * gorunur_pn * (0.5 + 0.5 * min(self.parlak["pn"][g], 1)))
                                     for c in RENK["pn"]), yer.pn[g], yer.kc[k])
        if self.t < 0.28:
            return
        devre = self.gosterilen_devre()
        bastirilan = ("kac" if d.etiket == 1 else "yaklas") if d.egitimde else None
        dopamin = faz(self.t) == "dopamin" and d.egitimde
        for k in self.aktif:
            for m in self.hedefler[k]:
                grup = yer.mbon_grup[m]
                w = float(devre.kc_yaklas[k] if grup == "yaklas" else devre.kc_kac[k])
                renk = RENK[grup]
                if dopamin and grup == bastirilan:
                    renk = karistir(renk, RENK["pam" if d.etiket == 1 else "ppl1"], 0.7)
                aa(self.ekran, tuple(int(c * (0.06 + 0.45 * min(w, 1))) for c in renk), yer.kc[k], yer.mbon[m])

    def darbe_ciz(self):
        from gosterim.eski.gorunum_ciz import RENK, parlat
        kalan = []
        for bas, son, t0, tur in self.darbeler:
            ilerleme = (self.bio - t0) / 0.04
            if ilerleme <= 1:
                konum = (bas[0] + (son[0] - bas[0]) * ilerleme, bas[1] + (son[1] - bas[1]) * ilerleme)
                parlat(self.ekran, konum, 4, RENK[tur], 0.9)
                kalan.append((bas, son, t0, tur))
        self.darbeler = kalan

    def noron_ciz(self):
        from gosterim.eski.gorunum_ciz import RENK, karistir, parlat
        e, yer, d, pl = self.ekran, self.yer, self.deneme, self.parlak
        for i, (x, y) in enumerate(yer.pn):
            self.pg.draw.circle(e, karistir((40, 30, 70), RENK["pn"], float(d.koku[i])), (int(x), int(y)), 4)
            parlat(e, (x, y), 12, RENK["pn"], 0.15 + 0.8 * pl["pn"][i])
        for k in np.flatnonzero(pl["kc"] > 0.05):
            parlat(e, yer.kc[k], 7, RENK["kc"], pl["kc"][k])
        olcek = self.mbon_akt / max(self.mbon_akt.max(), 1e-9)
        for m, (x, y) in enumerate(yer.mbon):
            renk = RENK[yer.mbon_grup[m]]
            r = 7 if len(yer.mbon) > 2 else 22
            self.pg.draw.circle(e, karistir((25, 28, 45), renk, 0.35 + 0.65 * olcek[m] * (self.t > 0.52)), (int(x), int(y)), r)
            parlat(e, (x, y), 3 * r, renk, 0.7 * pl["mbon"][m])
        for grup in ("pam", "ppl1"):
            for i, (x, y) in enumerate(getattr(yer, grup)):
                self.pg.draw.circle(e, karistir((20, 25, 30), RENK[grup], 0.3), (int(x), int(y)), 2)
                parlat(e, (x, y), 6, RENK[grup], pl[grup][i])
        self.pg.draw.circle(e, RENK["apl"], yer.apl, 8, 1)
        parlat(e, yer.apl, 18, RENK["apl"], pl["apl"][0])
        for ad, (x, y, rx, _) in yer.bolge_merkez.items():
            e.blit(self.yazi["orta"].render(f"{ad} lobu", True, RENK["soluk_yazi"]), (x - rx - 75, y - 8))
        if faz(self.t) == "kc":
            ilerleme = (self.t - 0.28) / 0.24
            self.pg.draw.circle(e, tuple(int(c * (1 - ilerleme) * 0.5) for c in RENK["apl"]), yer.apl,
                                int(30 + 280 * ilerleme), 1)

    def ust_bar_ciz(self):
        from gosterim.eski.gorunum_ciz import RENK
        e, d, f = self.ekran, self.deneme, self.yazi
        e.blit(self.resim, (20, 14))
        cerceve = RENK["yazi"] if d.etiket is None else (RENK["yaklas"] if d.etiket == 1 else RENK["kac"])
        self.pg.draw.rect(e, cerceve, self.pg.Rect(19, 13, 120, 120), 1)
        e.blit(self.clip_yuzeyi(), (150, 14))
        e.blit(f["kucuk"].render("CLIP: 512 sayı, sonra 56 koku", True, RENK["soluk_yazi"]), (150, 136))
        anahtar = faz(self.t)
        if anahtar == "dopamin":
            anahtar = "dopamin_test" if not d.egitimde else ("dopamin_odul" if d.etiket == 1 else "dopamin_ceza")
        e.blit(f["buyuk"].render(FAZ_METNI[anahtar], True, RENK["yazi"]), (240, 18))
        e.blit(f["orta"].render(self.karar_metni(), True, RENK["yazi"]), (240, 54))
        e.blit(f["kucuk"].render(self.asama_metni(), True, RENK["soluk_yazi"]), (240, 82))
        e.blit(f["kucuk"].render(f"hız {HIZLAR[self.hiz_sira]:g} deneme/sn{'' if self.oynuyor else ' · durdu'}"
                                 "   boşluk: dur · yukarı/aşağı ok: hız · t: teste geç · n: sonraki · esc: çık",
                                 True, RENK["soluk_yazi"]), (240, 102))

    def karar_metni(self) -> str:
        d = self.deneme
        if self.t < 0.52:
            return f"gerçek: {SINIF[d.etiket]}" if d.etiket is not None else "senin fotoğrafın"
        toplam = d.yaklas + d.kac
        guven = abs(d.yaklas - d.kac) / toplam if toplam else 0
        if d.etiket is None:
            return f"Sinek diyor ki: {SINIF[d.karar].upper()} (%{100 * guven:.0f} emin) · yaklaş {d.yaklas:.0f} / kaç {d.kac:.0f}"
        isaret = "(doğru)" if d.karar == d.etiket else "(yanlış)"
        return f"gerçek: {SINIF[d.etiket]} · sinek: {SINIF[d.karar]} {isaret} · yaklaş {d.yaklas:.0f} / kaç {d.kac:.0f}"

    def asama_metni(self) -> str:
        n, adim = self.veri.n_egitim, self.durum.adim
        if self.deneme.etiket is None:
            return f"deneme · senin fotoğrafın {(self.foto_sira - 1) % len(self.foto_yollari) + 1}/{len(self.foto_yollari)}"
        if adim <= n:
            return f"eğitim · fotoğraf {adim}/{n} · dopaminle öğreniyor"
        return f"test · fotoğraf {adim - n}/{len(self.veri.sira) - n} · dopamin yok"

    def clip_yuzeyi(self):
        if getattr(self, "_clip_icin", None) is not self.deneme:
            olcek = np.percentile(np.abs(self.veri.vektorler), 99)
            v = np.clip(self.deneme.clip.reshape(32, 16) / olcek, -1, 1)
            mavi, kirmizi = np.array([60, 120, 255]), np.array([255, 90, 70])
            rgb = np.where(v[..., None] > 0, v[..., None] * kirmizi, -v[..., None] * mavi).astype(np.uint8)
            kucuk = self.pg.Surface((16, 32))
            self.pg.surfarray.blit_array(kucuk, rgb.transpose(1, 0, 2))
            self._clip_yuzey, self._clip_icin = self.pg.transform.scale(kucuk, (60, 120)), self.deneme
        return self._clip_yuzey

    # --- tuşlar ---------------------------------------------------------------------------------
    def tus(self, tus) -> bool:
        pg = self.pg
        if tus == pg.K_ESCAPE:
            return False
        if tus == pg.K_SPACE:
            self.oynuyor = not self.oynuyor
        elif tus in (pg.K_UP, pg.K_DOWN):
            self.hiz_sira = int(np.clip(self.hiz_sira + (1 if tus == pg.K_UP else -1), 0, len(HIZLAR) - 1))
        elif tus == pg.K_t:
            self.hizli_ilerle(self.veri.n_egitim - self.durum.adim)
            self.t = 0.0
        elif tus == pg.K_n and bitti(self.veri, self.durum) and self.foto_yollari:
            self.sonraki_deneme()
        return True


def calistir(devre_adi: str, fotolar: list[str]):
    g = Gorunum(devre_adi, fotolar)
    saat = g.pg.time.Clock()
    while True:
        for olay in g.pg.event.get():
            if olay.type == g.pg.QUIT or (olay.type == g.pg.KEYDOWN and not g.tus(olay.key)):
                g.pg.quit()
                return
        g.adim_at(1 / 60)
        g.ciz()
        saat.tick(60)


def kaydet(devre_adi: str, n: int, fotolar: list[str]) -> Path:
    """Ekransız: n. denemeyi (n > eğitim+test ise ilk fotoğrafı) dopamin anında kaydet."""
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    g = Gorunum(devre_adi, fotolar)
    toplam = len(g.veri.sira)
    g.hizli_ilerle(min(n, toplam) - 4 - g.durum.adim)
    hedef = min(n, toplam)
    while not (g.durum.adim >= hedef and g.t >= 0.86):
        g.adim_at(1 / 60)
    if n > toplam and fotolar:
        g.sonraki_deneme()
        while g.t < 0.86:
            g.adim_at(1 / 60)
    g.ciz()
    yol = Path(f"gosterim/onbellek/gorunum_{devre_adi}_{n}.png")
    yol.parent.mkdir(parents=True, exist_ok=True)
    g.pg.image.save(g.ekran, str(yol))
    g.pg.quit()
    return yol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--devre", choices=["gercek", "bizim"], default="gercek")
    parser.add_argument("--foto", nargs="*", default=[], help="test bitince koklatılacak fotoğraflar")
    parser.add_argument("--kaydet", type=int, help="n. denemenin görüntüsünü kaydet ve çık")
    args = parser.parse_args()
    fotolar = [str(Path(f).expanduser()) for f in args.foto]
    if args.kaydet:
        print(kaydet(args.devre, args.kaydet, fotolar))
    else:
        calistir(args.devre, fotolar)


if __name__ == "__main__":
    main()
