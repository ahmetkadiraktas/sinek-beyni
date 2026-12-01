"""Canlı simülasyon: sinek kedi/köpek öğrenirken hücreleri izle.

Deneydeki modelin kendisi çalışır (devre.py). Tohum 0: önce 800 eğitim (dopaminli), sonra 200 test (dopaminsiz).
Tuşlar: boşluk = oynat/durdur, sağ ok = bir adım (dururken), yukarı/aşağı = hız, t = eğitimi bitir, teste geç.
Ayarlar (3.4'ten): --ogrenme-hizi 0.05 --seyreklik 0.02 --kc 5000 --zor (1. koku kanalı kapalı)
Görüntü kaydı: python simulasyon.py --kaydet 400  ->  veri/simulasyon_400_<ayar>.png
"""
import argparse
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from devre import Devre, devre_kur, kc_kodu, mbon, ogren
from koku import donusum_ogren, katmanli_bol, koklat

ADLAR = {0: "kedi", 1: "köpek"}
RENK = {0: "#d9822b", 1: "#2b6cd9"}
HIZ_SEVIYELERI = (1, 2, 5, 10, 25)


@dataclass(frozen=True)
class Veri:
    vektorler: np.ndarray
    kokular: np.ndarray
    etiketler: np.ndarray
    yollar: tuple
    sira: np.ndarray  # önce eğitim, sonra test indeksleri
    n_egitim: int
    ogrenme_hizi: float = 0.2


@dataclass(frozen=True)
class Durum:
    devre: Devre
    adim: int = 0
    egitim_dogru: tuple = ()  # eğitimde, öğrenmeden önceki tahmin doğru muydu
    test_dogru: tuple = ()


@dataclass(frozen=True)
class Kayit:
    indeks: int
    egitimde: bool
    kod: np.ndarray
    yaklas: float
    kac: float
    karar: int
    etiket: int


def veri_kur(vektorler, etiketler, yollar, tohum=0, ogrenme_hizi=0.2, seyreklik=0.05, n_kc=2000,
             atla=0) -> tuple[Veri, Devre]:
    """atla: zor mod, en çok bilgi taşıyan ilk `atla` koku kanalı kapatılır."""
    egitim, test = katmanli_bol(etiketler, tohum=tohum)
    kokular = koklat(donusum_ogren(vektorler[egitim]), vektorler)[:, atla:]
    veri = Veri(vektorler, kokular, etiketler, tuple(yollar), np.concatenate([egitim, test]), len(egitim),
                ogrenme_hizi)
    return veri, devre_kur(n_pn=kokular.shape[1], n_kc=n_kc, seyreklik=seyreklik, tohum=tohum)


def izgara(n: int) -> tuple[int, int]:
    """n hücreyi 4:5'e en yakın dikdörtgene diz."""
    ciftler = [(r, n // r) for r in range(1, int(n ** 0.5) + 1) if n % r == 0]
    return min(ciftler, key=lambda c: abs(c[1] / c[0] - 1.25))


def bitti(veri: Veri, durum: Durum) -> bool:
    return durum.adim >= len(veri.sira)


def adim(veri: Veri, durum: Durum) -> tuple[Durum, Kayit]:
    """Bir fotoğraf: koklat, karar ver; eğitimdeyse dopamin ver. Yeni durum döner."""
    i = int(veri.sira[durum.adim])
    egitimde = durum.adim < veri.n_egitim
    etiket = int(veri.etiketler[i])
    kod = kc_kodu(durum.devre, veri.kokular[i])
    yaklas, kac = mbon(durum.devre, kod)
    karar = int(yaklas - kac > 0)
    dogru = (karar == etiket,)
    yeni = replace(
        durum,
        devre=ogren(durum.devre, veri.kokular[i], odul=bool(etiket), hiz=veri.ogrenme_hizi) if egitimde else durum.devre,
        adim=durum.adim + 1,
        egitim_dogru=durum.egitim_dogru + (dogru if egitimde else ()),
        test_dogru=durum.test_dogru + (() if egitimde else dogru),
    )
    return yeni, Kayit(i, egitimde, kod, float(yaklas), float(kac), karar, etiket)


def kosu(veri: Veri, durum: Durum, adim_sayisi: int) -> tuple[Durum, Kayit | None]:
    """Birden çok adım; son kaydı döner."""
    kayit = None
    for _ in range(adim_sayisi):
        if bitti(veri, durum):
            break
        durum, kayit = adim(veri, durum)
    return durum, kayit


def hazirla(tohum=0, **ayar) -> tuple[Veri, Devre]:
    d = np.load("veri/clip.npz")
    return veri_kur(d["vektorler"], d["etiketler"], [str(y) for y in d["yollar"]], tohum, **ayar)


# --- Çizim -----------------------------------------------------------------

def figur_kur(plt, veri: Veri, devre: Devre, ayar_metni: str):
    from matplotlib.colors import LinearSegmentedColormap

    n_pn, n_kc = veri.kokular.shape[1], len(devre.kc_kac)
    fig = plt.figure(figsize=(16, 8.5))
    fig.canvas.manager.set_window_title(f"Sinek beyni: kedi / köpek ({ayar_metni})")
    fig.suptitle(f"ayar: {ayar_metni}", fontsize=10, x=0.03, ha="left")
    gs = fig.add_gridspec(2, 5, height_ratios=[3, 1.4], width_ratios=[1.0, 0.7, 1.1, 2.6, 0.9],
                          hspace=0.35, wspace=0.25, left=0.03, right=0.98, top=0.92, bottom=0.06)
    ax = {ad: fig.add_subplot(gs[0, j]) for j, ad in enumerate(["foto", "clip", "koku", "kc", "mbon"])}
    ax["egri"] = fig.add_subplot(gs[1, :4])
    ax["bilgi"] = fig.add_subplot(gs[1, 4])
    for ad in ("foto", "clip", "kc", "bilgi"):
        ax[ad].set_xticks([]), ax[ad].set_yticks([])

    a = {}
    ax["foto"].set_title("1) Fotoğraf", fontsize=10)
    a["foto"] = ax["foto"].imshow(np.zeros((224, 224, 3), dtype=np.uint8))
    a["gercek"] = ax["foto"].set_xlabel("", fontsize=11)

    olcek = float(np.percentile(np.abs(veri.vektorler), 99))  # birkaç uç değer ölçeği ezmesin
    ax["clip"].set_title("2) CLIP: 512 sayı", fontsize=10)
    a["clip"] = ax["clip"].imshow(np.zeros((32, 16)), cmap="RdBu_r", vmin=-olcek, vmax=olcek)

    ax["koku"].set_title(f"3) {n_pn} koku kanalı (PN)", fontsize=10)
    a["koku"] = ax["koku"].barh(range(n_pn), np.zeros(n_pn), color="#7a5cc7", height=0.8)
    ax["koku"].set_xlim(0, 1), ax["koku"].set_ylim(n_pn, -1)
    ax["koku"].set_ylabel("kanal"), ax["koku"].set_xlabel("ateşleme hızı")

    denge = LinearSegmentedColormap.from_list("denge", [RENK[0], "#f4f4f4", RENK[1]])
    ax["kc"].set_title(f"4) {n_kc} Kenyon hücresi (sarı = şu an yanan {devre.aktif_kc})\n"
                       "zemin: hücre ne öğrendi (turuncu = kedi, mavi = köpek)", fontsize=10)
    a["kc"] = ax["kc"].imshow(np.zeros(izgara(n_kc)), cmap=denge, vmin=-1, vmax=1)
    a["aktif"] = ax["kc"].scatter([], [], s=min(14, 28000 / n_kc), c="#ffd400", edgecolors="black",
                                  linewidths=0.4)

    ax["mbon"].set_title("5) Çıkış nöronları (MBON)", fontsize=10)
    a["mbon"] = ax["mbon"].bar(["kaç\n(kedi)", "yaklaş\n(köpek)"], [0, 0], color=[RENK[0], RENK[1]])
    ax["mbon"].set_ylim(0, 1)
    a["dopamin"] = ax["mbon"].text(0.5, -0.22, "", transform=ax["mbon"].transAxes, ha="center",
                                   fontsize=11, fontweight="bold", color="white",
                                   bbox=dict(boxstyle="round", fc="gray"))

    ax["egri"].set_title("Başarı: eğitimde son 50 fotoğraf (öğrenmeden önceki tahmin), testte toplam", fontsize=10)
    ax["egri"].set_xlim(0, len(veri.sira)), ax["egri"].set_ylim(0, 1.02)
    ax["egri"].axhline(0.5, ls="--", c="gray", lw=0.8)
    ax["egri"].axvline(veri.n_egitim, c="black", lw=0.8)
    ax["egri"].text(veri.n_egitim + 5, 0.08, "test: dopamin yok", fontsize=9)
    ax["egri"].text(5, 0.52, "şans", fontsize=8, color="gray")
    a["egri_egitim"], = ax["egri"].plot([], [], c="#2a9d4b", lw=1.5)
    a["egri_test"], = ax["egri"].plot([], [], c="#c0392b", lw=1.5)

    a["bilgi"] = ax["bilgi"].text(0.04, 0.96, "", va="top", fontsize=9, family="monospace",
                                  transform=ax["bilgi"].transAxes)
    return fig, a


def kayan_ortalama(dogrular: tuple, pencere=50) -> np.ndarray:
    d = np.array(dogrular, dtype=float)
    return np.array([d[max(0, i - pencere + 1):i + 1].mean() for i in range(len(d))])


def ciz(a, veri: Veri, durum: Durum, kayit: Kayit, hiz: int, oynuyor: bool) -> None:
    resim = Image.open(veri.yollar[kayit.indeks]).convert("RGB").resize((224, 224))
    a["foto"].set_data(np.asarray(resim))
    a["gercek"].set_text(f"gerçek: {ADLAR[kayit.etiket]}")
    a["gercek"].set_color(RENK[kayit.etiket])
    a["clip"].set_data(veri.vektorler[kayit.indeks].reshape(32, 16))
    for cubuk, deger in zip(a["koku"], veri.kokular[kayit.indeks]):
        cubuk.set_width(deger)

    boyut = izgara(len(durum.devre.kc_kac))
    a["kc"].set_data((durum.devre.kc_yaklas - durum.devre.kc_kac).reshape(boyut))
    satir, sutun = np.divmod(np.flatnonzero(kayit.kod), boyut[1])
    a["aktif"].set_offsets(np.column_stack([sutun, satir]))

    toplam = kayit.kod.sum()
    for cubuk, deger in zip(a["mbon"], (kayit.kac / toplam, kayit.yaklas / toplam)):
        cubuk.set_height(deger)
    if kayit.egitimde:
        a["dopamin"].set_text("PAM: ödül (köpek)" if kayit.etiket else "PPL1: ceza (kedi)")
        a["dopamin"].get_bbox_patch().set_facecolor("#2a9d4b" if kayit.etiket else "#c0392b")
    else:
        a["dopamin"].set_text("test: dopamin yok")
        a["dopamin"].get_bbox_patch().set_facecolor("gray")

    n_eg = len(durum.egitim_dogru)
    a["egri_egitim"].set_data(np.arange(1, n_eg + 1), kayan_ortalama(durum.egitim_dogru))
    test = np.cumsum(durum.test_dogru) / np.arange(1, len(durum.test_dogru) + 1)
    a["egri_test"].set_data(veri.n_egitim + np.arange(1, len(test) + 1), test)

    test_metni = f"%{100 * test[-1]:.1f}" if len(test) else "-"
    a["bilgi"].set_text(
        f"adım   {durum.adim}/{len(veri.sira)}\n"
        f"aşama  {'eğitim' if kayit.egitimde else 'test'}\n"
        f"gerçek {ADLAR[kayit.etiket]}\n"
        f"karar  {ADLAR[kayit.karar]} {'✓' if kayit.karar == kayit.etiket else '✗'}\n"
        f"test   {test_metni}\n\n"
        f"hız {hiz}{'' if oynuyor else ' (durdu)'}\n"
        f"boşluk oynat/durdur\n→ adım  ↑↓ hız\nt teste geç"
    )


# --- Çalıştırma --------------------------------------------------------------

class Oynatici:
    """Pencere döngüsü için tek değişen kabuk; model durumu değişmez (Durum her adımda yeni)."""

    def __init__(self, veri, devre, a):
        self.veri, self.a = veri, a
        self.durum, self.kayit = adim(veri, Durum(devre))
        self.hiz_sira, self.oynuyor = 0, True

    @property
    def hiz(self):
        return HIZ_SEVIYELERI[self.hiz_sira]

    def ilerle(self, adim_sayisi):
        durum, kayit = kosu(self.veri, self.durum, adim_sayisi)
        self.durum, self.kayit = durum, kayit or self.kayit

    def kare(self, _):
        if self.oynuyor and not bitti(self.veri, self.durum):
            self.ilerle(self.hiz)
        ciz(self.a, self.veri, self.durum, self.kayit, self.hiz, self.oynuyor)

    def tus(self, olay):
        if olay.key == " ":
            self.oynuyor = not self.oynuyor
        elif olay.key == "right" and not self.oynuyor:
            self.ilerle(1)
        elif olay.key in ("up", "down"):
            self.hiz_sira = int(np.clip(self.hiz_sira + (1 if olay.key == "up" else -1), 0, len(HIZ_SEVIYELERI) - 1))
        elif olay.key == "t":
            self.ilerle(max(0, self.veri.n_egitim - self.durum.adim))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kaydet", type=int, help="bu adıma kadar çalıştır, görüntüyü kaydet, çık")
    parser.add_argument("--ogrenme-hizi", type=float, default=0.2)
    parser.add_argument("--seyreklik", type=float, default=0.05)
    parser.add_argument("--kc", type=int, default=2000)
    parser.add_argument("--zor", action="store_true", help="1. koku kanalını kapat")
    args = parser.parse_args()
    ayar = {"ogrenme_hizi": args.ogrenme_hizi, "seyreklik": args.seyreklik, "n_kc": args.kc,
            "atla": int(args.zor)}
    ayar_metni = (f"öğrenme hızı {args.ogrenme_hizi}, seyreklik %{100 * args.seyreklik:g}, {args.kc} KC, "
                  f"{'zor mod (1. kanal kapalı)' if args.zor else 'tam mod'}")

    import matplotlib
    if args.kaydet:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    veri, devre = hazirla(**ayar)
    fig, a = figur_kur(plt, veri, devre, ayar_metni)
    oynatici = Oynatici(veri, devre, a)

    if args.kaydet:
        oynatici.ilerle(args.kaydet - 1)
        ciz(a, veri, oynatici.durum, oynatici.kayit, oynatici.hiz, False)
        ek = f"h{args.ogrenme_hizi}_s{args.seyreklik}_k{args.kc}{'_zor' if args.zor else ''}"
        fig.savefig(f"veri/simulasyon_{args.kaydet}_{ek}.png", dpi=90)
        return

    fig.canvas.mpl_connect("key_press_event", oynatici.tus)
    _animasyon = FuncAnimation(fig, oynatici.kare, interval=80, cache_frame_data=False)
    plt.show()


if __name__ == "__main__":
    main()
