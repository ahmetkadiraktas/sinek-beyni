"""Gösterimdeki görevler: her biri deneydeki bir testin aynısı (aynı CLIP vektörleri, bölme, koku dönüşümü).

Yeni görev eklemek: GOREVLER'e bir satır. Irk fotoğrafları yalnız gosterim/onbellek/ altına çıkarılır.
Veri yoksa görev listede "hazır değil" görünür ve yüklenmeye çalışılınca VeriYok (indirme komutuyla) verir.
Irk çiftlerinin CLIP vektörleri repoda; fotoğraflar (parquet) yoksa görev yine çalışır, resim yolu boş kalır.
"""
import errno
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KEDI_KOPEK = Path("veri/clip.npz")
PETS = Path("veri/pets/clip.npz")
PETS_FOTO = Path("gosterim/onbellek/pets_foto")
REELS = Path("veri/microlens/clip.npz")
REELS_ZIP = Path("veri/microlens/MicroLens-100k_covers.zip")
REELS_FOTO = Path("gosterim/onbellek/microlens_foto")
REELS_ALT_KUME = 2500  # gösterim akıcı kalsın diye; deney sonucu 9.870 videoyla (SONUCLAR.md 8)
PETS_PARQUET = Path("veri/pets/data")

# veri türü -> (gereken dosyalar, kullanıcıya gösterilecek çözüm)
GEREKEN = {
    "kedi_kopek": ((KEDI_KOPEK,), "python indir.py kedi-kopek"),
    "pets": ((PETS,), "python indir.py pets"),
    "reels": ((REELS, REELS_ZIP), "MicroLens-100k elle indirilmeli (lisansı yeniden dağıtımı yasaklıyor), bkz. VERI.md"),
}


class VeriYok(FileNotFoundError):
    """Görevin verisi yok; mesaj indirme komutunu içerir. FileNotFoundError olduğu için testlerde 'atlandı' sayılır."""

    def __init__(self, gorev: str, yol: Path, cozum: str):
        super().__init__(errno.ENOENT, f"'{gorev}' görevi için veri yok: {yol}. Çözüm: {cozum}", str(yol))
        self.gorev, self.cozum = gorev, cozum


@dataclass(frozen=True)
class Gorev:
    ad: str
    baslik: str
    siniflar: tuple   # (etiket 0 = kaç/ceza, etiket 1 = yaklaş/ödül)
    vektorler: np.ndarray
    etiketler: np.ndarray
    yollar: tuple     # sinek-beyni köküne göre fotoğraf yolları
    atla: int = 0     # zor mod: en bilgili ilk `atla` PCA kanalı kapalı


# ad -> (başlık, veri, ayrıntı)
GOREVLER = {
    "kedi-kopek": ("Kedi / köpek", "kedi_kopek", {"atla": 0}),
    "kedi-kopek-zor": ("Kedi / köpek · zor mod (1. kanal kapalı)", "kedi_kopek", {"atla": 1}),
    "pitbull-staffordshire": ("Pit bull / Staffordshire", "pets", {"cift": ("american pit bull terrier", "staffordshire bull terrier")}),
    "birman-ragdoll": ("Birman / Ragdoll", "pets", {"cift": ("Birman", "Ragdoll")}),
    "british-russian": ("British Shorthair / Russian Blue", "pets", {"cift": ("British Shorthair", "Russian Blue")}),
    "bengal-mau": ("Bengal / Egyptian Mau", "pets", {"cift": ("Bengal", "Egyptian Mau")}),
    "reels-kapak": ("Reels · kapaktan izlenme (MicroLens)", "reels", {"siniflar": ("tutmaz", "tutar")}),
}


def eksik_dosya(ad: str) -> Path | None:
    """Görevin eksik ilk dosyası; hepsi varsa None."""
    return next((y for y in GEREKEN[GOREVLER[ad][1]][0] if not y.exists()), None)


def _pets_fotograflari(satirlar: np.ndarray) -> tuple:
    """Seçilen satırların fotoğraflarını önbelleğe çıkar (bir kez). Parquet yoksa eksik fotoğrafın yolu ''."""
    yollar = [PETS_FOTO / f"{s}.jpg" for s in satirlar]
    eksik = [s for s, y in zip(satirlar, yollar) if not y.exists()]
    if eksik and not any(PETS_PARQUET.glob("*.parquet")):
        return tuple(str(y) if y.exists() else "" for y in yollar)
    if eksik:
        import pyarrow.parquet as pq
        from PIL import Image
        PETS_FOTO.mkdir(parents=True, exist_ok=True)
        tablo = pq.read_table(next(Path("veri/pets/data").glob("*.parquet")), columns=["image"])
        resimler = tablo.column("image")
        for s in eksik:
            Image.open(io.BytesIO(resimler[int(s)].as_py()["bytes"])).convert("RGB").save(PETS_FOTO / f"{s}.jpg", quality=88)
    return tuple(str(y) for y in yollar)


def _reels_kapaklari(ogeler: np.ndarray) -> tuple:
    """Seçilen videoların kapaklarını zip'ten önbelleğe çıkar (bir kez)."""
    yollar = [REELS_FOTO / f"{o}.jpg" for o in ogeler]
    eksik = [o for o, y in zip(ogeler, yollar) if not y.exists()]
    if eksik:
        import zipfile
        REELS_FOTO.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(REELS_ZIP) as arsiv:
            for o in eksik:
                (REELS_FOTO / f"{o}.jpg").write_bytes(arsiv.read(f"{o}.jpg"))
    return tuple(str(y) for y in yollar)


def _reels(baslik: str, ad: str) -> Gorev:
    """Deneydeki etiket (ay içi üst/alt %25 izlenme); her sınıftan eşit, rastgele 2.500'lük alt küme."""
    from deney_reels_kapak import etiketle
    d = np.load(REELS)
    secili, etiketler = etiketle(d["izlenme"], d["ilk_zaman_ms"])
    rng = np.random.default_rng(0)
    alt = np.sort(np.concatenate([rng.choice(np.flatnonzero(etiketler == e), REELS_ALT_KUME // 2, replace=False)
                                  for e in (0, 1)]))
    idx = secili[alt]
    return Gorev(ad, baslik, ("tutmaz", "tutar"), d["vektorler"][idx], etiketler[alt], _reels_kapaklari(d["oge"][idx]))


def gorev_yukle(ad: str) -> Gorev:
    baslik, kaynak, ayar = GOREVLER[ad]
    eksik = eksik_dosya(ad)
    if eksik is not None:
        raise VeriYok(ad, eksik, GEREKEN[kaynak][1])
    if kaynak == "reels":
        return _reels(baslik, ad)
    if kaynak == "kedi_kopek":
        d = np.load(KEDI_KOPEK)
        return Gorev(ad, baslik, ("kedi", "köpek"), d["vektorler"], d["etiketler"],
                     tuple(str(y) for y in d["yollar"]), ayar["atla"])
    from deney_irk import cift_verisi
    d = np.load(PETS)
    vektorler, etiketler = cift_verisi(d, ayar["cift"])
    adlar = list(d["irk_adlari"])
    secili = np.isin(d["irklar"], [adlar.index(a) for a in ayar["cift"]])
    return Gorev(ad, baslik, ayar["cift"], vektorler, etiketler, _pets_fotograflari(d["satir"][secili]))


def gorev_hazir(ad: str) -> bool:
    return eksik_dosya(ad) is None


def gorev_listesi() -> list[dict]:
    """Görevler; hazır olmayanlarda eksik dosya ve çözüm (indirme komutu)."""
    liste = []
    for ad, (b, kaynak, ayar) in GOREVLER.items():
        eksik = eksik_dosya(ad)
        liste.append({"ad": ad, "baslik": b, "siniflar": list(ayar.get("cift", ayar.get("siniflar", ("kedi", "köpek")))),
                      "hazir": eksik is None, "eksik": None if eksik is None else str(eksik),
                      "cozum": None if eksik is None else GEREKEN[kaynak][1]})
    return liste


def ilk_hazir_gorev() -> str | None:
    return next((ad for ad in GOREVLER if gorev_hazir(ad)), None)
