"""Repoda olmayan veriyi indirir ve hazırlar (depo kökünden çalıştırılır). Ayrıntı ve lisanslar: VERI.md.

    python indir.py kedi-kopek   # microsoft/cats_vs_dogs (~722 MB parquet) -> veri/kedi, veri/kopek, veri/clip.npz
    python indir.py pets         # Oxford-IIIT Pet parquet (~234 MB) -> veri/pets/data (gösterimdeki fotoğraflar için)
    python indir.py kuairand     # KuaiRand-Pure (~47 MB) -> veri/kuairand/KuaiRand-Pure (oduller.npz'yi yeniden üretmek için)
    python indir.py flywire      # giriş gerektirir: yalnız adımları yazar

Hugging Face dosyaları deneyde kullanılan sürüme sabitlenir ve SHA-256 ile denetlenir; KuaiRand MD5 ile.
kedi-kopek hazırlığı CLIP ister (torch, open_clip_torch; ilk kullanımda ~605 MB model ağırlığı iner).
Repodaki türev dosyalar (veri/pets/clip.npz, veri/kuairand/oduller.npz) üzerine yazılmaz; yeniden üretmek
için yazdırılan komutu elle çalıştırın.
"""
import argparse
import hashlib
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

HF = {
    "kedi-kopek": {
        "repo": "microsoft/cats_vs_dogs", "surum": "b5ae3589204019bc2cc97e99e4914a54589333ef", "klasor": "veri/hf",
        "sha256": {"data/train-00000-of-00002.parquet": "d2a40bc460fc9ac12a4a0edbe44476cbed5dd0829a8cbc08af9bcbbea5cc9620",
                   "data/train-00001-of-00002.parquet": "568276cea0e7ee4173847ab3db33d3b64c3ec8fd061e2f3b336d0f48d791421e"},
    },
    "pets": {  # deneyde pcuenq/oxford-pets adıyla indirildi; Hugging Face bu adı buraya yönlendiriyor
        "repo": "enterprise-explorers/oxford-pets", "surum": "2c628097f293a86bdba429379dbb91c0952415eb",
        "klasor": "veri/pets",
        "sha256": {"data/train-00000-of-00001-ecc2afb43dedd5e0.parquet":
                   "1f890caead713365ad9ba5bb07c4e8d7c5148ce88f4431b5d228e3636154cd5d"},
    },
}
KUAIRAND = {"adres": "https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz",
            "md5": "0820331067a3784d9691136f772b35a7", "klasor": "veri/kuairand"}
SONRA = {
    "kedi-kopek": [["veri_hazirla.py"], ["clip_cikar.py"]],
    "pets": [],
    "kuairand": [],
}
YENIDEN_URET = {
    "pets": "python pets_clip.py      # veri/pets/clip.npz'yi yeniden hesaplar (CLIP gerekir; repodakinin üzerine yazar)",
    "kuairand": "python kuairand_oduller.py   # veri/kuairand/oduller.npz'yi yeniden hesaplar (repodakinin üzerine yazar)",
}
FLYWIRE = """FlyWire verisi giriş ve kullanım şartlarının kabulünü gerektirir; otomatik indirilmez.
1. https://codex.flywire.ai adresinde oturum açın, Download bölümünden FAFB v783 sürümünün
   classification.csv.gz, consolidated_cell_types.csv.gz ve connections_princeton.csv.gz dosyalarını
   (3D gösterim yapısı için ayrıca coordinates.csv.gz) veri/flywire/ içine koyun.
2. python flywire.py   # veri/flywire/mb_sag.npz'yi yeniden üretir (repodakinin üzerine yazar)
Lisans: CC BY-NC 4.0 (FlyWire kılavuzu); ayrıntı VERI.md ve veri/LICENSE-DATA.md."""


def sha256(yol: Path) -> str:
    h = hashlib.sha256()
    with yol.open("rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def md5(yol: Path) -> str:
    h = hashlib.md5()
    with yol.open("rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def denetle(kok: Path, beklenen: dict, ozet=sha256) -> list[str]:
    """Özeti beklenenden farklı ya da eksik dosyaların listesi (boşsa hepsi tamam)."""
    return [ad for ad, deger in beklenen.items() if not (kok / ad).is_file() or ozet(kok / ad) != deger]


def hf_indir(ayar: dict) -> None:
    from huggingface_hub import hf_hub_download
    kok = Path(ayar["klasor"])
    for ad in denetle(kok, ayar["sha256"]):
        print(f"indiriliyor: {ayar['repo']}/{ad}", flush=True)
        hf_hub_download(ayar["repo"], ad, repo_type="dataset", revision=ayar["surum"], local_dir=kok)
    hatali = denetle(kok, ayar["sha256"])
    if hatali:
        raise SystemExit(f"SHA-256 tutmadı: {hatali} (dosyayı silip yeniden deneyin)")
    print(f"tamam: {kok} (SHA-256 denetlendi)")


def kuairand_indir(ayar: dict = KUAIRAND) -> None:
    kok = Path(ayar["klasor"])
    kok.mkdir(parents=True, exist_ok=True)
    arsiv = kok / "KuaiRand-Pure.tar.gz"
    if not arsiv.is_file() or md5(arsiv) != ayar["md5"]:
        print(f"indiriliyor: {ayar['adres']}", flush=True)
        urllib.request.urlretrieve(ayar["adres"], arsiv)
    if md5(arsiv) != ayar["md5"]:
        raise SystemExit(f"MD5 tutmadı: {arsiv}")
    with tarfile.open(arsiv) as tar:
        tar.extractall(kok, filter="data")
    print(f"tamam: {kok / 'KuaiRand-Pure'} (MD5 denetlendi)")


def komutlar(hedef: str) -> list[list[str]]:
    """İndirmeden sonra çalışacak hazırlık komutları (aynı Python ile)."""
    return [[sys.executable, *betik] for betik in SONRA.get(hedef, [])]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hedef", choices=["kedi-kopek", "pets", "kuairand", "flywire"])
    hedef = ap.parse_args(argv).hedef
    if hedef == "flywire":
        print(FLYWIRE)
        return
    if hedef in HF:
        hf_indir(HF[hedef])
    else:
        kuairand_indir()
    for komut in komutlar(hedef):
        print("çalışıyor:", " ".join(komut[1:]), flush=True)
        subprocess.run(komut, check=True)
    if hedef in YENIDEN_URET:
        print("isteğe bağlı:", YENIDEN_URET[hedef])


if __name__ == "__main__":
    main()
