"""Aşama 3.1: microsoft/cats_vs_dogs setinden dengeli alt küme çıkar.

Çıktı: veri/kedi/*.jpg, veri/kopek/*.jpg ve veri/ornekler.jpg (göz kontrolü için tablo).
"""
import io
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

KAYNAK = Path("veri/hf/data")
HEDEF = Path("veri")
SINIFLAR = {0: "kedi", 1: "kopek"}


def satirlar() -> list[tuple[int, bytes]]:
    tablolar = [pq.read_table(p) for p in sorted(KAYNAK.glob("*.parquet"))]
    return [
        (etiket, resim["bytes"])
        for t in tablolar
        for etiket, resim in zip(t.column("labels").to_pylist(), t.column("image").to_pylist())
    ]


def acilabilir(veri: bytes) -> bool:
    try:
        Image.open(io.BytesIO(veri)).convert("RGB")
        return True
    except OSError:
        return False


def sec(tum: list[tuple[int, bytes]], sinif_basina: int, tohum: int) -> dict[int, list[bytes]]:
    rng = np.random.default_rng(tohum)

    def sinif_sec(etiket):
        aday = [b for e, b in tum if e == etiket]
        sira = rng.permutation(len(aday))
        return list(islice((aday[i] for i in sira if acilabilir(aday[i])), sinif_basina))

    return {etiket: sinif_sec(etiket) for etiket in SINIFLAR}


def kaydet(secim: dict[int, list[bytes]]) -> None:
    for etiket, resimler in secim.items():
        klasor = HEDEF / SINIFLAR[etiket]
        klasor.mkdir(parents=True, exist_ok=True)
        for i, veri in enumerate(resimler):
            Image.open(io.BytesIO(veri)).convert("RGB").save(klasor / f"{i:04d}.jpg", quality=90)


def ornek_tablosu(secim: dict[int, list[bytes]], adet=8, kenar=128) -> Image.Image:
    tablo = Image.new("RGB", (adet * kenar, len(secim) * kenar), "white")
    for satir, resimler in enumerate(secim.values()):
        for sutun, veri in enumerate(resimler[:adet]):
            kucuk = Image.open(io.BytesIO(veri)).convert("RGB").resize((kenar, kenar))
            tablo.paste(kucuk, (sutun * kenar, satir * kenar))
    return tablo


def main(sinif_basina=500, tohum=0):
    tum = satirlar()
    secim = sec(tum, sinif_basina, tohum)
    kaydet(secim)
    ornek_tablosu(secim).save(HEDEF / "ornekler.jpg")
    for etiket, resimler in secim.items():
        print(f"{SINIFLAR[etiket]}: {len(resimler)} fotoğraf (havuz: {sum(e == etiket for e, _ in tum)})")


if __name__ == "__main__":
    main()
