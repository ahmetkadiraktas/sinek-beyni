"""Oxford-IIIT Pet (37 ırk, CC BY-SA 4.0) fotoğraflarının CLIP vektörleri: bir kez hesaplanır, saklanır.

Kaynak: Hugging Face pcuenq/oxford-pets (veri/pets/data/*.parquet).
Çıktı: veri/pets/clip.npz (vektorler, irklar, irk_adlari, kopek_mi, satir) — fotoğraf gerekmeden deney yapılır.
"""
import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from clip_cikar import model_yukle

KAYNAK = next(Path("veri/pets/data").glob("*.parquet"))
CIKTI = Path("veri/pets/clip.npz")


@torch.no_grad()
def vektorler(model, on_isleme, resim_baytlari: list[bytes], aygit, parti=64) -> tuple[np.ndarray, np.ndarray]:
    """(vektörler, açılabilen satırlar): açılamayan fotoğraf atlanır."""
    sonuc, satirlar = [], []
    for bas in range(0, len(resim_baytlari), parti):
        grup = []
        for i, b in enumerate(resim_baytlari[bas:bas + parti], start=bas):
            try:
                grup.append(on_isleme(Image.open(io.BytesIO(b)).convert("RGB")))
                satirlar.append(i)
            except OSError:
                continue
        if grup:
            v = model.encode_image(torch.stack(grup).to(aygit))
            sonuc.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
    return np.concatenate(sonuc), np.array(satirlar)


def main():
    tablo = pq.read_table(KAYNAK)
    etiketler = tablo.column("label").to_pylist()
    kopek = np.array(tablo.column("dog").to_pylist())
    baytlar = [r["bytes"] for r in tablo.column("image").to_pylist()]
    adlar = sorted(set(etiketler))
    model, on_isleme, aygit = model_yukle()
    v, satir = vektorler(model, on_isleme, baytlar, aygit)
    irk = np.array([adlar.index(etiketler[i]) for i in satir])
    np.savez(CIKTI, vektorler=v.astype(np.float32), irklar=irk, irk_adlari=np.array(adlar, dtype=str),
             kopek_mi=kopek[satir], satir=satir)
    print(f"{len(satir)}/{len(baytlar)} fotoğraf, {len(adlar)} ırk -> {CIKTI} ({CIKTI.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
