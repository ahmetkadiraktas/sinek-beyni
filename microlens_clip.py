"""MicroLens-100k kapak fotoğraflarının CLIP vektörleri + izlenme, beğeni, ilk izlenme zamanı. Bir kez hesaplanır.

Kaynak: recsys.westlake.edu.cn/MicroLens-100k-Dataset (kapaklar zip'ten açılmadan okunur).
İlk izlenme zamanı: videonun en erken etkileşim zamanı (yükleme tarihi yok; yerine kullanılır).
Çıktı: veri/microlens/clip.npz (vektorler, oge, izlenme, begeni, ilk_zaman_ms, baslik)
"""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from clip_cikar import model_yukle

KLASOR = Path("veri/microlens")


def meta() -> pd.DataFrame:
    sayilar = pd.read_csv(KLASOR / "MicroLens-100k_likes_and_views.txt", sep="\t", header=None,
                          names=["oge", "begeni", "izlenme"])
    ilk = pd.read_csv(KLASOR / "MicroLens-100k_pairs.csv").groupby("item")["timestamp"].min().rename("ilk_zaman_ms")
    baslik = pd.read_csv(KLASOR / "MicroLens-100k_title_en.csv", header=None, names=["oge", "baslik"],
                         on_bad_lines="skip", quotechar='"')
    return sayilar.merge(ilk, left_on="oge", right_index=True, how="left").merge(baslik, on="oge", how="left")


@torch.no_grad()
def vektorler(model, on_isleme, arsiv: zipfile.ZipFile, ogeler, aygit, parti=64) -> tuple[np.ndarray, list]:
    sonuc, tamam = [], []
    for bas in range(0, len(ogeler), parti):
        grup = []
        for oge in ogeler[bas:bas + parti]:
            try:
                with arsiv.open(f"{oge}.jpg") as f:
                    grup.append(on_isleme(Image.open(f).convert("RGB")))
                tamam.append(oge)
            except (KeyError, OSError):
                continue
        if grup:
            v = model.encode_image(torch.stack(grup).to(aygit))
            sonuc.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
    return np.concatenate(sonuc), tamam


def main():
    m = meta()
    model, on_isleme, aygit = model_yukle()
    with zipfile.ZipFile(KLASOR / "MicroLens-100k_covers.zip") as arsiv:
        v, tamam = vektorler(model, on_isleme, arsiv, m["oge"].tolist(), aygit)
    m = m.set_index("oge").loc[tamam].reset_index()
    np.savez(KLASOR / "clip.npz", vektorler=v.astype(np.float32), oge=m["oge"].to_numpy(),
             izlenme=m["izlenme"].to_numpy(), begeni=m["begeni"].to_numpy(),
             ilk_zaman_ms=m["ilk_zaman_ms"].fillna(-1).to_numpy(np.int64), baslik=m["baslik"].fillna("").to_numpy(str))
    print(f"{len(tamam)} kapak -> {KLASOR / 'clip.npz'}")


if __name__ == "__main__":
    main()
