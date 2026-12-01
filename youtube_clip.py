"""YouTube kanalı thumbnail'larının CLIP vektörleri + izlenme, tarih. Bir kez hesaplanır.

Girdi: veri/youtube/<kanal>/videolar.csv + thumbs/ (youtube_topla.py çıktısı)
Çıktı: veri/youtube/<kanal>/clip.npz (vektorler, id, izlenme, tarih (YYYY-MM-DD), baslik)

Kullanım: .venv/bin/python youtube_clip.py orkunisitmak
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from clip_cikar import model_yukle, vektorler

KOK = Path("veri/youtube")


def main(kanal: str):
    klasor = KOK / kanal
    d = pd.read_csv(klasor / "videolar.csv").dropna(subset=["izlenme", "yukleme_tarihi"])
    d = d[[(klasor / t).exists() for t in d["thumbnail"]]].reset_index(drop=True)
    model, on_isleme, aygit = model_yukle()
    v = vektorler(model, on_isleme, [klasor / t for t in d["thumbnail"]], aygit)
    np.savez(klasor / "clip.npz", vektorler=v.astype(np.float32), id=d["id"].to_numpy(str),
             izlenme=d["izlenme"].to_numpy(np.int64), tarih=d["yukleme_tarihi"].to_numpy(str),
             baslik=d["baslik"].fillna("").to_numpy(str))
    print(f"{len(d)} thumbnail -> {klasor / 'clip.npz'} (aygıt {aygit})")


if __name__ == "__main__":
    main(sys.argv[1])
