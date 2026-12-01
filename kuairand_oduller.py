"""KuaiRand-Pure'dan telefon ödülleri: tab=1 izlenmelerinin izlenme oranı (izlenen / video süresi, en çok 3).

Çıktı: veri/kuairand/oduller.npz (rastgele, algoritma). Kaynak CSV'ler veri/kuairand/KuaiRand-Pure/data/.
"""
from pathlib import Path

import numpy as np
import pandas as pd

KAYNAK = Path("veri/kuairand/KuaiRand-Pure/data")
CIKTI = Path("veri/kuairand/oduller.npz")
TAVAN = 3.0
DOSYALAR = {"rastgele": "log_random_4_22_to_5_08_pure.csv", "algoritma": "log_standard_4_22_to_5_08_pure.csv"}


def izlenme_orani(log: pd.DataFrame) -> np.ndarray:
    log = log[log["tab"] == 1]
    return (log["play_time_ms"] / log["duration_ms"].clip(lower=1)).clip(upper=TAVAN).to_numpy(np.float32)


def main() -> None:
    oduller = {ad: izlenme_orani(pd.read_csv(KAYNAK / dosya)) for ad, dosya in DOSYALAR.items()}
    np.savez_compressed(CIKTI, **oduller)
    for ad, o in oduller.items():
        print(ad, len(o), "ortalama", round(float(o.mean()), 4), "std", round(float(o.std()), 4))


if __name__ == "__main__":
    main()
