"""Gösterim için KC şekli: FlyWire sinaps koordinatlarından her sağ KC'nin girdi (calyx) ve çıktı (lob) sinapsları.

Yalnız görsel içindir; deney verisine dokunmaz. Çıktı: gosterim/onbellek/kc_sinaps.npz
Kullanım (sinek-beyni klasöründen): .venv/bin/python -m gosterim.kc_sekli
"""
from pathlib import Path

import numpy as np
import pandas as pd

KAYNAK = Path("veri/flywire/synapse_coordinates.csv.gz")
CIKTI = Path("gosterim/onbellek/kc_sinaps.npz")
PARCA = 4_000_000


def kc_kimlikleri() -> np.ndarray:
    from flywire import noronlar
    g = noronlar(pd.read_csv("veri/flywire/classification.csv.gz"),
                 pd.read_csv("veri/flywire/consolidated_cell_types.csv.gz"))
    return g["kc"]["root_id"].to_numpy()


def parcalari_ayikla(kcler: np.ndarray, ornek_basi=40, tohum=0) -> dict:
    """Her KC için en çok `ornek_basi` girdi ve çıktı sinapsı (rezervuar örneklemesi yerine parça başına rastgele)."""
    kc_kume = set(kcler.tolist())
    rng = np.random.default_rng(tohum)
    girdi, cikti = [], []
    son_pre = son_post = None
    for parca in pd.read_csv(KAYNAK, chunksize=PARCA):
        # boş kimlik satırları bir önceki sinaps çiftine aittir
        if son_pre is not None and pd.isna(parca["pre_root_id"].iloc[0]):
            parca.loc[parca.index[0], ["pre_root_id", "post_root_id"]] = [son_pre, son_post]
        parca[["pre_root_id", "post_root_id"]] = parca[["pre_root_id", "post_root_id"]].ffill()
        son_pre, son_post = parca["pre_root_id"].iloc[-1], parca["post_root_id"].iloc[-1]
        pre, post = parca["pre_root_id"].astype("int64"), parca["post_root_id"].astype("int64")
        for maske, kimlik, hedef in ((post.isin(kc_kume), post, girdi), (pre.isin(kc_kume), pre, cikti)):
            secili = parca[maske]
            if len(secili):
                secili = secili.assign(kc=kimlik[maske].values).sample(frac=1, random_state=int(rng.integers(1e9)))
                hedef.append(secili.groupby("kc").head(ornek_basi)[["kc", "x", "y", "z"]])
    birlestir = lambda liste: pd.concat(liste).groupby("kc").head(ornek_basi) if liste else pd.DataFrame()
    return {"girdi": birlestir(girdi), "cikti": birlestir(cikti)}


def main():
    kcler = kc_kimlikleri()
    sonuc = parcalari_ayikla(kcler)
    sira = {k: i for i, k in enumerate(kcler)}
    kayit = {}
    for ad, df in sonuc.items():
        kayit[f"{ad}_kc"] = df["kc"].map(sira).to_numpy(np.int32)
        kayit[f"{ad}_xyz"] = (df[["x", "y", "z"]].to_numpy(np.float32) / 1000)  # nm -> µm
        print(f"{ad}: {len(df)} sinaps, {df['kc'].nunique()} KC")
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CIKTI, **kayit)
    print(f"kaydedildi: {CIKTI}")


if __name__ == "__main__":
    main()
