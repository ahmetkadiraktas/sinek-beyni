"""Aşama 4.2a: FlyWire tablolarından sağ mushroom body devresini çıkar.

- PN -> KC: her KC'ye her glomerülden gelen sinaps sayısı (uniglomerüler PN'ler glomerüle toplanır).
- KC -> MBON: sinaps sayısı.
- MBON grubu veriden: PAM (ödül) girdisi baskınsa "kac" (ödül onu zayıflatır), PPL1 (ceza) baskınsa "yaklas".
Çıktı: veri/flywire/mb_sag.npz
"""
from pathlib import Path

import numpy as np
import pandas as pd

KLASOR = Path("veri/flywire")


def noronlar(siniflar: pd.DataFrame, tipler: pd.DataFrame, taraf="right") -> dict[str, pd.DataFrame]:
    """Taraftaki KC, uniglomerüler PN, MBON, PAM ve PPL1 hücreleri (root_id'ye göre sıralı)."""
    d = siniflar.merge(tipler[["root_id", "primary_type"]], on="root_id", how="left")
    d = d[d["side"] == taraf]
    tip = d["primary_type"].fillna("")
    secim = {
        "kc": d["class"] == "Kenyon_Cell",
        "pn": (d["class"] == "ALPN") & (d["sub_class"] == "uniglomerular"),
        "mbon": d["class"] == "MBON",
        "pam": (d["class"] == "DAN") & tip.str.startswith("PAM"),
        "ppl1": (d["class"] == "DAN") & tip.str.startswith("PPL1"),
    }
    gruplar = {ad: d[m].sort_values("root_id").reset_index(drop=True) for ad, m in secim.items()}
    gruplar["pn"] = gruplar["pn"].assign(glomerul=gruplar["pn"]["primary_type"].str.split("_").str[0])
    return gruplar


def sinaps_matrisi(baglar: pd.DataFrame, oncesi: pd.Series, sonrasi: pd.Series) -> np.ndarray:
    """(len(sonrasi), len(oncesi)) matris: sonrasi[i] hücresine oncesi[j] hücresinden gelen toplam sinaps."""
    on_sira = pd.Series(np.arange(len(oncesi)), index=oncesi.values)
    son_sira = pd.Series(np.arange(len(sonrasi)), index=sonrasi.values)
    b = baglar[baglar["pre_root_id"].isin(on_sira.index) & baglar["post_root_id"].isin(son_sira.index)]
    b = b.groupby(["post_root_id", "pre_root_id"], as_index=False)["syn_count"].sum()
    matris = np.zeros((len(sonrasi), len(oncesi)), dtype=np.float32)
    np.add.at(matris, (son_sira[b["post_root_id"]].values, on_sira[b["pre_root_id"]].values), b["syn_count"].values)
    return matris


def glomerule_topla(pn_kc: np.ndarray, glomeruller: pd.Series) -> tuple[np.ndarray, list[str]]:
    """PN sütunlarını glomerül başına topla."""
    adlar = sorted(glomeruller.unique())
    sutunlar = [pn_kc[:, (glomeruller == g).values].sum(axis=1) for g in adlar]
    return np.column_stack(sutunlar), adlar


def mbon_gruplari(pam_mbon: np.ndarray, ppl1_mbon: np.ndarray) -> np.ndarray:
    """Her MBON için toplam PAM ve PPL1 girdisi -> 'kac' / 'yaklas' / 'notr' (hiç DAN girdisi yok)."""
    pam, ppl1 = pam_mbon.sum(axis=1), ppl1_mbon.sum(axis=1)
    return np.where(pam + ppl1 == 0, "notr", np.where(pam > ppl1, "kac", "yaklas"))


def mb_cikar(siniflar, tipler, baglar, taraf="right") -> dict:
    g = noronlar(siniflar, tipler, taraf)
    pn_kc, glomeruller = glomerule_topla(sinaps_matrisi(baglar, g["pn"]["root_id"], g["kc"]["root_id"]),
                                         g["pn"]["glomerul"])
    return {
        "pn_kc": pn_kc,
        "kc_mbon": sinaps_matrisi(baglar, g["kc"]["root_id"], g["mbon"]["root_id"]).T,
        "mbon_grup": mbon_gruplari(sinaps_matrisi(baglar, g["pam"]["root_id"], g["mbon"]["root_id"]),
                                   sinaps_matrisi(baglar, g["ppl1"]["root_id"], g["mbon"]["root_id"])),
        "mbon_tip": g["mbon"]["primary_type"].fillna("?").to_numpy(dtype=str),
        "kc_tip": g["kc"]["primary_type"].fillna("?").to_numpy(dtype=str),
        "glomeruller": np.array(glomeruller, dtype=str),
    }


def main():
    siniflar = pd.read_csv(KLASOR / "classification.csv.gz")
    tipler = pd.read_csv(KLASOR / "consolidated_cell_types.csv.gz")
    baglar = pd.read_csv(KLASOR / "connections_princeton.csv.gz",
                         usecols=["pre_root_id", "post_root_id", "syn_count"])
    mb = mb_cikar(siniflar, tipler, baglar)
    np.savez(KLASOR / "mb_sag.npz", **mb)

    pn_kc, kc_mbon = mb["pn_kc"], mb["kc_mbon"]
    print(f"PN->KC: {pn_kc.shape}, toplam sinaps {int(pn_kc.sum())}, "
          f"KC başına glomerül ort. {(pn_kc > 0).sum(axis=1).mean():.1f}, PN girdisiz KC {(pn_kc.sum(axis=1) == 0).sum()}")
    print(f"KC->MBON: {kc_mbon.shape}, toplam sinaps {int(kc_mbon.sum())}")
    for grup in ("kac", "yaklas", "notr"):
        tipler_ = sorted(set(mb["mbon_tip"][mb["mbon_grup"] == grup]))
        print(f"{grup}: {int((mb['mbon_grup'] == grup).sum())} MBON -> {', '.join(tipler_)}")


if __name__ == "__main__":
    main()
