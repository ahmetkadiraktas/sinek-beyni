"""Deney 10: Reels bağımlısı sinek, ana deney (SONUCLAR.md 10).

Izgara: ikramiye olasılığı p (1 = belirsizlik yok) x dopamin kolu k (0 = yalnız tahmin hatası,
0,5 ve 1 = ek belirsizlik dopamini) x 20 tohum. Telefonun ortalama ödülü her hücrede 0,2.
Ölçüm: son 10.000 adım. Çıktı: sonuclar/10_bagimlilik.json, sonuclar/10_bagimlilik.png,
örnek iz (3D gösterim için) sonuclar/10_ornek_iz.npz.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from bagimlilik import Ayar, calistir, olc

PLER = (1.0, 0.5, 0.2, 0.05)
KLER = (0.0, 0.5, 1.0)
TOHUMLAR = range(20)
OLCUTLER = ("yemek_payi", "telefon_payi", "yol_payi", "ort_aclik", "ac_telefon_payi", "olum")
KOL_ADI = {0.0: "A: yalnız tahmin hatası", 0.5: "B: + belirsizlik dopamini (k=0,5)",
           1.0: "B: + belirsizlik dopamini (k=1)"}
RENK = {0.0: "#2a78d6", 0.5: "#eb6834", 1.0: "#1baf7a"}  # dataviz varsayılan kategorik 1-3
CIKTI = Path("sonuclar")


def tek(hucre) -> dict:
    p, k, tohum = hucre
    ayar = Ayar(p=p, k=k, tohum=tohum)
    return {"p": p, "k": k, "tohum": tohum, **olc(calistir(ayar), ayar.adim - ayar.olcum, ayar.adim)}


def ozetle(satirlar: list[dict]) -> list[dict]:
    ozet = []
    for p, k in product(PLER, KLER):
        grup = [s for s in satirlar if s["p"] == p and s["k"] == k]
        ozet.append({"p": p, "k": k, **{
            o: {"ort": float(np.mean([s[o] for s in grup])), "std": float(np.std([s[o] for s in grup]))}
            for o in OLCUTLER}})
    return ozet


def tablo(ozet: list[dict]) -> str:
    satir = ["| p (ikramiye) | kol | yemek | telefon | yol | ort. açlık | aç halde telefon | ölüm |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    yuzde = lambda d: f"%{100 * d['ort']:.1f}"
    for o in ozet:
        satir.append(f"| {o['p']} | {KOL_ADI[o['k']]} | {yuzde(o['yemek_payi'])} | {yuzde(o['telefon_payi'])} | "
                     f"{yuzde(o['yol_payi'])} | {o['ort_aclik']['ort']:.3f} | {yuzde(o['ac_telefon_payi'])} | "
                     f"{o['olum']['ort']:.2f} |")
    return "\n".join(satir)


def ciz(ozet: list[dict], yol: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    olcutler = (("yemek_payi", "Yemekte geçen zaman", True), ("telefon_payi", "Telefonda geçen zaman", True),
                ("ort_aclik", "Ortalama açlık (0-1)", False))
    fig, eksenler = plt.subplots(1, 3, figsize=(15, 4.6), facecolor="white")
    x = np.arange(len(PLER))
    for eksen, (o, baslik, yuzde) in zip(eksenler, olcutler):
        for k in KLER:
            satir = [next(s for s in ozet if s["p"] == p and s["k"] == k)[o] for p in PLER]
            y = np.array([s["ort"] for s in satir]) * (100 if yuzde else 1)
            e = np.array([s["std"] for s in satir]) * (100 if yuzde else 1)
            eksen.fill_between(x, y - e, y + e, color=RENK[k], alpha=0.12, linewidth=0)
            eksen.plot(x, y, color=RENK[k], linewidth=2, marker="o", markersize=8,
                       markeredgecolor="white", markeredgewidth=2, label=KOL_ADI[k])
        eksen.set_title(baslik, fontsize=12, color="#1a1a19", loc="left")
        eksen.set_xticks(x, ["yok\n(her seferinde 0,2)", "p=0,5", "p=0,2", "p=0,05\n(ikramiye 2,1)"], fontsize=9)
        eksen.set_xlabel("Belirsizlik (ortalama hep 0,2)", fontsize=9, color="#5f5e5a")
        eksen.grid(axis="y", color="#e8e6df", linewidth=0.8)
        for kenar in ("top", "right"):
            eksen.spines[kenar].set_visible(False)
        for kenar in ("left", "bottom"):
            eksen.spines[kenar].set_color("#c3c2b7")
        eksen.tick_params(colors="#5f5e5a")
        if yuzde:
            eksen.yaxis.set_major_formatter(lambda v, _: f"%{v:.0f}")
    eksenler[0].legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle("Reels bağımlısı sinek: telefon belirsizleşince yemek ne oluyor? (20 tohum, ±1 std)",
                 fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)


def main() -> None:
    CIKTI.mkdir(exist_ok=True)
    hucreler = list(product(PLER, KLER, TOHUMLAR))
    with ProcessPoolExecutor() as havuz:
        satirlar = list(havuz.map(tek, hucreler, chunksize=4))
    ozet = ozetle(satirlar)
    (CIKTI / "10_bagimlilik.json").write_text(json.dumps({"ham": satirlar, "ozet": ozet}, ensure_ascii=False, indent=1))
    ciz(ozet, CIKTI / "10_bagimlilik.png")
    ornek = calistir(Ayar(p=0.05, k=1.0, tohum=0))
    np.savez_compressed(CIKTI / "10_ornek_iz.npz", **ornek)
    print(tablo(ozet))


if __name__ == "__main__":
    main()
