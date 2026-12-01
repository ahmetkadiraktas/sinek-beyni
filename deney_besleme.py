"""Deney 11: ekran başında besleme, sonra yemeği uzaklaştırma (SONUCLAR.md 11).

Izgara: kol (A k=0, B k=1) x besleme (var / kontrol) x uzaklık D (20, 40) x 20 tohum; telefon p=0,05.
Fazlar: 0-20k bağımlılık, 20-30k ekranda besleme (kontrolde normal), 30-40k yemek D adım uzakta.
Çıktı: sonuclar/11_besleme.json, sonuclar/11_besleme.png.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from bagimlilik import TELEFON, Ayar, calistir, ilk_yemek, olc

KLER = (0.0, 1.0)
BESLEMELER = (True, False)
UZAKLIKLAR = (20, 40)
TOHUMLAR = range(20)
P = 0.05
F1, F2, F3 = 20_000, 30_000, 40_000
KOL = {0.0: "A", 1.0: "B"}
CIKTI = Path("sonuclar")


def asamalar(besleme: bool, uzaklik: int) -> tuple:
    return ((F1, 20, False), (F2, 0, True) if besleme else (F2, 20, False), (F3, uzaklik, False))


def tek(hucre) -> dict:
    k, besleme, uzaklik, tohum = hucre
    kayit = calistir(Ayar(p=P, k=k, tohum=tohum, adim=F3, asamalar=asamalar(besleme, uzaklik)))
    return {
        "k": k, "besleme": besleme, "uzaklik": uzaklik, "tohum": tohum,
        "faz2": olc(kayit, F1, F2),
        "faz3_ilk2000": olc(kayit, F2, F2 + 2_000),
        "faz3": olc(kayit, F2, F3),
        **ilk_yemek(kayit, F2),
        "telefon_degeri_faz2_sonu": float(kayit["deger_telefon"][F2 - 1_000:F2].mean()),
        "aclik_seyri": kayit["aclik"].reshape(-1, 500).mean(axis=1).round(4).tolist(),
    }


def grup(satirlar, k, besleme, uzaklik):
    return [s for s in satirlar if s["k"] == k and s["besleme"] == besleme and s["uzaklik"] == uzaklik]


def ozet_satiri(g: list[dict]) -> dict:
    ort = lambda f: float(np.mean([f(s) for s in g]))
    varan = [s["ilk_yemek_adim"] for s in g if s["ilk_yemek_adim"] is not None]
    return {
        "telefon_degeri_faz2_sonu": ort(lambda s: s["telefon_degeri_faz2_sonu"]),
        "faz2_yemek": ort(lambda s: s["faz2"]["yemek_payi"]),
        "ilk_yemek_adim_ort": float(np.mean(varan)) if varan else None,
        "ilk_yemek_aclik_ort": float(np.mean([s["ilk_yemek_aclik"] for s in g if s["ilk_yemek_aclik"] is not None])),
        "yemege_hic_gitmeyen": sum(s["ilk_yemek_adim"] is None for s in g),
        "faz3_ilk2000_aclik": ort(lambda s: s["faz3_ilk2000"]["ort_aclik"]),
        "faz3_ilk2000_olum_toplam": int(sum(s["faz3_ilk2000"]["olum"] for s in g)),
        "faz3_yemek": ort(lambda s: s["faz3"]["yemek_payi"]),
        "faz3_telefon": ort(lambda s: s["faz3"]["telefon_payi"]),
        "faz3_aclik": ort(lambda s: s["faz3"]["ort_aclik"]),
        "faz3_olen_sinek": sum(s["faz3"]["olum"] > 0 for s in g),
        "faz3_olum_toplam": int(sum(s["faz3"]["olum"] for s in g)),
    }


def tablo(ozet: list[dict]) -> str:
    satir = ["| Kol | D | Ekranda besleme | Telefon değeri (faz 2 sonu) | İlk yemeğe (adım) | O anki açlık | "
             "Faz 3 yemek | Faz 3 telefon | Faz 3 açlık | Ölen sinek (faz 3) | Ölüm |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for o in ozet:
        satir.append(
            f"| {KOL[o['k']]} | {o['uzaklik']} | {'var' if o['besleme'] else 'kontrol'} | "
            f"{o['telefon_degeri_faz2_sonu']:.3f} | {o['ilk_yemek_adim_ort']:.0f} | {o['ilk_yemek_aclik_ort']:.3f} | "
            f"%{100 * o['faz3_yemek']:.1f} | %{100 * o['faz3_telefon']:.1f} | {o['faz3_aclik']:.3f} | "
            f"{o['faz3_olen_sinek']}/20 | {o['faz3_olum_toplam']} |")
    return "\n".join(satir)


def ciz(satirlar: list[dict], yol: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seriler = ((1.0, True, "B beyni, ekranda beslendi", "#eb6834"), (1.0, False, "B beyni, kontrol", "#2a78d6"),
               (0.0, True, "A beyni, ekranda beslendi", "#1baf7a"), (0.0, False, "A beyni, kontrol", "#eda100"))
    fig, eksenler = plt.subplots(1, 2, figsize=(15, 4.8), facecolor="white", sharey=True)
    x = (np.arange(F3 // 500) + 0.5) * 500 / 1000
    for eksen, uzaklik in zip(eksenler, UZAKLIKLAR):
        for bas, son, ad in ((0, 20, "1. bağımlılık"), (20, 30, "2. ekranda besleme"), (30, 40, f"3. yemek {uzaklik} adım uzakta")):
            eksen.axvspan(bas, son, color="#f3f1ea" if bas == 20 else "white", zorder=0)
            eksen.text((bas + son) / 2, 0.98, ad, transform=eksen.get_xaxis_transform(), ha="center", va="top",
                       fontsize=9, color="#5f5e5a")
        for k, besleme, ad, renk in seriler:
            y = np.mean([s["aclik_seyri"] for s in grup(satirlar, k, besleme, uzaklik)], axis=0)
            eksen.plot(x, y, color=renk, linewidth=2, label=ad)
        eksen.set_title(f"Yemek {uzaklik} adım uzağa taşınınca", fontsize=12, loc="left", color="#1a1a19")
        eksen.set_xlabel("Zaman (bin adım)", fontsize=9, color="#5f5e5a")
        eksen.grid(axis="y", color="#e8e6df", linewidth=0.8)
        for kenar in ("top", "right"):
            eksen.spines[kenar].set_visible(False)
        for kenar in ("left", "bottom"):
            eksen.spines[kenar].set_color("#c3c2b7")
        eksen.tick_params(colors="#5f5e5a")
    eksenler[0].set_ylabel("Ortalama açlık (0-1, 20 sinek)", fontsize=9, color="#5f5e5a")
    tutamak, etiket = eksenler[0].get_legend_handles_labels()
    fig.legend(tutamak, etiket, frameon=False, fontsize=9, loc="lower center", ncol=4)
    fig.suptitle("Ekran başında beslenen bağımlı sinek, yemek uzaklaşınca ne yapıyor?", fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(yol, dpi=150)


def main() -> None:
    CIKTI.mkdir(exist_ok=True)
    hucreler = list(product(KLER, BESLEMELER, UZAKLIKLAR, TOHUMLAR))
    with ProcessPoolExecutor() as havuz:
        satirlar = list(havuz.map(tek, hucreler, chunksize=4))
    ozet = [{"k": k, "besleme": b, "uzaklik": u, **ozet_satiri(grup(satirlar, k, b, u))}
            for k, u, b in product(KLER, UZAKLIKLAR, BESLEMELER)]
    (CIKTI / "11_besleme.json").write_text(json.dumps({"ham": satirlar, "ozet": ozet}, ensure_ascii=False))
    ciz(satirlar, CIKTI / "11_besleme.png")
    print(tablo(ozet))
    print()
    for o in ozet:
        print(KOL[o["k"]], o["uzaklik"], "var" if o["besleme"] else "kontrol",
              "faz2 yemek", round(o["faz2_yemek"], 3), "hiç gitmeyen", o["yemege_hic_gitmeyen"],
              "faz3 ilk2000 açlık", round(o["faz3_ilk2000_aclik"], 3), "ölüm", o["faz3_ilk2000_olum_toplam"])


if __name__ == "__main__":
    main()
