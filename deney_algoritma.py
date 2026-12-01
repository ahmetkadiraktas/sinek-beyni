"""Deney 12: algoritma telefonu, KuaiRand oranlarıyla 10 ve 11'in tekrarı (SONUCLAR.md 12).

12a: 5 telefon x kol (A k=0, B k=1) x 20 tohum, 30.000 adım, son 10.000 ölçülür (10 ile aynı).
12b: 5 telefon x kol x ekranda besleme (var / kontrol) x 20 tohum, yemek faz 3'te 20 adım uzakta (11 ile aynı).
Çıktı: sonuclar/12_algoritma.json, sonuclar/12_algoritma.png.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from bagimlilik import Ayar, calistir, ilk_yemek, olc
from deney_besleme import F1, F2, F3, asamalar

TELEFONLAR = {
    "kumar makinesi": {"telefon": "kumar", "p": 0.05},
    "rastgele akış": {"telefon": "rastgele"},
    "algoritma akışı": {"telefon": "algoritma"},
    "sabit 0,227": {"telefon": "kumar", "p": 1.0, "ortalama": 0.227},
    "sabit 0,420": {"telefon": "kumar", "p": 1.0, "ortalama": 0.420},
}
KLER = (0.0, 1.0)
KOL = {0.0: "A", 1.0: "B"}
TOHUMLAR = range(20)
CIKTI = Path("sonuclar")


def tek_a(hucre) -> dict:
    ad, k, tohum = hucre
    ayar = Ayar(k=k, tohum=tohum, **TELEFONLAR[ad])
    return {"telefon": ad, "k": k, "tohum": tohum, **olc(calistir(ayar), ayar.adim - ayar.olcum, ayar.adim)}


def tek_b(hucre) -> dict:
    ad, k, besleme, tohum = hucre
    kayit = calistir(Ayar(k=k, tohum=tohum, adim=F3, asamalar=asamalar(besleme, 20), **TELEFONLAR[ad]))
    return {"telefon": ad, "k": k, "besleme": besleme, "tohum": tohum,
            "gecis": olc(kayit, F2, F2 + 2_000), "faz3": olc(kayit, F2, F3), **ilk_yemek(kayit, F2)}


def ozet_a(satirlar) -> list[dict]:
    ozet = []
    for ad, k in product(TELEFONLAR, KLER):
        g = [s for s in satirlar if s["telefon"] == ad and s["k"] == k]
        ozet.append({"telefon": ad, "k": k,
                     **{o: float(np.mean([s[o] for s in g])) for o in ("yemek_payi", "telefon_payi", "ort_aclik", "ac_telefon_payi")},
                     "olen_sinek": sum(s["olum"] > 0 for s in g), "olum": int(sum(s["olum"] for s in g))})
    return ozet


def ozet_b(satirlar) -> list[dict]:
    ozet = []
    for ad, k, besleme in product(TELEFONLAR, KLER, (True, False)):
        g = [s for s in satirlar if s["telefon"] == ad and s["k"] == k and s["besleme"] == besleme]
        varan = [s for s in g if s["ilk_yemek_adim"] is not None]
        ozet.append({"telefon": ad, "k": k, "besleme": besleme,
                     "ilk_yemek_adim": float(np.mean([s["ilk_yemek_adim"] for s in varan])),
                     "ilk_yemek_aclik": float(np.mean([s["ilk_yemek_aclik"] for s in varan])),
                     "gecis_olum": int(sum(s["gecis"]["olum"] for s in g)),
                     "faz3_olum": int(sum(s["faz3"]["olum"] for s in g))})
    return ozet


def tablo_a(ozet) -> str:
    satir = ["| Telefon | Kol | Yemek | Telefon | Ort. açlık | Aç halde telefon | Ölen sinek | Ölüm |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for o in ozet:
        satir.append(f"| {o['telefon']} | {KOL[o['k']]} | %{100 * o['yemek_payi']:.1f} | %{100 * o['telefon_payi']:.1f} | "
                     f"{o['ort_aclik']:.3f} | %{100 * o['ac_telefon_payi']:.1f} | {o['olen_sinek']}/20 | {o['olum']} |")
    return "\n".join(satir)


def tablo_b(ozet) -> str:
    satir = ["| Telefon | Kol | Ekranda besleme | İlk yemeğe (adım) | O anki açlık | Geçişte ölüm (ilk 2.000) | Faz 3 ölüm |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for o in ozet:
        satir.append(f"| {o['telefon']} | {KOL[o['k']]} | {'var' if o['besleme'] else 'kontrol'} | "
                     f"{o['ilk_yemek_adim']:.0f} | {o['ilk_yemek_aclik']:.3f} | {o['gecis_olum']} | {o['faz3_olum']} |")
    return "\n".join(satir)


def ciz(ozet, yol: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    adlar = list(TELEFONLAR)
    renk = {0.0: "#2a78d6", 1.0: "#eb6834"}
    olcutler = (("yemek_payi", "Yemekte geçen zaman", 100, "%"), ("ort_aclik", "Ortalama açlık (0-1)", 1, ""),
                ("olum", "Açlıktan ölüm (20 sinek, toplam)", 1, ""))
    fig, eksenler = plt.subplots(1, 3, figsize=(16, 4.8), facecolor="white")
    y = np.arange(len(adlar))
    for eksen, (o, baslik, carpan, onek) in zip(eksenler, olcutler):
        for i, k in enumerate(KLER):
            deger = [next(s for s in ozet if s["telefon"] == ad and s["k"] == k)[o] * carpan for ad in adlar]
            eksen.barh(y + (i - 0.5) * 0.38, deger, height=0.34, color=renk[k], label=f"{KOL[k]} beyni",
                       edgecolor="white", linewidth=2)
            for yy, d in zip(y + (i - 0.5) * 0.38, deger):
                eksen.text(d, yy, f" {onek}{d:.1f}" if onek else f" {d:.2f}" if o != "olum" else f" {d:.0f}",
                           va="center", fontsize=8, color="#5f5e5a")
        eksen.set_yticks(y, adlar if eksen is eksenler[0] else [""] * len(adlar), fontsize=9)
        eksen.invert_yaxis()
        eksen.set_title(baslik, fontsize=12, loc="left", color="#1a1a19")
        eksen.grid(axis="x", color="#e8e6df", linewidth=0.8)
        for kenar in ("top", "right"):
            eksen.spines[kenar].set_visible(False)
        for kenar in ("left", "bottom"):
            eksen.spines[kenar].set_color("#c3c2b7")
        eksen.tick_params(colors="#5f5e5a")
    tutamak, etiket = eksenler[0].get_legend_handles_labels()
    fig.legend(tutamak, etiket, frameon=False, fontsize=9, loc="lower center", ncol=2)
    fig.suptitle("Kumar makinesi mi, gerçek algoritma mı? (KuaiRand izlenme oranları, 20 sinek, son 10.000 adım)",
                 fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(yol, dpi=150)


def main() -> None:
    CIKTI.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as havuz:
        a = list(havuz.map(tek_a, product(TELEFONLAR, KLER, TOHUMLAR), chunksize=4))
        b = list(havuz.map(tek_b, product(TELEFONLAR, KLER, (True, False), TOHUMLAR), chunksize=4))
    oa, ob = ozet_a(a), ozet_b(b)
    (CIKTI / "12_algoritma.json").write_text(json.dumps({"12a_ham": a, "12a": oa, "12b_ham": b, "12b": ob}, ensure_ascii=False))
    ciz(oa, CIKTI / "12_algoritma.png")
    print(tablo_a(oa))
    print()
    print(tablo_b(ob))


if __name__ == "__main__":
    main()
