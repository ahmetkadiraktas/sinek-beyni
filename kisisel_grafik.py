"""Aşama 13 grafiği: sonuclar/13_kisisel.json -> sonuclar/13_kisisel.png (2x2).

(a) başarı, eşiğe göre (tüm veri) + çoğunluk tabanı ve reklam kuralı; (b) AUC, eşiğe göre (tüm veri)
+ karışık etiket %95; (c) AUC, eşiğe göre (reklamsız); (d) öğrenme eğrisi, ana eşik, AUC (tüm veri ve reklamsız).
Hata çubukları: tekrarlar arası std. Renkler dataviz varsayılan paletinin ilk üç kategorik yuvası (doğrulandı).
"""
import json
from pathlib import Path

import numpy as np

KOLLAR = {"sinek": ("#2a78d6", "o"), "sinek (dengeli)": ("#eb6834", "s"), "lojistik": ("#1baf7a", "^")}
GRI, MUREKKEP, IKINCIL, IZGARA = "#898781", "#0b0b0b", "#52514e", "#e1e0d9"


def esik_serisi(analizler: dict, kol: str, olcu: str) -> tuple[list, np.ndarray, np.ndarray]:
    gecerli = [(float(e), a["ozet"][kol][olcu]) for e, a in analizler.items() if "ozet" in a]
    return [e for e, _ in gecerli], np.array([100 * o["ort"] for _, o in gecerli]), \
        np.array([100 * o["std"] for _, o in gecerli])


def taban_serisi(analizler: dict, kol: str, olcu: str, alan: str) -> tuple[list, np.ndarray]:
    gecerli = [(float(e), a["ozet"][kol][olcu][alan]) for e, a in analizler.items() if "ozet" in a]
    return [e for e, _ in gecerli], np.array([100 * d for _, d in gecerli])


def eksen_bicimle(ax, baslik: str, xetiket: str, yetiket: str) -> None:
    ax.set_title(baslik, loc="left", fontsize=11, color=MUREKKEP)
    ax.set_xlabel(xetiket, color=IKINCIL)
    ax.set_ylabel(yetiket, color=IKINCIL)
    ax.grid(axis="y", color=IZGARA, linewidth=0.8)
    ax.tick_params(colors=IKINCIL)
    for kenar in ("top", "right"):
        ax.spines[kenar].set_visible(False)
    for kenar in ("left", "bottom"):
        ax.spines[kenar].set_color("#c3c2b7")


def esik_paneli(ax, analizler: dict, olcu: str, baslik: str) -> None:
    for i, (kol, (renk, isaret)) in enumerate(KOLLAR.items()):
        x, ort, std = esik_serisi(analizler, kol, olcu)
        kaydir = np.array(x) * (1 + 0.04 * (i - 1))  # üst üste binmesin
        ax.errorbar(kaydir, ort, yerr=std, color=renk, marker=isaret, markersize=7, linewidth=2, capsize=3, label=kol)
    if olcu == "basari":
        x, taban = taban_serisi(analizler, "çoğunluk", "basari", "ort")
        ax.plot(x, taban, color=GRI, linestyle="--", linewidth=1.5, label="hep çoğunluk")
        x, kural = taban_serisi(analizler, "reklam kuralı", "basari", "ort")
        ax.plot(x, kural, color=IKINCIL, linestyle=":", linewidth=2, label="reklam kuralı (arayüzden; modele verilmedi)")
    else:
        x, k95 = taban_serisi(analizler, "lojistik", "auc", "karisik_95")
        ax.fill_between(x, 50, k95, color=GRI, alpha=0.18, linewidth=0, label="karışık etiket, %95 tavanı")
        ax.axhline(50, color=GRI, linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 5, 10], ["1", "3", "5", "10"])
    eksen_bicimle(ax, baslik, "eşik: içerik süresi (sn, 2x iki kat)", "başarı (%)" if olcu == "basari" else "AUC (%)")


def egri_paneli(ax, egriler: dict, esik: int) -> None:
    for alt, cizgi in (("hepsi", "-"), ("reklamsiz", ":")):
        for kol in ("sinek (dengeli)", "lojistik"):
            renk, isaret = KOLLAR[kol]
            boy = [int(b) for b in egriler[alt]]
            ort = np.array([100 * o[kol]["auc"]["ort"] for o in egriler[alt].values()])
            std = np.array([100 * o[kol]["auc"]["std"] for o in egriler[alt].values()])
            ax.errorbar(boy, ort, yerr=std, color=renk, marker=isaret, linestyle=cizgi, linewidth=2, capsize=3,
                        markersize=6, label=f"{kol}, {'tüm veri' if alt == 'hepsi' else 'reklamsız'}")
    ax.axhline(50, color=GRI, linewidth=1)
    eksen_bicimle(ax, f"(d) Öğrenme eğrisi, eşik {esik} sn", "eğitimdeki Reels sayısı", "AUC (%)")


def ciz(sonuc: dict, cikti: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(12, 9), facecolor="#fcfcfb")
    esik_paneli(a, sonuc["ana"], "basari", "(a) Başarı, tüm veri")
    esik_paneli(b, sonuc["ana"], "auc", "(b) AUC (sıralama), tüm veri")
    esik_paneli(c, sonuc["reklamsiz"], "auc", "(c) AUC, reklamlar çıkarılınca")
    egri_paneli(d, sonuc["egri"], sonuc["ayar"]["ana_esik"])
    for ax in (a, b, c, d):
        ax.set_facecolor("#fcfcfb")
        ax.legend(frameon=False, fontsize=8.5, labelcolor=IKINCIL)
    fig.suptitle(f"13. Kişisel sinek: ilk sahneden izleme tahmini (n={sonuc['n']}, 5 kat x "
                 f"{sonuc['ayar']['tekrar']} tekrar; çubuk = tekrarlar arası std)", fontsize=12, color=MUREKKEP)
    fig.tight_layout()
    fig.savefig(cikti, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ciz(json.loads(Path("sonuclar/13_kisisel.json").read_text()), Path("sonuclar/13_kisisel.png"))


if __name__ == "__main__":
    main()
