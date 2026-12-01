"""Aşama 3.3: sinek kedi/köpek ayırabiliyor mu? Kıyaslar ve zor mod.

Her tohumda: yeni eğitim/test bölmesi, yeni koku dönüşümü (yalnız eğitimden), yeni rastgele devre.
Zor mod: en çok bilgi taşıyan ilk kanallar çıkarılır, sinek kalanla dener.
Kıyaslar: lojistik (KC kodu) = sineğin temsili + en iyi doğrusal okuma; SVM = doğrusal olmayan tavan.
Çıktı: ekrana tablo, sonuclar/3_3_kedi_kopek.json
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from devre import devre_kur, egit, kc_kodu, tahmin
from koku import donusum_ogren, katmanli_bol, koklat

MODLAR = {"tam (50 kanal)": 0, "1. kanal yok": 1, "ilk 5 kanal yok": 5}
KOSULLAR = ["eğitimsiz", "karışık etiket", "sinek", "lojistik (KC kodu)", "lojistik (koku)", "SVM (koku)",
            "lojistik (ham 512)"]


def basari(tahminler, etiketler) -> float:
    return float((tahminler == etiketler).mean())


def lojistik(x_eg, y_eg, x_te) -> np.ndarray:
    return LogisticRegression(max_iter=5000).fit(x_eg, y_eg).predict(x_te)


def tek_tur(vektorler, etiketler, atla: int, tohum: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """Bir tohum, bir mod: (koşul -> başarı, test indeksleri, sineğin test tahminleri)."""
    egitim, test = katmanli_bol(etiketler, tohum=tohum)
    kokular = koklat(donusum_ogren(vektorler[egitim], boyut=50), vektorler)[:, atla:]
    x_eg, y_eg, x_te, y_te = kokular[egitim], etiketler[egitim], kokular[test], etiketler[test]
    devre = devre_kur(n_pn=kokular.shape[1], tohum=tohum)
    karisik = np.random.default_rng(tohum + 1).permutation(y_eg)
    sinek_tahmini = tahmin(egit(devre, x_eg, y_eg), x_te)
    sonuc = {
        "eğitimsiz": basari(tahmin(devre, x_te), y_te),
        "karışık etiket": basari(tahmin(egit(devre, x_eg, karisik), x_te), y_te),
        "sinek": basari(sinek_tahmini, y_te),
        "lojistik (KC kodu)": basari(lojistik(kc_kodu(devre, x_eg), y_eg, kc_kodu(devre, x_te)), y_te),
        "lojistik (koku)": basari(lojistik(x_eg, y_eg, x_te), y_te),
        "SVM (koku)": basari(SVC().fit(x_eg, y_eg).predict(x_te), y_te),
        "lojistik (ham 512)": basari(lojistik(vektorler[egitim], y_eg, vektorler[test]), y_te),
    }
    return sonuc, test, sinek_tahmini


def kafes_analizi(turlar, etiketler, kafes) -> dict:
    """Sineğin tam moddaki başarısı: kafesli ve kafessiz test fotoğraflarında ayrı ayrı."""
    dogru = np.concatenate([tahminler == etiketler[test] for _, test, tahminler in turlar])
    kafesli = np.concatenate([kafes[test] > 0.5 for _, test, _ in turlar])
    return {"kafesli": float(dogru[kafesli].mean()), "kafessiz": float(dogru[~kafesli].mean()),
            "kafesli_oran": float(kafesli.mean())}


def main(tohumlar=range(20)):
    veri = np.load("veri/clip.npz")
    vektorler, etiketler = veri["vektorler"], veri["etiketler"]
    turlar = {mod: [tek_tur(vektorler, etiketler, atla, t) for t in tohumlar] for mod, atla in MODLAR.items()}
    ozet = {
        mod: {k: {"ort": float(np.mean([s[k] for s, _, _ in tur])), "std": float(np.std([s[k] for s, _, _ in tur]))}
              for k in KOSULLAR}
        for mod, tur in turlar.items()
    }
    kafes = kafes_analizi(turlar["tam (50 kanal)"], etiketler, veri["kafes"])

    print(f"{'mod':<18}" + "".join(f"{k:>20}" for k in KOSULLAR))
    for mod, kosullar in ozet.items():
        print(f"{mod:<18}" + "".join(f"{v['ort']:>13.1%} ±{v['std']:>4.1%}" for v in kosullar.values()))
    print(f"\nsinek, tam mod: kafesli test %{100 * kafes['kafesli']:.1f} | kafessiz %{100 * kafes['kafessiz']:.1f}"
          f" (kafesli oranı %{100 * kafes['kafesli_oran']:.0f})")

    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/3_3_kedi_kopek.json").write_text(
        json.dumps({"tohum_sayisi": len(tohumlar), "ozet": ozet, "kafes": kafes}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
