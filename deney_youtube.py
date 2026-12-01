"""Aşama 9: YouTube thumbnail'ından "bu video kanalın normalini geçer mi" (Orkun Işıtmak, Kadir'in seçimi).

Veri: veri/youtube/orkunisitmak/clip.npz (379 video, 2020-11 -> 2026-10). Son 1 ay (2026-10-03 sonrası)
çıkarılır: izlenme henüz oturmadı.
İki kurgu (Kadir, 2026-11-03: "ikisini de yapalım"):
  A) 2024-2026 (seviye sabit, ortanca 4,4-4,8 Mn): etiket = 3 yılın ortancasını geçti mi.
     5 katlı katmanlı çapraz doğrulama x 20 tekrar (her video test edilir).
  B) 6 yılın tamamı: etiket = merkezli 31 videoluk komşu ortancasını geçti mi (yıl etkisini ayıklar).
     Zamana göre: eski %80 eğitim, yeni %20 test; sinek 5 tohum.
Kontrol: karışık etiket (etiketler rastgele karıştırılıp aynı test) -> şansın ortalaması ve %95 tavanı.
Kollar deney_reels_kapak.tek_tur ile birebir aynı + çoğunluk tahmini.
Çıktı: ekrana tablo, sonuclar/9_youtube_orkun.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from deney_reels_kapak import tek_tur, zamana_gore_bol
from gercek_devre import mb_yukle

VERI = "veri/youtube/orkunisitmak/clip.npz"
SON_GUN = "2026-10-03"
PENCERE = 31


def sabit_etiket(izlenme: np.ndarray) -> np.ndarray:
    return (izlenme > np.median(izlenme)).astype(int)


def komsu_etiket(izlenme: np.ndarray, tarih: np.ndarray, pencere=PENCERE) -> np.ndarray:
    """Tarih sırasında merkezli `pencere` videonun ortancasını geçen -> 1 (girdi sırasında döner)."""
    sira = np.argsort(tarih, kind="stable")
    s = pd.Series(izlenme[sira].astype(float))
    komsu = s.rolling(pencere, center=True, min_periods=pencere // 3).median().to_numpy()
    etiket = np.empty(len(izlenme), dtype=int)
    etiket[sira] = (s.to_numpy() > komsu).astype(int)
    return etiket


def cogunluk(y_eg, y_te) -> float:
    return float((y_te == np.bincount(y_eg, minlength=2).argmax()).mean())


def tur(mb, v, y, egitim, test, tohum) -> dict:
    return {**tek_tur(mb, v, y, egitim, test, tohum), "çoğunluk": cogunluk(y[egitim], y[test])}


def cv_turlari(mb, v, y, tekrar: int, kat=5) -> list:
    """Tekrarlı katmanlı k-kat; her tekrar için katların test-boyu ağırlıklı ortalaması."""
    sonuc = []
    for r in range(tekrar):
        bol = StratifiedKFold(kat, shuffle=True, random_state=r).split(v, y)
        katlar = [(tur(mb, v, y, eg, te, r * kat + i), len(te)) for i, (eg, te) in enumerate(bol)]
        sonuc.append({k: sum(s[k] * n for s, n in katlar) / len(y) for k in katlar[0][0]})
    return sonuc


def ozetle(gercek: list, karisik: list) -> dict:
    return {k: {"ort": float(np.mean([g[k] for g in gercek])), "std": float(np.std([g[k] for g in gercek])),
                "karisik_ort": float(np.mean([c[k] for c in karisik])),
                "karisik_95": float(np.percentile([c[k] for c in karisik], 95))} for k in gercek[0]}


def yazdir(baslik: str, ozet: dict) -> None:
    print(f"\n{baslik}\n{'kol':<22}{'başarı':>16}{'karışık ort':>13}{'karışık %95':>13}")
    for k, s in ozet.items():
        print(f"{k:<22}{100 * s['ort']:>9.1f}% ±{100 * s['std']:>3.1f}{100 * s['karisik_ort']:>12.1f}%"
              f"{100 * s['karisik_95']:>12.1f}%", flush=True)


def main(tekrar=20, karisik_sayisi=20, tohumlar=range(5)):
    d = np.load(VERI)
    tut = d["tarih"] < SON_GUN
    v, izlenme, tarih = d["vektorler"][tut], d["izlenme"][tut], d["tarih"][tut]
    mb = mb_yukle()
    rng = np.random.default_rng(0)

    a = tarih >= "2024-01-01"
    va, ya = v[a], sabit_etiket(izlenme[a])
    print(f"A) 2024-26: {a.sum()} video, geçen {ya.sum()}", flush=True)
    ozet_a = ozetle(cv_turlari(mb, va, ya, tekrar),
                    [cv_turlari(mb, va, rng.permutation(ya), 1)[0] for _ in range(karisik_sayisi)])
    yazdir(f"A) 2024-26, 5 kat x {tekrar} tekrar (n={a.sum()})", ozet_a)

    yb = komsu_etiket(izlenme, tarih)
    egitim, test = zamana_gore_bol(np.argsort(np.argsort(tarih, kind="stable")))
    print(f"\nB) 6 yıl: {len(yb)} video, geçen {yb.sum()}, eğitim {len(egitim)} / test {len(test)}", flush=True)
    gercek_b = [tur(mb, v, yb, egitim, test, t) for t in tohumlar]
    karisik_b = [tur(mb, v, rng.permutation(yb), egitim, test, i) for i in range(karisik_sayisi)]
    ozet_b = ozetle(gercek_b, karisik_b)
    yazdir(f"B) 6 yıl, komşu etiketi, zamana göre (test n={len(test)}, sinek {len(tohumlar)} tohum)", ozet_b)

    Path("sonuclar/9_youtube_orkun.json").write_text(json.dumps(
        {"A": {"n": int(a.sum()), "tekrar": tekrar, "ozet": ozet_a},
         "B": {"n": int(len(yb)), "test": int(len(test)), "ozet": ozet_b},
         "karisik_sayisi": karisik_sayisi}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
