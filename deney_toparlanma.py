"""Aşama 3.5: doygunluğa biyolojiden esinli çözüm. Biyolojik ayarda (2000 KC, %5) kurallar kıyaslanır.

Kurallar (devre.ogren):
- yalnız zayıflatma: eski kural
- geri dönüş: her adımda bağlar 1'e doğru biraz döner (unutma)
- karşı güçlenme: dopamin anında aktif KC'nin öbür taraftaki bağı 1'e toparlanır
Doygunluk çözüldüyse çok tur eğitim artık bozmamalı; bu yüzden 1 ve 3 tur denenir.
Tavan (aynı KC koduna lojistik) kuraldan bağımsız: tam %98,9, zor %84,2 (3.4).
Çıktı: ekrana tablo, sonuclar/3_5_toparlanma.json
"""
import json
from functools import reduce
from pathlib import Path

import numpy as np

from devre import devre_kur, egit, tahmin
from koku import donusum_ogren, katmanli_bol, koklat

KURALLAR = {
    "yalnız zayıflatma": {},
    "geri dönüş 0,001": {"geri": 0.001},
    "geri dönüş 0,01": {"geri": 0.01},
    "karşı güçlenme": {"guclendirme": 1.0},
    "karşı güçlenme + geri 0,001": {"guclendirme": 1.0, "geri": 0.001},
}
HIZLAR = (0.05, 0.2)
TURLAR = (1, 3)
MODLAR = {"tam": 0, "zor": 1}


def basari(vektorler, etiketler, kural: dict, hiz: float, tur: int, atla: int, tohum: int) -> float:
    egitim, test = katmanli_bol(etiketler, tohum=tohum)
    kokular = koklat(donusum_ogren(vektorler[egitim]), vektorler)[:, atla:]
    x_eg, y_eg = kokular[egitim], etiketler[egitim]
    devre = devre_kur(n_pn=kokular.shape[1], tohum=tohum)
    sinek = reduce(lambda d, _: egit(d, x_eg, y_eg, hiz, **kural), range(tur), devre)
    return float((tahmin(sinek, kokular[test]) == etiketler[test]).mean())


def main(tohumlar=range(20)):
    veri = np.load("veri/clip.npz")
    vektorler, etiketler = veri["vektorler"], veri["etiketler"]
    tablo = [
        {"kural": ad, "hiz": hiz, "tur": tur, "modlar": {
            mod: {"ort": float(np.mean(s := [basari(vektorler, etiketler, kural, hiz, tur, atla, t) for t in tohumlar])),
                  "std": float(np.std(s))}
            for mod, atla in MODLAR.items()}}
        for ad, kural in KURALLAR.items() for hiz in HIZLAR for tur in TURLAR
    ]
    print(f"{'kural':<30}{'hız':>6}{'tur':>5}{'tam':>16}{'zor':>16}")
    for s in tablo:
        hucre = [f"{m['ort']:>9.1%} ±{m['std']:.1%}" for m in s["modlar"].values()]
        print(f"{s['kural']:<30}{s['hiz']:>6}{s['tur']:>5}" + "".join(f"{h:>16}" for h in hucre))
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/3_5_toparlanma.json").write_text(
        json.dumps({"tohum_sayisi": len(tohumlar), "tablo": tablo}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
