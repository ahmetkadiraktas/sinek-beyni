"""Adım 1: sahte veriyle mini devre öğreniyor mu?

Kontroller:
- Eğitimsiz devre: dopamin yok, ~%50 beklenir.
- Karışık etiket: dopamin rastgele, ortalamada ~%50 beklenir. Tek tohumda sapma
  büyük: iki temiz kümede sinek her kümeye rastgele bir karar bağlar (%0 / %50 / %100).
- Gerçek etiket: gürültü arttıkça başarı düşmeli.
"""
import numpy as np

from devre import devre_kur, egit, tahmin
from sahte_veri import bol, iki_sinif


def basari(devre, kokular, etiketler) -> float:
    return float((tahmin(devre, kokular) == etiketler).mean())


def satir(gurultu: float, tohum=0) -> tuple[float, float, float]:
    kokular, etiketler = iki_sinif(gurultu=gurultu, tohum=tohum)
    x_eg, y_eg, x_te, y_te = bol(kokular, etiketler)
    devre = devre_kur(tohum=tohum)
    karisik = np.random.default_rng(tohum + 1).permutation(y_eg)
    return (
        basari(devre, x_te, y_te),
        basari(egit(devre, x_eg, karisik), x_te, y_te),
        basari(egit(devre, x_eg, y_eg), x_te, y_te),
    )


def main():
    print(f"{'gürültü':>8} {'eğitimsiz':>10} {'karışık':>8} {'eğitilmiş':>10}")
    for gurultu in (0.1, 0.3, 0.5, 0.8, 1.2):
        sonuc = np.mean([satir(gurultu, tohum) for tohum in range(20)], axis=0)
        print(f"{gurultu:>8.1f} " + " ".join(f"{s:>9.1%}" for s in sonuc))


if __name__ == "__main__":
    main()
