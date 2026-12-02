"""Aşama 13: kişisel sinek. Bir Reels'in ilk sahnesinden izleyenin onu izleyip izlemeyeceği tahmin edilebilir mi?

Veri: kisisel_veri.yukle() (paylaşılan sette 228 Reels, iki ekran kaydı kayit_1 / kayit_2; ilk kare a0.3, kırpılmış
CLIP). Kendi kayıtlarınla: veri/kisisel/OKU.md. Kayıt adları sonuç anahtarlarında olduğu gibi kullanılır
(kayit_ici: "<kayit>", kayitlar_arasi: "<a>-><b>"); kayıtlar ada göre sıralanır, sıra zaman sırası olmalı.
Etiket: içerik süresi (basılı 2x iki kat) >= eşik; ana eşik 3 sn, ayrıca 1 / 5 / 10 sn.
Kollar: sinek (bizim devre, ham 512 kanal; deney_reels_kapak.tek_tur ile aynı kurulum), lojistik (ham 512, C=0,1),
çoğunluk; referans (modellere verilmeyen bilgi): kayıt çoğunluğu (hangi kayıt), reklam kuralı ("Sponsorlu" işareti).
Değerlendirme: aynı Reels'e dönüşler ayrılmadan 5 katlı katmanlı gruplu çapraz doğrulama x 20 tekrar.
Karışık etiket: etiketler kayıt içinde karıştırılır (kayıtların taban oranı korunur), aynı test; 100 kez.
Ek: tam ekran (arayüz dahil) CLIP, kayıt içi, kayıtlar arası, zamana göre (eski %80 / yeni %20) (bu üçü reklamsız
alt kümede de), öğrenme eğrisi, video uzunluğu bilinen Reels'te izlenen oran etiketi.
Çıktı: ekrana tablo, sonuclar/13_kisisel.json. En fazla 2 süreç (ISCI), her biri tek iş parçacığı.
Kullanım: nice -n 15 .venv/bin/python deney_kisisel.py
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from deney_reels_kapak import N_KC, ham_donusum, zamana_gore_bol
from devre import egit, kc_kodu, mbon
from evrim2 import Genom, gelistir
from kisisel_veri import etiketle, yukle
from koku import koklat
from kollar import HIZ

ESIKLER = (1, 3, 5, 10)
ANA_ESIK = 3
KAT, TEKRAR, KARISIK, TOHUM = 5, 20, 100, 10
EGRI_BOYLARI = (20, 40, 80, 120, 160, 1000)  # 1000 = eğitim katının tamamı
ISCI = 2  # fansız MacBook Air: en fazla 2 paralel işlem (Kadir, 2026-11-01)


def dengele(egitim, y, rng) -> np.ndarray:
    """Azınlık sınıfı rastgele tekrarlanarak iki sınıf eşitlenir; sıra karıştırılır (yeni dizi)."""
    siniflar = [egitim[y[egitim] == s] for s in (0, 1)]
    hedef = max(len(s) for s in siniflar)
    ekler = [rng.choice(s, hedef - len(s)) if len(s) else s for s in siniflar]
    return rng.permutation(np.concatenate(siniflar + ekler))


def sinek_puani(v, y, egitim, test, tohum: int, dengeli=False) -> np.ndarray:
    """Bizim devre, ham 512 kanal: eğitimden sonra test kokularında yaklaş - kaç (> 0 -> izledi).
    dengeli: aynı devre, eğitim dizisinde azınlık sınıfı tekrarlanır (koku dönüşümü yine özgün eğitimden)."""
    ham = koklat(ham_donusum(v, egitim), v)
    devre = gelistir(Genom(glom=np.zeros(v.shape[1])), N_KC, np.random.default_rng(10_000 + tohum))
    sira = dengele(egitim, y, np.random.default_rng(20_000 + tohum)) if dengeli else egitim
    egitilmis = egit(devre, ham[sira], y[sira], HIZ)
    yaklas, kac = mbon(egitilmis, kc_kodu(egitilmis, ham[test]))
    return yaklas - kac


def lojistik_puani(v, y, egitim, test) -> np.ndarray:
    ham = koklat(ham_donusum(v, egitim), v)
    return LogisticRegression(max_iter=5000, C=0.1).fit(ham[egitim], y[egitim]).decision_function(ham[test])


def grup_cogunlugu(y_eg, g_eg, g_te) -> np.ndarray:
    """Eğitimde her grubun (kayıt, reklam...) çoğunluk sınıfı; eğitimde görülmeyen grup -> genel çoğunluk."""
    genel = int(np.bincount(y_eg, minlength=2).argmax())
    tablo = {g: int(np.bincount(y_eg[g_eg == g], minlength=2).argmax()) for g in np.unique(g_eg)}
    return np.array([tablo.get(g, genel) for g in g_te])


def kollar(v, y, ek: dict, egitim, test, tohum: int) -> dict:
    """{kol: (tahmin, puan ya da None)}."""
    s, sd = sinek_puani(v, y, egitim, test, tohum), sinek_puani(v, y, egitim, test, tohum, dengeli=True)
    lj = lojistik_puani(v, y, egitim, test)
    tum = np.zeros(len(egitim), dtype=int)
    return {"sinek": ((s > 0).astype(int), s), "sinek (dengeli)": ((sd > 0).astype(int), sd),
            "lojistik": ((lj > 0).astype(int), lj),
            "çoğunluk": (grup_cogunlugu(y[egitim], tum, np.zeros(len(test), dtype=int)), None),
            "kayıt çoğunluğu": (grup_cogunlugu(y[egitim], ek["kayit"][egitim], ek["kayit"][test]), None),
            "reklam kuralı": (grup_cogunlugu(y[egitim], ek["reklam"][egitim], ek["reklam"][test]), None)}


def auc(y, puan) -> float:
    return float(roc_auc_score(y, puan)) if len(np.unique(y)) == 2 else float("nan")


def olcumler(y_test, ciktilar: dict) -> dict:
    return {ad: {"basari": float((t == y_test).mean()), **({"auc": auc(y_test, p)} if p is not None else {})}
            for ad, (t, p) in ciktilar.items()}


def cv_tekrari(v, y, grup, ek: dict, tekrar: int, kat=KAT, egitim_boyu: int | None = None) -> dict:
    """Bir tekrar: katlardan toplanan tahminlerle ölçüm + kat başına başarı. egitim_boyu: eğitim katı alt örneği."""
    katlar = []
    for i, (eg, te) in enumerate(StratifiedGroupKFold(kat, shuffle=True, random_state=tekrar).split(v, y, grup)):
        if egitim_boyu is not None and egitim_boyu < len(eg):
            eg = np.sort(train_test_split(eg, train_size=egitim_boyu, stratify=y[eg], random_state=tekrar)[0])
        katlar.append((te, kollar(v, y, ek, eg, te, tekrar * kat + i)))
    sira = np.concatenate([te for te, _ in katlar])
    birlesik = {ad: (np.concatenate([c[ad][0] for _, c in katlar]),
                     None if p is None else np.concatenate([c[ad][1] for _, c in katlar]))
                for ad, (_, p) in katlar[0][1].items()}
    return {ad: {**o, "kat_basari": [float((c[ad][0] == y[te]).mean()) for te, c in katlar]}
            for ad, o in olcumler(y[sira], birlesik).items()}


def tek_bolme(v, y, ek: dict, egitim, test, tohum: int) -> dict:
    return olcumler(y[test], kollar(v, y, ek, egitim, test, tohum))


def karistir(y, kayit, rng) -> np.ndarray:
    """Etiketleri kayıt içinde karıştırır (yeni dizi)."""
    yeni = y.copy()
    for k in np.unique(kayit):
        yer = np.flatnonzero(kayit == k)
        yeni[yer] = rng.permutation(y[yer])
    return yeni


def _calistir(is_):
    fonk, kw = is_
    return fonk(**kw)


def paralel(isler: list) -> list:
    with ProcessPoolExecutor(max_workers=ISCI) as havuz:
        return list(havuz.map(_calistir, isler, chunksize=4))


def ozetle(gercek: list, karisik: list) -> dict:
    """Kol ve ölçü başına: ortalama, tekrarlar arası std, katlar arası std, karışık ortalama / %95 / p."""
    sonuc = {}
    for kol in gercek[0]:
        for olcu in ("basari", "auc"):
            if olcu not in gercek[0][kol]:
                continue
            g = np.array([r[kol][olcu] for r in gercek])
            kat = [b for r in gercek for b in r[kol].get("kat_basari", [])] if olcu == "basari" else []
            sonuc.setdefault(kol, {})[olcu] = {"ort": float(np.nanmean(g)), "std": float(np.nanstd(g)),
                                               "kat_std": float(np.std(kat)) if kat else None,
                                               **karisik_konumu(np.nanmean(g), [r[kol][olcu] for r in karisik])}
    return sonuc


def karisik_konumu(deger: float, karisik: list) -> dict:
    """Karışık etiket dağılımı: ortalama, %95 değeri, p = (1 + karışıkta >= gerçek sayısı) / (1 + geçerli sayı)."""
    k = np.array(karisik, dtype=float)
    k = k[~np.isnan(k)]
    if not len(k):
        return {"karisik_ort": None, "karisik_95": None, "p": None}
    return {"karisik_ort": float(k.mean()), "karisik_95": float(np.percentile(k, 95)),
            "p": float((1 + np.sum(k >= deger - 1e-9)) / (1 + len(k)))}  # eşitlik kayan nokta payıyla


def esli(gercek: list, a="sinek", b="lojistik") -> dict:
    """Aynı bölmelerde a - b farkı (tekrar başına): ortalama, std, a'nın önde olduğu tekrar sayısı."""
    sonuc = {}
    for olcu in ("basari", "auc"):
        fark = np.array([r[a][olcu] - r[b][olcu] for r in gercek])
        sonuc[olcu] = {"ort": float(fark.mean()), "std": float(fark.std()), "a_onde": int((fark > 0).sum()),
                       "esit": int((fark == 0).sum()), "n": len(fark)}
    return sonuc


def esliler(gercek: list) -> dict:
    return {a: esli(gercek, a) for a in ("sinek", "sinek (dengeli)")}


def cv_analizi(v, y, grup, ek: dict, tekrar=TEKRAR, karisik=KARISIK) -> dict:
    """Gerçek etiketle `tekrar` CV tekrarı, kayıt içinde karıştırılmış etiketle `karisik` tekrar."""
    rng = np.random.default_rng(0)
    isler = [(cv_tekrari, dict(v=v, y=y, grup=grup, ek=ek, tekrar=r)) for r in range(tekrar)]
    isler += [(cv_tekrari, dict(v=v, y=karistir(y, ek["kayit"], rng), grup=grup, ek=ek, tekrar=1000 + i))
              for i in range(karisik)]
    sonuc = paralel(isler)
    return {"n": int(len(y)), "pozitif": int(y.sum()), "tekrar": tekrar, "karisik": karisik,
            "ozet": ozetle(sonuc[:tekrar], sonuc[tekrar:]), "esli": esliler(sonuc[:tekrar])}


def bolme_analizi(v, y, ek: dict, egitim, test, tohum=TOHUM, karisik=KARISIK) -> dict:
    """Sabit bölme: sinek `tohum` kablolama; karışık etiket (kayıt içinde) `karisik` kez."""
    rng = np.random.default_rng(1)
    isler = [(tek_bolme, dict(v=v, y=y, ek=ek, egitim=egitim, test=test, tohum=t)) for t in range(tohum)]
    isler += [(tek_bolme, dict(v=v, y=karistir(y, ek["kayit"], rng), ek=ek, egitim=egitim, test=test, tohum=500 + i))
              for i in range(karisik)]
    sonuc = paralel(isler)
    return {"egitim": int(len(egitim)), "test": int(len(test)), "test_pozitif": int(y[test].sum()),
            "egitim_pozitif": int(y[egitim].sum()), "ozet": ozetle(sonuc[:tohum], sonuc[tohum:]),
            "esli": esliler(sonuc[:tohum])}


def alt_kume(veri: dict, maske) -> dict:
    return {k: d[maske] for k, d in veri.items()}


def ek_bilgi(veri: dict) -> dict:
    return {"kayit": veri["kayit"], "reklam": veri["reklam"].astype(int)}


def cv_yeterli(y, kat=KAT) -> bool:
    return len(np.unique(y)) == 2 and np.bincount(y).min() >= kat


def esik_analizleri(veri: dict, esikler=ESIKLER, **kw) -> dict:
    sonuc = {}
    for esik in esikler:
        y = etiketle(veri["icerik"], esik)
        sonuc[str(esik)] = (cv_analizi(veri["vektor"], y, veri["grup"], ek_bilgi(veri), **kw) if cv_yeterli(y)
                            else {"n": int(len(y)), "pozitif": int(y.sum()), "atlandi": "azınlık sınıfı < kat sayısı"})
    return sonuc


def kayitlar_arasi(veri: dict, esikler=ESIKLER) -> dict:
    kayitlar = sorted(np.unique(veri["kayit"]))
    sonuc = {}
    for a, b in ((kayitlar[0], kayitlar[1]), (kayitlar[1], kayitlar[0])):
        egitim, test = np.flatnonzero(veri["kayit"] == a), np.flatnonzero(veri["kayit"] == b)
        sonuc[f"{a}->{b}"] = {
            str(e): bolme_analizi(veri["vektor"], etiketle(veri["icerik"], e), ek_bilgi(veri), egitim, test)
            for e in esikler}
    return sonuc


def zaman_bolmesi(zaman, grup, oran=0.8) -> tuple[np.ndarray, np.ndarray]:
    """Eski %80 eğitim, yeni %20 test; eğitimde grubu olan test örneği atılır (aynı Reels iki yanda olmasın)."""
    egitim, test = zamana_gore_bol(zaman, oran)
    return egitim, test[~np.isin(grup[test], grup[egitim])]


def zamana_gore(veri: dict, esikler=ESIKLER) -> dict:
    egitim, test = zaman_bolmesi(veri["zaman"], veri["grup"])
    return {str(e): bolme_analizi(veri["vektor"], etiketle(veri["icerik"], e), ek_bilgi(veri), egitim, test)
            for e in esikler}


def ogrenme_egrisi(veri: dict, esik=ANA_ESIK, boylar=EGRI_BOYLARI, tekrar=10) -> dict:
    y = etiketle(veri["icerik"], esik)
    isler = [(cv_tekrari, dict(v=veri["vektor"], y=y, grup=veri["grup"], ek=ek_bilgi(veri), tekrar=r,
                               egitim_boyu=b)) for b in boylar for r in range(tekrar)]
    sonuc = paralel(isler)
    egitim_tam = int(round(len(y) * (KAT - 1) / KAT))
    return {str(min(b, egitim_tam)): ozetle(sonuc[i * tekrar:(i + 1) * tekrar], [])
            for i, b in enumerate(boylar)}


def oran_kontrolu(veri: dict) -> dict:
    """Video uzunluğu bilinen Reels: etiket = izlenen oran >= ortanca."""
    alt = alt_kume(veri, ~np.isnan(veri["izlenen_oran"]))
    esik = float(np.median(alt["izlenen_oran"]))
    y = (alt["izlenen_oran"] >= esik).astype(int)
    return {"oran_esigi": esik, **cv_analizi(alt["vektor"], y, alt["grup"], ek_bilgi(alt))}


def ayirt_edilebilirlik(vektor, hedef) -> float:
    """Lojistik, 5 katlı CV: CLIP vektöründen ikili hedef (kayıt, reklam) ne kadar okunuyor (başarı)."""
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.1))
    return float(cross_val_score(model, vektor, hedef, cv=StratifiedKFold(KAT, shuffle=True, random_state=0)).mean())


def _yuzde(o: dict, std=True) -> str:
    return f"{100 * o['ort']:5.1f}" + (f" ±{100 * o['std']:4.1f}" if std else "")


def yazdir(baslik: str, analiz: dict) -> None:
    if "atlandi" in analiz:
        print(f"\n{baslik}: atlandı ({analiz['atlandi']}; n={analiz['n']}, pozitif {analiz['pozitif']})")
        return
    n = analiz.get("n", analiz.get("test"))
    print(f"\n{baslik} (n={n}, pozitif {analiz.get('pozitif', analiz.get('test_pozitif'))})")
    print(f"{'kol':<16}{'başarı %':>13}{'kat std':>8}{'karışık ort / %95':>19}{'p':>7}"
          f"{'AUC %':>14}{'karışık %95':>12}{'p':>7}")
    for kol, o in analiz["ozet"].items():
        b, a = o["basari"], o.get("auc")
        kat = f"{100 * b['kat_std']:7.1f}" if b["kat_std"] is not None else f"{'':>7}"
        satir = (f"{kol:<16}{_yuzde(b):>13}{kat:>8}{100 * b['karisik_ort']:>11.1f} / {100 * b['karisik_95']:4.1f}"
                 f"{b['p']:>7.3f}")
        if a:
            satir += f"{_yuzde(a):>14}{100 * a['karisik_95']:>12.1f}{a['p']:>7.3f}"
        print(satir)
    for a, e in analiz["esli"].items():
        print(f"eşli {a} - lojistik: başarı {100 * e['basari']['ort']:+.1f} ±{100 * e['basari']['std']:.1f} "
              f"(önde {e['basari']['a_onde']}/{e['basari']['n']}, eşit {e['basari']['esit']}); "
              f"AUC {100 * e['auc']['ort']:+.1f} ±{100 * e['auc']['std']:.1f} (önde {e['auc']['a_onde']}/{e['auc']['n']})",
              flush=True)


def yazdir_egri(baslik: str, egri: dict) -> None:
    kollar_ = ("sinek", "sinek (dengeli)", "lojistik")
    print(f"\n{baslik}\n{'eğitim':>7}" + "".join(f"{k + ' başarı':>24}" for k in kollar_) + f"{'çoğunluk':>10}"
          + "".join(f"{k + ' AUC':>21}" for k in kollar_))
    for boy, o in egri.items():
        print(f"{boy:>7}" + "".join(f"{_yuzde(o[k]['basari']):>24}" for k in kollar_)
              + f"{_yuzde(o['çoğunluk']['basari'], False):>10}" + "".join(f"{_yuzde(o[k]['auc']):>21}" for k in kollar_),
              flush=True)


def main(cikti=Path("sonuclar/13_kisisel.json")):
    for ad in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[ad] = "1"  # alt süreçler tek iş parçacığı (ISCI = 2 süreç)
    veri, tam = yukle("kirpik"), yukle("tam_ekran")
    reklamsiz = alt_kume(veri, ~veri["reklam"])
    kayitlar = sorted(np.unique(veri["kayit"]))
    sonuc = {"ayar": {"esikler": ESIKLER, "ana_esik": ANA_ESIK, "kat": KAT, "tekrar": TEKRAR, "karisik": KARISIK,
                      "tohum": TOHUM, "n_kc": N_KC, "hiz": HIZ, "girdi": "a0.3, kirpik CLIP (ham 512)"},
             "n": int(len(veri["icerik"])), "reklam": int(veri["reklam"].sum()),
             "ayirt": {f"{h} <- {s}": ayirt_edilebilirlik(d["vektor"], hedef)
                       for s, d in (("kirpik", veri), ("tam_ekran", tam))
                       for h, hedef in (("kayit", (d["kayit"] == kayitlar[1]).astype(int)),
                                        ("reklam", d["reklam"].astype(int)))}}
    print(f"{sonuc['n']} Reels ({sonuc['reklam']} reklam). Ayırt edilebilirlik (lojistik CV başarı): {sonuc['ayirt']}")

    def kaydet(anahtar, deger):
        sonuc[anahtar] = deger
        cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1))

    bolumler = [("ana", lambda: esik_analizleri(veri)), ("reklamsiz", lambda: esik_analizleri(reklamsiz)),
                ("tam_ekran", lambda: esik_analizleri(tam, (ANA_ESIK,), karisik=50)),
                ("kayit_ici", lambda: {k: esik_analizleri(alt_kume(veri, veri["kayit"] == k), karisik=50)
                                       for k in kayitlar}),
                ("kayitlar_arasi", lambda: kayitlar_arasi(veri)), ("zamana_gore", lambda: zamana_gore(veri)),
                ("reklamsiz_kayit_ici", lambda: {k: esik_analizleri(alt_kume(reklamsiz, reklamsiz["kayit"] == k),
                                                                           karisik=50) for k in kayitlar}),
                ("reklamsiz_kayitlar_arasi", lambda: kayitlar_arasi(reklamsiz)),
                ("reklamsiz_zamana_gore", lambda: zamana_gore(reklamsiz))]
    for anahtar, hesap in bolumler:
        kaydet(anahtar, hesap())
        icerik = sonuc[anahtar]
        duz = {f"{anahtar} {k} {e}": a for k, ic in icerik.items() for e, a in ic.items()} \
            if anahtar.endswith(("kayit_ici", "kayitlar_arasi")) else {f"{anahtar} eşik {e}": a for e, a in icerik.items()}
        for baslik, analiz in duz.items():
            yazdir(baslik, analiz)
    kaydet("egri", {"hepsi": ogrenme_egrisi(veri), "reklamsiz": ogrenme_egrisi(reklamsiz)})
    for ad, egri in sonuc["egri"].items():
        yazdir_egri(f"öğrenme eğrisi ({ad}, eşik {ANA_ESIK} sn)", egri)
    kaydet("oran", oran_kontrolu(veri))
    yazdir(f"izlenen oran >= {sonuc['oran']['oran_esigi']:.2f}", sonuc["oran"])


if __name__ == "__main__":
    main()
