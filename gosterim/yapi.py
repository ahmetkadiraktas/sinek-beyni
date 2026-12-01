"""Gösterim için 3D yapı: sinek (FlyWire hücre gövdesi konumları) ve bizim devre (düzenli katmanlar).

Model verisi (bağlantılar) deneyle aynı devreden okunur; konumlar yalnız görsel içindir.
Önbellek: gosterim/onbellek/yapi_<kol>.json (deney dosyalarına yazılmaz).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from devre import Devre

KLASOR = Path("veri/flywire")
ONBELLEK = Path("gosterim/onbellek")
OLCEK = 10.0  # µm -> sahne birimi


def havuz_paylari(kc_mbon: np.ndarray, grup: np.ndarray) -> np.ndarray:
    """Her KC'nin sinaps payı kendi havuzunda (yaklaş/kaç); havuza sinapsı yoksa eşit dağıt. Yalnız görsel."""
    pay = np.zeros_like(kc_mbon, dtype=np.float32)
    for g in ("yaklas", "kac"):
        m = grup == g
        toplam = kc_mbon[:, m].sum(axis=1, keepdims=True)
        pay[:, m] = np.where(toplam > 0, kc_mbon[:, m] / np.maximum(toplam, 1e-9), 1 / m.sum())
    return pay


def baglanti_listeleri(devre: Devre, pay: np.ndarray, grup: np.ndarray) -> dict:
    """KC başına: dinlediği glomerüller; her havuzda en güçlü MBON; MBON payları (seyrek)."""
    hedef = [[int(np.argmax(np.where(grup == g, satir, -1))) for g in ("yaklas", "kac")] for satir in pay]
    paylar = [[[int(m), round(float(satir[m]), 3)] for m in np.flatnonzero(satir > 0.02)] for satir in pay]
    return {"kc_girdi": [np.flatnonzero(s).tolist() for s in devre.pn_kc], "kc_hedef": hedef, "kc_pay": paylar}


def _konumlar() -> pd.Series:
    c = pd.read_csv(KLASOR / "coordinates.csv.gz")
    c = c.groupby("root_id", as_index=False).first()
    xyz = np.stack(c["position"].str.strip("[]").str.split().apply(lambda v: np.array(v, float)).values) / 1000
    return pd.Series(list(xyz), index=c["root_id"].values)


def _sahne_koordinati(xyz: np.ndarray, merkez: np.ndarray) -> list:
    # FlyWire: x sağa, y aşağı, z derinlik. Sahnede y yukarı olsun.
    p = (np.asarray(xyz) - merkez) / OLCEK
    return np.round(np.column_stack([p[:, 0], -p[:, 1], -p[:, 2]]), 2).tolist()


def sinek_yapisi(devre: Devre, mb: dict, beyin_ornek=60000, tohum=0) -> dict:
    """Gerçek konumlar: bütün beyin (örneklem, toz), MB nöronları, 56 glomerül (PN gövdelerinin ortalaması)."""
    from flywire import noronlar
    konum = _konumlar()
    g = noronlar(pd.read_csv(KLASOR / "classification.csv.gz"), pd.read_csv(KLASOR / "consolidated_cell_types.csv.gz"))
    kc = np.stack(konum.reindex(g["kc"]["root_id"]).values)
    merkez = kc.mean(axis=0)
    rng = np.random.default_rng(tohum)
    beyin = np.stack(konum.values)[rng.choice(len(konum), min(beyin_ornek, len(konum)), replace=False)]
    pn = g["pn"].assign(xyz=konum.reindex(g["pn"]["root_id"]).values)
    glomerul = np.stack([np.mean(np.stack(pn[pn["glomerul"] == ad]["xyz"].values), axis=0) for ad in mb["glomeruller"]])
    secili = mb["mbon_grup"] != "notr"
    mbon = np.stack(konum.reindex(g["mbon"]["root_id"]).values)[secili]
    pay = havuz_paylari(mb["kc_mbon"][:, secili], mb["mbon_grup"][secili])
    apl_id = _apl_kimligi()
    return {
        "tur": "sinek",
        "beyin": _sahne_koordinati(beyin, merkez), "kc": _sahne_koordinati(kc, merkez),
        "kc_tip": mb["kc_tip"].tolist(), "glomerul": _sahne_koordinati(glomerul, merkez),
        "glomerul_ad": mb["glomeruller"].tolist(), "mbon": _sahne_koordinati(mbon, merkez),
        "mbon_grup": mb["mbon_grup"][secili].tolist(), "mbon_ad": mb["mbon_tip"][secili].tolist(),
        "pam": _sahne_koordinati(np.stack(konum.reindex(g["pam"]["root_id"]).values), merkez),
        "ppl1": _sahne_koordinati(np.stack(konum.reindex(g["ppl1"]["root_id"]).values), merkez),
        "apl": _sahne_koordinati(np.stack([konum[apl_id]]), merkez)[0] if apl_id in konum.index else [0, 0, 0],
        **baglanti_listeleri(devre, pay, mb["mbon_grup"][secili]),
    }


def _apl_kimligi() -> int:
    s = pd.read_csv(KLASOR / "classification.csv.gz")
    t = pd.read_csv(KLASOR / "consolidated_cell_types.csv.gz")
    d = s.merge(t, on="root_id")
    apl = d[(d["side"] == "right") & (d["primary_type"] == "APL")]["root_id"]
    return int(apl.iloc[0]) if len(apl) else -1


def _izgara(n: int, sutun: tuple, aralik: float, merkez: tuple) -> list:
    """n noktayı düzenli bir ızgaraya diz (2D ya da 3D), merkezde ortala."""
    eksenler = np.stack(np.meshgrid(*[np.arange(k) for k in sutun], indexing="ij"), axis=-1).reshape(-1, len(sutun))[:n]
    nokta = (eksenler - (np.array(sutun) - 1) / 2) * aralik
    if len(sutun) == 2:
        nokta = np.column_stack([np.zeros(n), nokta])
    return np.round(nokta + np.array(merkez), 2).tolist()


def _halka(n: int, merkez: tuple, yaricap: float) -> list:
    aci = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.round(np.column_stack([np.full(n, merkez[0]), merkez[1] + yaricap * np.cos(aci),
                                     merkez[2] + yaricap * np.sin(aci)]), 2).tolist()


def bizim_yapisi(devre: Devre) -> dict:
    """Düzenli katmanlar: soldan sağa koku düzlemi -> KC küpü -> iki çıkış nöronu. Konumlar yalnız görsel."""
    n_kc = devre.pn_kc.shape[0]
    kenar = int(np.ceil(n_kc ** (1 / 3)))
    pay = np.ones((n_kc, 2), dtype=np.float32)
    grup = np.array(["yaklas", "kac"])
    return {
        "tur": "bizim", "beyin": [],
        "kc": _izgara(n_kc, (kenar, kenar, kenar), 0.62, (0, 0, 0)), "kc_tip": ["KC"] * n_kc,
        "glomerul": _izgara(devre.pn_kc.shape[1], (7, 8), 1.25, (-16, 0, 0)),
        "glomerul_ad": [f"kanal {i + 1}" for i in range(devre.pn_kc.shape[1])],
        "mbon": [[14, 3.5, 0], [14, -3.5, 0]], "mbon_grup": grup.tolist(), "mbon_ad": ["yaklaş havuzu", "kaç havuzu"],
        "ppl1": _halka(8, (14, 3.5, 0), 2.2), "pam": _halka(24, (14, -3.5, 0), 2.2), "apl": [0, -7.5, 0],
        **baglanti_listeleri(devre, pay, grup),
    }


def yapi_al(ad: str, devre: Devre, mb: dict) -> dict:
    """Önbellekten ya da hesaplayarak: 'gercek' sinek konumları, 'bizim' düzenli katmanlar."""
    if ad == "bizim-evrim":  # kablolama göreve göre değişir (tarifteki girdi sayısı): önbelleğe yazılmaz
        return bizim_yapisi(devre)
    ad = ad.removesuffix("-evrim")  # sinek yapısında kablolar evrimli sürümde de aynı
    yol = ONBELLEK / f"yapi_{ad}.json"
    if yol.exists():
        return json.loads(yol.read_text())
    yapi = sinek_yapisi(devre, mb) if ad == "gercek" else bizim_yapisi(devre)
    ONBELLEK.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps(yapi, separators=(",", ":")))
    return yapi
