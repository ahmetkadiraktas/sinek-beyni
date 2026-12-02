"""reels.csv satırlarından gözle denetim sayfası (kontrol.html) üretir; dış bağımlılık yok."""
import html
from pathlib import Path

STIL = """
:root{--bg:#f6f5f2;--kart:#fff;--yazi:#1d1d1f;--soluk:#6b6b70;--cizgi:#ddd;--uyari:#c62828;--uyari-bg:#fdecea;
--rozet:#eceae4;--vurgu:#1f6feb}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--kart:#1e1e21;--yazi:#ececf0;--soluk:#9a9aa2;--cizgi:#333;
--uyari:#ff6b6b;--uyari-bg:#3a1f1f;--rozet:#2c2c30;--vurgu:#58a6ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--yazi);font:14px/1.4 -apple-system,system-ui,sans-serif}
header,section{padding:12px 16px}h1{font-size:20px;margin:4px 0}h2{font-size:17px;margin:16px 0 6px}
.ozet{color:var(--soluk)}.filtre button{margin:4px 4px 0 0;padding:6px 10px;border:1px solid var(--cizgi);
background:var(--kart);color:var(--yazi);border-radius:6px;cursor:pointer}.filtre button.secili{border-color:var(--vurgu);color:var(--vurgu)}
.izgara{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px}
.kart{background:var(--kart);border:1px solid var(--cizgi);border-radius:8px;padding:8px}
.kart.belirsiz{border:2px solid var(--uyari);background:var(--uyari-bg)}
.ust{display:flex;justify-content:space-between;gap:6px;font-weight:600}.zaman{color:var(--soluk);font-size:12px}
.resimler{display:flex;gap:6px;margin:6px 0}.resimler figure{margin:0;flex:1}.resimler img{width:100%;height:auto;
border-radius:4px;display:block;background:#000}.resimler figcaption{font-size:11px;color:var(--soluk);text-align:center}
.rozet{display:inline-block;background:var(--rozet);border-radius:4px;padding:1px 6px;margin:2px 2px 0 0;font-size:12px}
.rozet.uyari{background:var(--uyari);color:#fff}
"""

BETIK = """
document.querySelectorAll('.filtre button').forEach(function(d){d.addEventListener('click',function(){
document.querySelectorAll('.filtre button').forEach(function(x){x.classList.remove('secili')});d.classList.add('secili');
var f=d.dataset.f;document.querySelectorAll('.kart').forEach(function(k){
k.style.display=(f==='hepsi'||k.dataset[f]==='1')?'':'none'})})});
"""


def dakika(sn: float) -> str:
    sn = float(sn)
    return f"{int(sn // 60)}:{sn % 60:04.1f}"


def rozetler(s: dict) -> list[tuple[str, bool]]:
    """(metin, uyarı mı) listesi."""
    r = []
    if s["bolum_turu"] != "reels":
        r.append((f"Reels dışı: {s['ekran_tipi']}", True))
    if str(s["sinir_emin"]) == "0":
        r.append(("sınır belirsiz", True))
    if s["sinir_turu"] in ("geri", "ekran_degisimi", "elle"):
        r.append((f"sınır: {s['sinir_turu']}", s["sinir_turu"] == "geri"))
    if s["ayni_reels_sira"] != "":
        r.append((f"#{s['ayni_reels_sira']} ile aynı Reels", False))
    if s["kesik"]:
        r.append((s["kesik"], False))
    if float(s["hiz2_sn"]) > 0:
        r.append((f"2x {s['hiz2_sn']} sn", False))
    if str(s["begeni"]) == "1":
        r.append(("beğenildi", False))
    if float(s["yorum_acik_sn"]) > 0:
        r.append((f"yorumlar {s['yorum_acik_sn']} sn", False))
    if s["video_suresi_sn"] != "":
        r.append((f"video ~{s['video_suresi_sn']} sn, oran {s['izlenen_oran']}", False))
    if s["dongu_sayisi"] not in ("", 0, "0"):
        r.append((f"döngü {s['dongu_sayisi']}", False))
    if s["yarim_kaydirma"] not in ("", 0, "0"):
        r.append((f"yarım kaydırma {s['yarim_kaydirma']}", False))
    return r


def kart(s: dict) -> str:
    kareler = s["kareler"].split(";")
    belirsiz = str(s["sinir_emin"]) == "0" or "dogrulanmadi" in s["notlar"]
    rozet_html = "".join(f'<span class="rozet{" uyari" if u else ""}">{html.escape(m)}</span>' for m, u in rozetler(s))
    resim = "".join(f'<figure><img loading="lazy" src="{html.escape(y)}" alt=""><figcaption>{e}</figcaption></figure>'
                    for y, e in ((kareler[0], "ilk"), (kareler[-1], "son")))
    return (f'<div class="kart{" belirsiz" if belirsiz else ""}" data-belirsiz="{int(belirsiz)}" '
            f'data-disi="{int(s["bolum_turu"] != "reels")}" data-isaretli="{int(len(rozetler(s)) > 0)}">'
            f'<div class="ust"><span>#{s["sira"]}</span><span>izleme {s["izleme_sn"]} sn</span></div>'
            f'<div class="zaman">{dakika(s["baslangic_sn"])} → {dakika(s["oturma_sn"])} (oturma) → '
            f'{dakika(s["bitis_sn"])} · {s["saat"]}</div><div class="resimler">{resim}</div>{rozet_html}</div>')


def ozet(satirlar: list[dict]) -> str:
    reels = [s for s in satirlar if s["bolum_turu"] == "reels"]
    belirsiz = sum(1 for s in satirlar if str(s["sinir_emin"]) == "0")
    toplam = sum(float(s["sure_sn"]) for s in satirlar)
    return (f"{len(satirlar)} bölüm, {len(reels)} Reels, {belirsiz} belirsiz sınır, "
            f"bölüm süreleri toplamı {toplam:.1f} sn")


def html_yaz(satirlar: list[dict], yol: Path) -> None:
    kayitlar = sorted({s["kayit"] for s in satirlar})
    bolumler = "".join(
        f'<section><h2>{html.escape(k)}</h2><p class="ozet">{ozet([s for s in satirlar if s["kayit"] == k])}</p>'
        f'<div class="izgara">{"".join(kart(s) for s in satirlar if s["kayit"] == k)}</div></section>'
        for k in kayitlar)
    filtre = ('<div class="filtre"><button class="secili" data-f="hepsi">Hepsi</button>'
              '<button data-f="belirsiz">Yalnız belirsiz</button><button data-f="disi">Reels dışı</button></div>')
    sayfa = (f'<!doctype html><html lang="tr"><head><meta charset="utf-8">'
             f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>Reels Kontrol</title>'
             f'<style>{STIL}</style></head><body><header><h1>Reels bölme kontrolü</h1>'
             f'<p class="ozet">Kırmızı çerçeve: sınırı otomatik olarak emin olunamayan bölüm. "ilk" kare oturmadan '
             f'0,3 sn sonra, "son" kare bir sonraki kaydırmadan hemen önce. Toplam: {ozet(satirlar)}.</p>{filtre}'
             f'</header>{bolumler}<script>{BETIK}</script></body></html>')
    yol.write_text(sayfa, encoding="utf-8")
