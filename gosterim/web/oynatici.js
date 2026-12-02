// Oynatıcı: sunucudan eğitim akışını alır, denemeleri sırayla oynatır, arayüzü günceller.
// Bağlantı gücü değerleri ve kararlar sunucudan gelir (deneydeki model); öğrenme kuralı burada yeniden yazılmaz.
import { Beyin3D } from './beyin3d.js';
import { kendinKur, kartGoster, kartGizle, galeriSifirla } from './kendin.js';
import { Klasik } from './klasik.js';
import { Makine } from './makine.js';

// Bir deneme: önce CLIP makinesi (0..ON), sonra beyin (t = 0..1)
const ON = 0.32;
const FAZ = [[0, 'koku'], [0.28, 'kc'], [0.52, 'mbon'], [0.74, 'dopamin']];
const ADIM_SIRA = ['clip', 'koku', 'kc', 'mbon', 'dopamin'];
const FAZ_METNI = {
  clip: 'CLIP makinesi: fotoğraf 512 sayıya öğütülüyor, 56 kokuya süzülüyor',
  koku: 'Koku geliyor: 56 glomerül fotoğrafın kokusuyla ateşliyor',
  kc: 'Kenyon hücreleri: en güçlü olanlar ateşliyor, APL gerisini bastırıyor',
  mbon: () => `Çıkış nöronları oyluyor: yaklaş (${SINIF[1]}) mı, kaç (${SINIF[0]}) mı?`,
  odul: "Dopamin PAM (ödül): aktif KC'lerin 'kaç' bağlantıları zayıflıyor",
  ceza: "Dopamin PPL1 (ceza): aktif KC'lerin 'yaklaş' bağlantıları zayıflıyor",
  test: 'Test: dopamin yok, sinek kendi başına karar veriyor',
};
const KOL_ADI = { gercek: 'sinek yapısı (FlyWire)', bizim: 'bizim devre', 'gercek-evrim': 'sinek yapısı · evrimli',
                  'bizim-evrim': 'bizim devre · evrimli' };
let SINIF = ['kedi', 'köpek'];  // görevden: [etiket 0 = kaç, etiket 1 = yaklaş]
const BIYO_SURE = 0.5;
const $ = id => document.getElementById(id);
const faz = t => FAZ.filter(([b]) => t >= b).pop()[1];
const al = yol => fetch(yol).then(async r => {
  if (r.ok) return r.json();
  const govde = await r.json().catch(() => ({}));
  throw new Error(govde.cozum ? `${govde.hata} → ${govde.cozum}` : (govde.hata || yol));
});
const kacis = m => String(m).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const OYNAT_SVG = '<svg viewBox="0 0 24 24" fill="#fff"><path d="M7 5l12 7-12 7z"/></svg>';
const DURDUR_SVG = '<svg viewBox="0 0 24 24" fill="#fff"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>';

const d = { gorev: 'kedi-kopek', taban: 'gercek', evrim: false, kol: 'gercek', adimlar: [], n: 0, T: 0, t: 0, hiz: 1,
            oynuyor: true, wy: null, wk: null, uygulandi: false, clipler: {} };
const beyin = new Beyin3D($('sahne'));
const klasik = new Klasik($('klasik_tuval'));
const makine = new Makine($('makine'));
const aktifAdim = () => d.deneme ? d.deneme.adim : d.adimlar[d.n];
let parlak = {};
const onbellek = {}, yapilar = {};

// --- veri ----------------------------------------------------------------------------------------
const yapiAnahtari = kol => kol === 'bizim-evrim' ? `${kol}:${d.gorev}` : kol.replace('-evrim', '');

async function kolVerisi(kol) {
  const anahtar = `${d.gorev}:${kol}`, g = `gorev=${d.gorev}`;
  if (!onbellek[anahtar]) {
    const ya = yapiAnahtari(kol);
    yapilar[ya] = yapilar[ya] || await al(`/api/yapi?${g}&kol=${kol}`);
    const ozet = await al(`/api/ozet?${g}`);
    const parcalar = [];
    for (let bas = 0; bas < ozet[kol].toplam; bas += 250) parcalar.push(al(`/api/akis?${g}&kol=${kol}&bas=${bas}&adet=250`));
    onbellek[anahtar] = { ozet: ozet[kol], yapi: yapilar[ya], adimlar: (await Promise.all(parcalar)).flat() };
  }
  return onbellek[anahtar];
}

async function kolKur(kol, adim) {
  const v = await kolVerisi(kol), w = await al(`/api/agirlik?gorev=${d.gorev}&kol=${kol}&adim=${adim}`);
  return { ...v, kol, wy: Float32Array.from(w.yaklas), wk: Float32Array.from(w.kac) };
}

function kolUygula(k) {
  Object.assign(d, { kol: k.kol, ozet: k.ozet, yapi: k.yapi, adimlar: k.adimlar, wy: k.wy, wk: k.wk });
  SINIF = k.ozet.siniflar;
  $('lj_yaklas').textContent = `yaklaş MBON = ${SINIF[1]}`; $('lj_kac').textContent = `kaç MBON = ${SINIF[0]}`;
  parlak = { glom: new Float32Array(k.yapi.glomerul.length), mbon: new Float32Array(k.yapi.mbon.length),
             pam: new Float32Array(k.yapi.pam.length), ppl1: new Float32Array(k.yapi.ppl1.length), apl: 0, kc: new Float32Array(400) };
  $('y_sinek').classList.toggle('secili', d.taban === 'gercek'); $('y_bizim').classList.toggle('secili', d.taban === 'bizim');
  $('y_evrim').classList.toggle('acik', d.evrim);
  const o = k.ozet;
  $('tarif').style.display = d.evrim ? 'block' : 'none';
  $('tarif').textContent = d.evrim ? `🧬 ${o.tarif} · seyreklik %${Math.round(100 * o.seyreklik)}, hız ${o.hiz}, dereceli ${o.dereceli}` : '';
}

function clipAl(a) {  // makine için o fotoğrafın CLIP sayıları
  if (!a || a.indeks === undefined) return;
  const anahtar = `${d.gorev}:${a.indeks}`;
  if (!d.clipler[anahtar]) d.clipler[anahtar] = al(`/api/clip?gorev=${d.gorev}&kol=${d.kol}&indeks=${a.indeks}`)
    .then(c => (d.clipler[anahtar] = c)).catch(() => null);
}
const clipHazir = a => {
  if (d.deneme?.secim.clip) return d.deneme.secim.clip;
  const c = a && d.clipler[`${d.gorev}:${a.indeks}`];
  return Array.isArray(c) ? c : null;
};

// --- doğruluk tablosu: bu ekrandaki test (tek bölme) + deney ortalaması (SONUCLAR.md) ----------------
const yuzde = x => x === null || x === undefined ? '–' : `%${(100 * x).toFixed(1)}`;
async function skorYukle() {
  const t = await al(`/api/skor?gorev=${d.gorev}`);
  d.skor = t; skorCiz();
}
function skorCiz() {
  if (!d.skor) return;
  $('skor_satirlar').innerHTML = d.skor.satirlar.map(s => `
    <div class="satir ${s.kol === d.kol ? 'secili' : ''} ${s.kol === 'lojistik' ? 'kiyas' : ''}" title="${s.not || ''}">
      <span>${s.ad}</span><span class="yuzde">${yuzde(s.ekran)}</span><span class="deney">${yuzde(s.deney)}</span>
      <span class="bar"><i style="width:${100 * s.ekran}%"></i></span></div>`).join('');
  const notlar = [...new Set(d.skor.satirlar.filter(s => s.not).map(s => s.not))].join(' · ');
  $('skor_not').textContent = `ekran: bu sayfadaki ${d.skor.test_sayisi} test fotoğrafı (tek bölme) · deney: ${notlar || 'yok'} · çizgi: şans %50`;
}

// --- akış ----------------------------------------------------------------------------------------
async function yukle() {
  const gorevler = await al('/api/gorevler');
  // Verisi olmayan görevler listede kapalı; hangi komutla açılacağı sağ panelde yazar.
  $('gorev').innerHTML = gorevler.map(g => `<option value="${g.ad}"${g.hazir ? '' : ' disabled'}>${kacis(g.baslik)}${g.hazir ? '' : ' (veri yok)'}</option>`).join('');
  const ilk = gorevler.find(g => g.hazir);
  if (!ilk) { $('yukleniyor').textContent = 'Hiçbir görevin verisi yok (bkz. VERI.md)'; return; }
  d.gorev = ilk.ad; $('gorev').value = d.gorev;
  const eksikler = gorevler.filter(g => !g.hazir);
  $('veri_notu').innerHTML = eksikler.length ? '<b>Veri yok, listede kapalı:</b>' + eksikler.map(g =>
    `<div>${kacis(g.baslik)}: <code>${kacis(g.cozum)}</code></div>`).join('') : '';
  $('gorev').onchange = e => gorevDegistir(e.target.value);
  const k = await kolKur(d.kol, 0);
  kolUygula(k);
  beyin.yapiYukle(k.yapi); beyin.kcRenkleri(d.wy, d.wk);
  denemeBaslat(0);
  skorYukle();
  const an = parseFloat(new URLSearchParams(location.search).get('an'));  // ?an=0.15: o anda durdur (gösterim / ekran görüntüsü)
  if (!Number.isNaN(an)) { d.T = an; oynat(false); }
  $('yukleniyor').remove();
  requestAnimationFrame(dongu);
}

async function gorevDegistir(gorev) {
  if (gorev === d.gorev || d.degisiyor) return;
  d.degisiyor = true; $('asama').textContent = 'görev hazırlanıyor… (ilk seferde dört kol eğitiliyor)';
  const onceki = d.gorev;
  d.deneme = null; kartGizle(); d.gorev = gorev;
  let k;
  try { k = await kolKur(d.kol, 0); }
  catch (hata) {  // veri yok ya da sunucu hatası: eski göreve dön, nedeni göster
    d.gorev = onceki; $('gorev').value = onceki; $('asama').textContent = hata.message; d.degisiyor = false; return;
  }
  const eskiYapi = d.yapi;
  kolUygula(k);
  if (k.yapi !== eskiYapi) beyin.yapiYukle(k.yapi, false);
  beyin.kcRenkleri(d.wy, d.wk); denemeBaslat(0);
  galeriSifirla(); d.cizilenN = -1; d.degisiyor = false;
  skorYukle();
}

// Dört kol aynı fotoğraf sırasını kullanır (aynı bölme); geçişte aynı adımdan devam edilir.
async function yapiDegistir(taban, evrim) {
  const kol = taban + (evrim ? '-evrim' : '');
  if (kol === d.kol || beyin.gecis || d.degisiyor) return;
  d.degisiyor = true;
  const n = d.n, deneme = d.deneme;
  const k = await kolKur(kol, deneme ? d.ozet.toplam : n + (d.uygulandi ? 1 : 0));
  d.taban = taban; d.evrim = evrim;
  if (k.yapi !== d.yapi) await beyin.gecisBaslat(k.yapi);
  kolUygula(k); beyin.kcRenkleri(d.wy, d.wk);
  if (deneme) denemeyiOynat(deneme.secim); else denemeBaslat(n, d.T);
  d.degisiyor = false; skorCiz();
}

function agirlikUygula(a) {
  a.degisen.forEach((k, i) => { d.wy[k] = a.yeni_yaklas[i]; d.wk[k] = a.yeni_kac[i]; });
}

function denemeBaslat(n, T = 0) {
  d.n = n; d.T = T; d.t = 0; d.uygulandi = false; d.flasYapildi = false;
  const a = d.adimlar[n];
  beyin.denemeKur(a.aktif);
  d.mbonAkt = mbonAktivitesi(a.aktif);
  $('foto').src = a.resim; $('foto').className = '';
  clipAl(a); clipAl(d.adimlar[n + 1]);
}

// Görsel: havuz değerini (modelden) KC'nin sinaps paylarına göre MBON'lara dağıt
function mbonAktivitesi(aktif) {
  const akt = new Float32Array(d.yapi.mbon.length);
  for (const k of aktif) for (const [m, pay] of d.yapi.kc_pay[k])
    akt[m] += pay * (d.yapi.mbon_grup[m] === 'yaklas' ? d.wy[k] : d.wk[k]);
  return akt;
}

// --- kendin test et: eğitilmiş sineğe tek fotoğraf, dopamin yok --------------------------------
async function kendinDene(secim) {
  if (!d.deneme) d.kayit = { taban: d.taban, evrim: d.evrim, n: d.n, wy: d.wy, wk: d.wk };
  const w = await al(`/api/agirlik?gorev=${d.gorev}&kol=${d.kol}&adim=${d.ozet.toplam}`);
  d.wy = Float32Array.from(w.yaklas); d.wk = Float32Array.from(w.kac);
  beyin.kcRenkleri(d.wy, d.wk);
  if (secim.indeks !== undefined) clipAl({ indeks: secim.indeks });
  denemeyiOynat(secim);
}

function denemeyiOynat(secim) {
  const s = secim.sonuclar[d.kol];
  d.deneme = { secim, kartGosterildi: false, adim: { aktif: s.aktif, koku: s.koku, yaklas: s.yaklas, kac: s.kac,
    karar: s.karar, etiket: secim.etiket, dogru: s.dogru, egitimde: false, resim: secim.resim, indeks: secim.indeks } };
  d.T = 0; d.t = 0; d.flasYapildi = false; oynat(true); kartGizle();
  beyin.denemeKur(s.aktif); d.mbonAkt = mbonAktivitesi(s.aktif);
  $('foto').src = secim.resim; $('foto').className = '';
}

async function kendindenCik() {
  if (!d.deneme) return;
  const k = d.kayit; d.deneme = null; kartGizle();
  if (k.taban !== d.taban || k.evrim !== d.evrim) await yapiDegistir(k.taban, k.evrim);
  d.wy = k.wy; d.wk = k.wk; beyin.kcRenkleri(d.wy, d.wk); denemeBaslat(k.n);
}

function sonraki() {
  if (d.deneme) {
    d.T = 1 + ON;
    if (!d.deneme.kartGosterildi) { kartGoster(d.deneme.secim.sonuclar, d.kol, d.deneme.adim.etiket, SINIF, KOL_ADI); d.deneme.kartGosterildi = true; }
    return;
  }
  const a = d.adimlar[d.n];
  if (a.egitimde && !d.uygulandi) agirlikUygula(a);
  if (d.n + 1 < d.adimlar.length) denemeBaslat(d.n + 1);
  else { d.T = 1 + ON; oynat(false); }
  beyin.kcRenkleri(d.wy, d.wk);
}

function hizliIlerle(adet) {
  const son = Math.min(d.adimlar.length - 1, d.n + adet);
  for (let i = d.n; i < son; i++) if (d.adimlar[i].egitimde) agirlikUygula(d.adimlar[i]);
  denemeBaslat(son); beyin.kcRenkleri(d.wy, d.wk);
}

// --- atımlar (görsel; aktiviteden Poisson) -----------------------------------------------------
const poisson = (oran, dt) => Math.random() < oran * dt;

function atimlar(dt) {
  const a = aktifAdim(), t = d.t, f = faz(t), basladi = d.T >= ON, sonu = t < 0.92 && basladi;
  const glomAtti = a.koku.map(k => poisson(2 + 70 * k * sonu, dt));
  const kcAtti = beyin.aktif.map(() => poisson(t >= 0.28 && sonu ? 45 : 0.3, dt));
  const maks = Math.max(1e-9, ...d.mbonAkt);
  const mbonAtti = Array.from(d.mbonAkt, v => poisson(3 + (t > 0.52 && t < 0.95 ? 70 * v / maks : 0), dt));
  const dop = a.egitimde && f === 'dopamin';
  const pamAtti = Array.from(parlak.pam, () => poisson(dop && a.etiket === 1 ? 90 : 1, dt));
  const ppl1Atti = Array.from(parlak.ppl1, () => poisson(dop && a.etiket === 0 ? 90 : 1, dt));
  const sonum = (dizi, atti) => atti.forEach((x, i) => { dizi[i] = dizi[i] * 0.8 + (x ? 1 : 0); });
  sonum(parlak.glom, glomAtti); sonum(parlak.kc, kcAtti); sonum(parlak.mbon, mbonAtti);
  sonum(parlak.pam, pamAtti); sonum(parlak.ppl1, ppl1Atti);
  parlak.apl = parlak.apl * 0.8 + (poisson(f === 'kc' && basladi ? 60 : 2, dt) ? 1 : 0);
  beyin.darbeEkle(glomAtti, kcAtti, t);
}

// --- ana döngü ---------------------------------------------------------------------------------
let onceki = performance.now();
function dongu(simdi) {
  const dt = Math.min(0.05, (simdi - onceki) / 1000); onceki = simdi;
  if (beyin.gecis || d.degisiyor) {
    if (beyin.gecis) beyin.gecisKaresi(simdi);
    requestAnimationFrame(dongu); return;
  }
  const hizli = d.hiz >= 40 && !d.deneme;
  if (d.oynuyor) {
    if (hizli) { hizliIlerle(Math.max(1, Math.round(d.hiz * dt))); d.T = ON + 0.6; }
    else { d.T += dt * Math.min(d.hiz, d.deneme ? 2 : 40); if (d.T >= 1 + ON) sonraki(); }
  }
  d.t = Math.max(0, Math.min(1, d.T - ON));
  const a = aktifAdim();
  if (a.egitimde && !d.uygulandi && d.t >= 0.86) { agirlikUygula(a); d.uygulandi = true; beyin.kcRenkleri(d.wy, d.wk); }
  if (!d.flasYapildi && d.t >= 0.52 && !hizli) karariGoster(a);
  atimlar(Math.min(0.03, BIYO_SURE * dt * Math.min(d.hiz, 4) * (d.oynuyor ? 1 : 0.4)));
  beyin.darbeleriIlerlet(dt * Math.min(d.hiz, 4) * 2.2 * (d.oynuyor ? 1 : 0.4));
  const dopamin = a.egitimde && faz(d.t) === 'dopamin' && d.T >= ON
    ? { odul: a.etiket === 1, guc: Math.sin(Math.PI * (d.t - 0.74) / 0.26) } : null;
  if (d.klasik) klasikCiz(a);
  else beyin.kare({ t: d.T < ON ? 0 : d.t, glomParlak: parlak.glom, kcParlak: parlak.kc, mbonParlak: parlak.mbon,
                    mbonAkt: d.mbonAkt, pamParlak: parlak.pam, ppl1Parlak: parlak.ppl1, aplParlak: parlak.apl,
                    wy: d.wy, wk: d.wk, dopamin });
  const makineGorunur = !d.klasik && !hizli;
  $('makine').style.opacity = makineGorunur ? 1 : 0;
  if (makineGorunur) makine.ciz({ m: d.T / ON * 1.0, foto: $('foto'), clip: clipHazir(a), koku: a.koku, dt });
  arayuz(a);
  requestAnimationFrame(dongu);
}

// karar anı: doğruysa yeşil, yanlışsa kırmızı (çerçeve + ekran kenarında parlama)
function karariGoster(a) {
  d.flasYapildi = true;
  if (a.etiket === null || a.etiket === undefined) return;
  const sinif = a.dogru ? 'dogru' : 'yanlis';
  $('foto').className = sinif;
  const f = $('flas'); f.className = ''; void f.offsetWidth; f.className = sinif;
}

function klasikCiz(a) {
  klasik.ciz({ a, t: d.t, foto: $('foto'), clip: clipHazir(a), wy: d.wy, wk: d.wk, adimlar: d.adimlar,
               n: d.deneme ? d.adimlar.length - 1 : d.n, n_egitim: d.ozet.n_egitim, toplam: d.ozet.toplam, siniflar: SINIF,
               ustBosluk: $('ust').getBoundingClientRect().bottom + 34 });
}

// --- arayüz ------------------------------------------------------------------------------------
function arayuz(a) {
  const adim = d.T < ON ? 'clip' : faz(d.t), sira = ADIM_SIRA.indexOf(adim);
  [...$('adimlar').children].forEach((s, i) => { s.className = i < sira ? 'gecti' : i === sira ? 'simdi' : ''; });
  const anahtar = adim === 'dopamin' ? (a.egitimde ? (a.etiket === 1 ? 'odul' : 'ceza') : 'test') : adim;
  const metin = FAZ_METNI[anahtar];
  $('faz').textContent = `${sira + 1} · ${typeof metin === 'function' ? metin() : metin}`;
  const karar = d.t >= 0.52;
  const rozet = a.etiket === null || a.etiket === undefined ? '' :
    `<span class="rozet ${a.dogru ? 'dogru' : 'yanlis'}">${a.dogru ? '✓ bildi' : '✗ bilemedi'}</span>`;
  const sinek = `sinek: <b>${SINIF[a.karar]}</b>`;
  $('karar').innerHTML = d.deneme
    ? (karar ? `${sinek} ${rozet}` : (a.etiket === null ? 'senin fotoğrafın' : `doğru cevap: ${SINIF[a.etiket]}`))
    : `gerçek: <b>${SINIF[a.etiket]}</b>${karar ? ` · ${sinek} ${rozet}` : ''}`;
  const ne = d.ozet.n_egitim;
  $('asama').textContent = d.deneme ? `kendin test et · eğitimi bitmiş sinek · dopamin yok · ${KOL_ADI[d.kol]}`
    : (a.egitimde ? `eğitim · fotoğraf ${d.n + 1}/${ne} · dopaminle öğreniyor` :
      `test · fotoğraf ${d.n + 1 - ne}/${d.ozet.toplam - ne} · dopamin yok`) + ` · ${KOL_ADI[d.kol]}`;
  let ty = 0, tk = 0; for (let i = 0; i < d.wy.length; i++) { ty += d.wy[i]; tk += d.wk[i]; }
  $('g_yaklas').style.width = `${Math.min(100, 100 * ty / d.wy.length)}%`; $('g_kac').style.width = `${Math.min(100, 100 * tk / d.wk.length)}%`;
  if (d.n !== d.cizilenN) { egriCiz(); d.cizilenN = d.n; }
}

function egriCiz() {
  const c = $('egri'), g = c.getContext('2d'), W = c.width, H = c.height, ne = d.ozet.n_egitim, top = d.ozet.toplam;
  g.clearRect(0, 0, W, H);
  g.strokeStyle = 'rgba(148,163,255,.18)'; g.setLineDash([6, 6]); g.beginPath(); g.moveTo(0, H / 2); g.lineTo(W, H / 2); g.stroke(); g.setLineDash([]);
  const ciz = (bas, son, renk, kayan) => {
    let deger = 0, sayi = 0; const noktalar = [];
    for (let i = bas; i <= Math.min(son, d.n); i++) {
      if (kayan) { const p = d.adimlar.slice(Math.max(bas, i - 49), i + 1); deger = p.filter(x => x.dogru).length / p.length; }
      else { sayi++; deger += (d.adimlar[i].dogru - deger) / sayi; }
      noktalar.push([i / top * W, H - deger * H * 0.92]);
    }
    if (noktalar.length > 1) {
      const grad = g.createLinearGradient(0, 0, 0, H); grad.addColorStop(0, renk + '55'); grad.addColorStop(1, renk + '00');
      g.fillStyle = grad; g.beginPath(); g.moveTo(noktalar[0][0], H); noktalar.forEach(([x, y]) => g.lineTo(x, y));
      g.lineTo(noktalar.at(-1)[0], H); g.fill();
      g.strokeStyle = renk; g.lineWidth = 3; g.beginPath(); noktalar.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.stroke();
    }
    return deger;
  };
  const egitim = ciz(0, ne - 1, '#34d399', true);
  const testte = d.n >= ne;
  const test = testte ? ciz(ne, top - 1, '#2dd4ff', false) : 0;
  $('basari_baslik').textContent = testte ? 'Test başarısı' : 'Eğitimde başarı (son 50)';
  $('basari_buyuk').textContent = `%${(100 * (testte ? test : egitim)).toFixed(1)}`;
  $('basari_alt').textContent = testte ? `${d.n + 1 - ne} test fotoğrafı · şans %50` : `${d.n + 1}/${ne} eğitim fotoğrafı · şans %50`;
}

function oynat(acik) { d.oynuyor = acik; $('oynat').innerHTML = acik ? DURDUR_SVG : OYNAT_SVG; }

$('oynat').onclick = () => oynat(!d.oynuyor);
$('hizlar').onclick = e => {
  const b = e.target.closest('button'); if (!b) return;
  d.hiz = parseFloat(b.dataset.hiz);
  [...$('hizlar').children].forEach(x => x.classList.toggle('secili', x === b));
};
$('klasik').onclick = () => {
  d.klasik = !d.klasik; $('klasik').classList.toggle('secili', d.klasik);
  $('sahne').style.display = d.klasik ? 'none' : 'block'; $('klasik_tuval').style.display = d.klasik ? 'block' : 'none';
  $('sag').style.display = d.klasik ? 'none' : ''; $('makine').style.display = d.klasik ? 'none' : '';
};
kendinKur({ sec: kendinDene, cik: kendindenCik, gorev: () => d.gorev });
$('y_sinek').onclick = () => yapiDegistir('gercek', d.evrim);
$('y_bizim').onclick = () => yapiDegistir('bizim', d.evrim);
$('y_evrim').onclick = e => { e.preventDefault(); yapiDegistir(d.taban, !d.evrim); };
$('teste').onclick = () => { if (d.n < d.ozet.n_egitim) hizliIlerle(d.ozet.n_egitim - d.n); };
addEventListener('keydown', e => { if (e.code === 'Space') { e.preventDefault(); $('oynat').click(); } });

yukle().catch(h => { $('yukleniyor').textContent = 'Yüklenemedi: ' + h.message; });
