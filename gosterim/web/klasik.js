// Klasik görünüm: eski simülasyondaki paneller, aynı veriden 2D. Model hesabı yok.
const RENK = { yaklas: '#4c9bff', kac: '#ff9a3c', pn: '#a78bfa', kc: '#fde047', pam: '#34d399', ppl1: '#fb7185',
               yazi: '#d8ddf0', soluk: '#7d86a8', cizgi: 'rgba(120,140,220,.25)' };

function izgara(n) {  // n hücreyi kareye en yakın dikdörtgene diz
  let en = [1, n];
  for (let r = 1; r * r <= n; r++) if (n % r === 0) en = [r, n / r];
  return en;
}

function karistir(a, b, u) {
  const p = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const [x, y] = [p(a), p(b)];
  return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * u)).join(',')})`;
}

export class Klasik {
  constructor(tuval) { this.c = tuval; this.g = tuval.getContext('2d'); }

  boyutla() {
    const o = devicePixelRatio || 1;
    this.c.width = innerWidth * o; this.c.height = innerHeight * o;
    this.g.setTransform(o, 0, 0, o, 0, 0);
  }

  baslik(x, y, metin) { this.g.fillStyle = RENK.soluk; this.g.font = '13px -apple-system,sans-serif'; this.g.fillText(metin, x, y); }

  ciz({ a, t, foto, clip, wy, wk, adimlar, n, n_egitim, toplam, siniflar, ustBosluk = 260 }) {
    const g = this.g, W = innerWidth, H = innerHeight;
    if (this.c.width !== Math.round(W * (devicePixelRatio || 1))) this.boyutla();
    g.fillStyle = '#05070f'; g.fillRect(0, 0, W, H);
    const ust = ustBosluk, yuk = Math.max(150, Math.min(330, H - ust - 230)), sol = 24;
    const genis = [0.15, 0.09, 0.17, 0.39, 0.12].map(o => o * (W - 2 * sol - 60));
    let x = sol;
    // 1) fotoğraf
    this.baslik(x, ust - 8, '1) Fotoğraf');
    if (foto?.complete && foto.naturalWidth) { const k = Math.min(genis[0], yuk); g.drawImage(foto, x, ust, k, k); }
    x += genis[0] + 15;
    // 2) CLIP 512 = 32 x 16
    this.baslik(x, ust - 8, '2) CLIP 512');
    if (clip) {
      const h = yuk / 32, w = genis[1] / 16;
      clip.forEach((v, i) => {
        const u = Math.max(-1, Math.min(1, v / 0.12));
        g.fillStyle = u > 0 ? `rgba(255,90,70,${u})` : `rgba(70,130,255,${-u})`;
        g.fillRect(x + (i % 16) * w, ust + Math.floor(i / 16) * h, w - 0.5, h - 0.5);
      });
    }
    x += genis[1] + 15;
    // 3) 56 koku kanalı
    this.baslik(x, ust - 8, `3) ${a.koku.length} kanal`);
    const sh = yuk / a.koku.length;
    a.koku.forEach((v, i) => { g.fillStyle = RENK.pn; g.fillRect(x, ust + i * sh, v * genis[2], Math.max(1, sh - 1)); });
    x += genis[2] + 15;
    // 4) KC ızgarası: zemin öğrenilen taraf, sarı aktif
    const [r, s] = izgara(wy.length), kw = genis[3] / s, kh = yuk / r;
    this.baslik(x, ust - 8, `4) ${wy.length} KC · sarı yanan · mavi ${siniflar[1]}, turuncu ${siniflar[0]} öğrenmiş`);
    for (let i = 0; i < wy.length; i++) {
      const dlt = Math.max(-1, Math.min(1, wy[i] - wk[i]));
      g.fillStyle = karistir('#20243a', dlt > 0 ? RENK.yaklas : RENK.kac, Math.min(1, Math.abs(dlt) * 2));
      g.fillRect(x + (i % s) * kw, ust + Math.floor(i / s) * kh, kw - 0.3, kh - 0.3);
    }
    if (t >= 0.28) for (const i of a.aktif) {
      g.fillStyle = RENK.kc; g.beginPath();
      g.arc(x + (i % s + 0.5) * kw, ust + (Math.floor(i / s) + 0.5) * kh, Math.max(2, kw * 0.55), 0, 7); g.fill();
    }
    x += genis[3] + 15;
    // 5) MBON havuzları
    this.baslik(x, ust - 8, '5) MBON');
    const maks = Math.max(a.yaklas, a.kac, 1), bw = genis[4] / 2 - 8;
    [[`kaç: ${siniflar[0]}`, a.kac, RENK.kac], [`yaklaş: ${siniflar[1]}`, a.yaklas, RENK.yaklas]].forEach(([ad, v, renk], i) => {
      const h = t >= 0.52 ? v / maks * (yuk - 30) : 0;
      g.fillStyle = renk; g.fillRect(x + i * (bw + 16), ust + yuk - 20 - h, bw, h);
      g.fillStyle = RENK.yazi; g.font = '12px -apple-system,sans-serif'; g.fillText(ad, x + i * (bw + 16), ust + yuk - 4);
    });
    if (t >= 0.52 && a.etiket !== null && a.etiket !== undefined) {  // karar: doğruysa yeşil, yanlışsa kırmızı
      g.fillStyle = a.dogru ? '#34d399' : '#fb7185'; g.font = '700 15px "Space Grotesk", sans-serif';
      g.fillText(`${siniflar[a.karar]} ${a.dogru ? '✓ bildi' : '✗ bilemedi'}`, x, ust + yuk + 40);
    }
    if (a.egitimde && t >= 0.74) {
      g.fillStyle = a.etiket === 1 ? RENK.pam : RENK.ppl1; g.font = '600 13px -apple-system,sans-serif';
      g.fillText(a.etiket === 1 ? `PAM: ödül (${siniflar[1]})` : `PPL1: ceza (${siniflar[0]})`, x, ust + yuk + 18);
    }
    this.egri(sol, ust + yuk + 40, W - 2 * sol, Math.min(170, H - ust - yuk - 140), adimlar, n, n_egitim, toplam);
  }

  egri(x, y, w, h, adimlar, n, ne, top) {
    const g = this.g;
    this.baslik(x, y - 8, 'Başarı: eğitimde son 50 fotoğraf, testte toplam');
    g.strokeStyle = RENK.cizgi; g.strokeRect(x, y, w, h);
    g.beginPath(); g.moveTo(x, y + h / 2); g.lineTo(x + w, y + h / 2); g.stroke();
    const xx = i => x + i / top * w, yy = v => y + h - v * h;
    g.strokeStyle = RENK.pam; g.lineWidth = 1.5; g.beginPath();
    for (let i = 0; i <= Math.min(n, ne - 1); i++) {
      const p = adimlar.slice(Math.max(0, i - 49), i + 1);
      const v = p.filter(a => a.dogru).length / p.length;
      i === 0 ? g.moveTo(xx(i), yy(v)) : g.lineTo(xx(i), yy(v));
    }
    g.stroke();
    if (n >= ne) {
      g.strokeStyle = RENK.ppl1; g.beginPath(); let dogru = 0;
      for (let i = ne; i <= n; i++) { dogru += adimlar[i].dogru; const v = dogru / (i - ne + 1); i === ne ? g.moveTo(xx(i), yy(v)) : g.lineTo(xx(i), yy(v)); }
      g.stroke();
    }
    g.lineWidth = 1;
  }
}
