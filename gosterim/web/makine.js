// CLIP makinesi: fotoğraf girer, çarklar döner, 512 sayı dökülür, 56 kokuya süzülür, beyne uçar.
// Dökülen kareler o fotoğrafın gerçek CLIP değerleri; çubuklar sineğe giden gerçek 56 koku.
const W = 300, H = 430;
const RENK = { pn: '#a78bfa', kirmizi: [255, 99, 99], mavi: [96, 165, 250], cizgi: 'rgba(148,163,255,.35)', yazi: '#c7d2fe', soluk: '#7c86b5' };

const kolay = u => u < 0 ? 0 : u > 1 ? 1 : u * u * (3 - 2 * u);
const aralik = (m, a, b) => kolay((m - a) / (b - a));

export class Makine {
  constructor(tuval) {
    this.c = tuval; this.g = tuval.getContext('2d');
    const o = devicePixelRatio || 1;
    tuval.width = W * o; tuval.height = H * o; this.g.setTransform(o, 0, 0, o, 0, 0);
    this.aci = 0; this.yer = Array.from({ length: 512 }, (_, i) => ({ x: 0, y: 0, b: Math.floor(i * 56 / 512) }));
  }

  // m: makine ilerlemesi 0..1.3 (1'den sonra çubuklar beyne doğru uçar); dt: saniye
  ciz({ m, foto, clip, koku, dt }) {
    const g = this.g;
    g.clearRect(0, 0, W, H);
    this.aci += dt * (0.6 + 9 * aralik(m, 0.18, 0.3) * (1 - aralik(m, 0.62, 0.75)));
    this.baslik(m);
    this.huni();
    this.fotograf(foto, m);
    this.govde(m);
    this.kareler(clip, koku, m);
  }

  baslik(m) {
    const g = this.g;
    g.font = '600 11px "Space Grotesk", sans-serif'; g.fillStyle = RENK.soluk; g.textAlign = 'left';
    g.fillText('CLIP MAKİNESİ', 16, 18);
    const adim = m < 0.3 ? 'fotoğraf giriyor' : m < 0.62 ? '512 sayıya öğütülüyor' : m < 1 ? '56 kokuya süzülüyor' : 'kokular beyne gidiyor';
    g.fillStyle = RENK.yazi; g.font = '500 12px Inter, sans-serif'; g.fillText(adim, 16, 34);
  }

  huni() {
    const g = this.g;
    const grad = g.createLinearGradient(80, 52, 220, 110);
    grad.addColorStop(0, 'rgba(124,92,255,.55)'); grad.addColorStop(1, 'rgba(45,212,255,.55)');
    g.strokeStyle = grad; g.lineWidth = 2; g.fillStyle = 'rgba(20,24,48,.6)';
    g.beginPath(); g.moveTo(88, 56); g.lineTo(212, 56); g.lineTo(172, 108); g.lineTo(128, 108); g.closePath(); g.fill(); g.stroke();
  }

  fotograf(foto, m) {
    if (!foto?.complete || !foto.naturalWidth || m > 0.34) return;
    const g = this.g, u = aralik(m, 0, 0.3), boy = 86 - 50 * u, x = 150 - boy / 2, y = -40 + 120 * u;
    g.save(); g.globalAlpha = 1 - aralik(m, 0.24, 0.34);
    g.beginPath(); g.rect(0, 0, W, 108); g.clip();
    g.shadowColor = 'rgba(45,212,255,.6)'; g.shadowBlur = 18;
    g.drawImage(foto, x, y, boy, boy); g.restore();
  }

  govde(m) {
    const g = this.g, x = 58, y = 108, w = 184, h = 112;
    const grad = g.createLinearGradient(x, y, x + w, y + h);
    grad.addColorStop(0, '#151a35'); grad.addColorStop(1, '#0d1024');
    g.fillStyle = grad; g.strokeStyle = RENK.cizgi; g.lineWidth = 1.5;
    g.beginPath(); g.roundRect(x, y, w, h, 14); g.fill(); g.stroke();
    this.cark(112, 160, 30, 10, this.aci, '#7c5cff');
    this.cark(186, 160, 22, 8, -this.aci * 1.36 + 0.3, '#2dd4ff');
    const calisiyor = m > 0.18 && m < 0.75;
    for (let i = 0; i < 4; i++) {  // durum ışıkları
      const yanik = calisiyor && Math.sin(this.aci * 3 + i * 1.7) > 0;
      g.fillStyle = yanik ? ['#34d399', '#2dd4ff', '#a78bfa', '#fbbf24'][i] : '#2a2f52';
      g.beginPath(); g.arc(x + 18 + i * 12, y + h - 14, 3, 0, 7); g.fill();
    }
    g.fillStyle = RENK.soluk; g.font = '500 10px Inter, sans-serif'; g.textAlign = 'right';
    g.fillText('ViT-B/32 · LAION-2B', x + w - 12, y + h - 10); g.textAlign = 'left';
  }

  cark(cx, cy, r, dis, aci, renk) {
    const g = this.g;
    g.save(); g.translate(cx, cy); g.rotate(aci);
    g.fillStyle = renk + '33'; g.strokeStyle = renk; g.lineWidth = 2;
    g.beginPath();
    for (let i = 0; i < dis * 2; i++) {
      const a = (i / (dis * 2)) * Math.PI * 2, rr = i % 2 ? r : r + 7;
      g.lineTo(Math.cos(a) * rr, Math.sin(a) * rr);
      g.lineTo(Math.cos(a + Math.PI / dis) * rr, Math.sin(a + Math.PI / dis) * rr);
    }
    g.closePath(); g.fill(); g.stroke();
    g.beginPath(); g.arc(0, 0, r * 0.35, 0, 7); g.stroke();
    g.restore();
  }

  // 512 kare: gövdeden dökülür (ızgara), sonra 56 koku çubuğuna süzülür, sonra sağa uçar
  kareler(clip, koku, m) {
    const g = this.g, sut = 16, kx = 82, ky = 236, kw = 8.6, kh = 3.6;
    const gorunen = Math.floor(512 * aralik(m, 0.28, 0.6));
    const suz = aralik(m, 0.64, 0.92), uc = 0.65 * aralik(m, 1.0, 1.28);  // uçuş: çubuklar sağa kayıp söner ama izi kalır
    const taban = 418, bx = 18, bw = (W - 36) / 56;
    for (let i = 0; i < gorunen; i++) {
      const v = clip ? clip[i] : Math.sin(i * 12.9898) * 0.06;
      const u = Math.max(-1, Math.min(1, v / 0.09)), rgb = u > 0 ? RENK.kirmizi : RENK.mavi;
      const gx = kx + (i % sut) * kw, gy = ky + Math.floor(i / sut) * kh;
      const b = this.yer[i].b, kv = koku ? koku[b] : 0.5;
      const hx = bx + b * bw + ((i * 7) % 3) * bw / 4, hy = taban - (((i * 13) % 9) / 9) * kv * 64;
      const x = gx + (hx - gx) * suz + uc * 30, y = gy + (hy - gy) * suz;
      g.globalAlpha = (0.35 + 0.65 * Math.abs(u)) * (1 - suz * 0.6) * (1 - uc);
      g.fillStyle = `rgb(${rgb.join(',')})`;
      g.fillRect(x, y, kw - 1.4, kh - 0.8);
    }
    g.globalAlpha = 1;
    if (koku && suz > 0.6) {  // 56 koku çubuğu
      g.globalAlpha = (suz - 0.6) / 0.4 * (1 - uc);
      g.shadowColor = RENK.pn; g.shadowBlur = 10; g.fillStyle = RENK.pn;
      koku.forEach((v, b) => g.fillRect(bx + b * bw + uc * 30, taban - v * 64, bw - 1.2, v * 64));
      g.shadowBlur = 0; g.globalAlpha = 1;
    }
    g.fillStyle = RENK.soluk; g.font = '500 10.5px Inter, sans-serif';
    if (gorunen > 0 && suz < 0.5) g.fillText(`${gorunen} / 512 sayı`, kx, ky - 6);
    if (suz >= 0.5) g.fillText('PCA → 56 koku kanalı (glomerül)', bx, taban - 72);
  }
}
