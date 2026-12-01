// 3D sahne: nöronlar, bağlantılar, akan atımlar, dopamin bulutu. Model hesabı yok; sunucudan gelen veriyi çizer.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

export const RENK = {
  pn: new THREE.Color('#b07cff'), kc: new THREE.Color('#ffd65a'), yaklas: new THREE.Color('#4c9bff'),
  kac: new THREE.Color('#ff9a3c'), pam: new THREE.Color('#3ee07a'), ppl1: new THREE.Color('#ff4d5e'),
  apl: new THREE.Color('#dfe4ff'), beyin: new THREE.Color('#3b55a8'), notr: new THREE.Color('#5a6080'),
};
const MAKS_AKTIF = 400, MAKS_CIZGI = 6000, MAKS_DARBE = 1500;

function pariltiDokusu() {
  const c = document.createElement('canvas'); c.width = c.height = 64;
  const g = c.getContext('2d'), r = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  r.addColorStop(0, 'rgba(255,255,255,1)'); r.addColorStop(0.22, 'rgba(255,255,255,.75)');
  r.addColorStop(0.5, 'rgba(255,255,255,.18)'); r.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = r; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
const DOKU = pariltiDokusu();

function noktaBulutu(kapasite, boyut, opaklik = 1) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(kapasite * 3), 3));
  geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(kapasite * 3), 3));
  const mat = new THREE.PointsMaterial({ size: boyut, map: DOKU, vertexColors: true, transparent: true, opacity: opaklik,
    depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true });
  const p = new THREE.Points(geo, mat); p.frustumCulled = false; return p;
}

function konumYaz(nokta, konumlar) {
  const a = nokta.geometry.attributes.position;
  konumlar.forEach((k, i) => a.setXYZ(i, k[0], k[1], k[2]));
  a.needsUpdate = true; nokta.geometry.setDrawRange(0, konumlar.length);
}

function renkYaz(nokta, i, renk, guc) {
  nokta.geometry.attributes.color.setXYZ(i, renk.r * guc, renk.g * guc, renk.b * guc);
}

function egri(a, b, kavis) {  // a -> b arasında yukarı kavisli eğri üzerinde noktalar
  const orta = new THREE.Vector3().addVectors(a, b).multiplyScalar(0.5);
  orta.y += kavis * a.distanceTo(b);
  return new THREE.QuadraticBezierCurve3(a, orta, b);
}

export class Beyin3D {
  constructor(tuval) {
    this.renderer = new THREE.WebGLRenderer({ canvas: tuval, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#04060d');
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.1, 2000);
    this.camera.position.set(-20, 10, 26);
    this.kontrol = new OrbitControls(this.camera, tuval);
    this.kontrol.enableDamping = true; this.kontrol.autoRotate = true; this.kontrol.autoRotateSpeed = 0.35;
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.75, 0.45, 0.18);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
    this.darbeler = [];
    addEventListener('resize', () => this.boyutla()); this.boyutla();
  }

  boyutla() {
    const w = innerWidth, h = innerHeight;
    this.renderer.setSize(w, h, false); this.composer.setSize(w, h);
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }

  temizle() {
    for (const n of this.nesneler || []) { this.scene.remove(n); n.geometry?.dispose(); n.material?.dispose(); }
    this.nesneler = [];
  }

  yapiYukle(y, kamerayiKur = true) {
    this.temizle();
    this.y = y;
    const bizim = y.tur === 'bizim';
    const v = k => new THREE.Vector3(k[0], k[1], k[2]);
    this.pozKc = y.kc.map(v); this.pozGlom = y.glomerul.map(v); this.pozMbon = y.mbon.map(v);
    this.beyin = noktaBulutu(y.beyin.length, 0.34, 0.7); konumYaz(this.beyin, y.beyin);
    y.beyin.forEach((_, i) => renkYaz(this.beyin, i, RENK.beyin, 0.42));
    this.kc = noktaBulutu(y.kc.length, 0.13); konumYaz(this.kc, y.kc);
    this.kcAktif = noktaBulutu(MAKS_AKTIF, 0.42);
    this.glom = noktaBulutu(y.glomerul.length, 0.9); konumYaz(this.glom, y.glomerul);
    this.mbon = noktaBulutu(y.mbon.length, bizim ? 3.2 : 1.1); konumYaz(this.mbon, y.mbon);
    this.pam = noktaBulutu(y.pam.length, 0.35); konumYaz(this.pam, y.pam);
    this.ppl1 = noktaBulutu(y.ppl1.length, 0.6); konumYaz(this.ppl1, y.ppl1);
    this.apl = noktaBulutu(1, 1.2); konumYaz(this.apl, [y.apl]);
    this.darbe = noktaBulutu(MAKS_DARBE, 0.3);
    const cgeo = new THREE.BufferGeometry();
    cgeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAKS_CIZGI * 6), 3));
    cgeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(MAKS_CIZGI * 6), 3));
    this.cizgi = new THREE.LineSegments(cgeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true,
      opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false }));
    this.cizgi.frustumCulled = false;
    const doku = new THREE.SpriteMaterial({ map: DOKU, color: RENK.pam, transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false });
    this.dopamin = new THREE.Sprite(doku); this.dopamin.scale.set(14, 14, 1);
    this.nesneler = [this.beyin, this.kc, this.kcAktif, this.glom, this.mbon, this.pam, this.ppl1, this.apl,
      this.darbe, this.cizgi, this.dopamin];
    this.scene.add(...this.nesneler);
    this.beyinOpaklik = 0.7; this.beyin.material.opacity = kamerayiKur ? 0.7 : 0;
    const merkez = (liste) => liste.reduce((a, k) => a.add(v(k)), new THREE.Vector3()).multiplyScalar(1 / liste.length);
    this.merkezPam = merkez(y.pam); this.merkezPpl1 = merkez(y.ppl1);
    const devreMerkezi = [merkez(y.kc), merkez(y.glomerul), merkez(y.mbon), merkez(y.pam)]
      .reduce((a, b) => a.add(b), new THREE.Vector3()).multiplyScalar(0.25);
    this.hedefMerkez = devreMerkezi;
    if (kamerayiKur) {
      this.kontrol.target.copy(devreMerkezi);
      this.camera.position.copy(devreMerkezi).add(new THREE.Vector3(-30, 16, 42));
    }
  }

  // Yapı geçişi: eski noktalar yeni yapıdaki karşılıklarına akar; bitince yeni yapı kurulur.
  gecisBaslat(yeni, sure = 1.6) {
    const hedefler = (eski, yeniListe, eslem) => {
      const h = new Float32Array(eski.length * 3);
      eski.forEach((_, i) => { const k = yeniListe[eslem ? eslem(i) : i % yeniListe.length]; h.set(k, 3 * i); });
      return h;
    };
    const ilkGrup = g => yeni.mbon_grup.indexOf(g);
    const gruplar = [
      [this.kc, hedefler(this.y.kc, yeni.kc)], [this.glom, hedefler(this.y.glomerul, yeni.glomerul)],
      [this.mbon, hedefler(this.y.mbon, yeni.mbon, m => ilkGrup(this.y.mbon_grup[m]))],
      [this.pam, hedefler(this.y.pam, yeni.pam)], [this.ppl1, hedefler(this.y.ppl1, yeni.ppl1)],
      [this.apl, Float32Array.from(yeni.apl)],
    ].map(([nokta, hedef]) => ({ nokta, eski: nokta.geometry.attributes.position.array.slice(0, hedef.length), hedef }));
    for (const n of [this.kcAktif, this.cizgi, this.darbe]) n.geometry.setDrawRange(0, 0);
    this.dopamin.material.opacity = 0;
    const merkezBas = this.kontrol.target.clone();
    return new Promise(bitti => { this.gecis = { bas: performance.now(), sure, gruplar, yeni, merkezBas, bitti }; });
  }

  gecisKaresi(simdi) {
    const g = this.gecis, u = Math.min(1, (simdi - g.bas) / 1000 / g.sure), e = u * u * (3 - 2 * u);
    for (const { nokta, eski, hedef } of g.gruplar) {
      const a = nokta.geometry.attributes.position.array;
      for (let i = 0; i < hedef.length; i++) a[i] = eski[i] + (hedef[i] - eski[i]) * e;
      nokta.geometry.attributes.position.needsUpdate = true;
    }
    this.beyin.material.opacity = this.beyinOpaklik * (1 - e);
    this.kontrol.update(); this.composer.render();
    if (u >= 1) { this.gecis = null; this.yapiYukle(g.yeni, false); g.bitti(); }
  }

  // KC rengi: hücrenin öğrendiği taraf (mavi köpek, turuncu kedi), iki bağı da tükenmişse sönük
  kcRenkleri(wy, wk) {
    for (let i = 0; i < wy.length; i++) {
      const d = Math.max(-1, Math.min(1, wy[i] - wk[i])), doymus = (wy[i] + wk[i]) / 2 < 0.25;
      const renk = RENK.notr.clone().lerp(d > 0 ? RENK.yaklas : RENK.kac, Math.min(1, Math.abs(d) * 2.5));
      renkYaz(this.kc, i, renk, doymus ? 0.05 : 0.22);
    }
    this.kc.geometry.attributes.color.needsUpdate = true;
  }

  // Bir deneme için aktif bağlantı çizgilerini kur: glomerül -> aktif KC, aktif KC -> en güçlü MBON'lar
  denemeKur(aktif) {
    this.aktif = aktif.slice(0, MAKS_AKTIF);
    konumYaz(this.kcAktif, this.aktif.map(i => this.y.kc[i]));
    this.kenarlar = [];
    for (const k of this.aktif) {
      for (const g of this.y.kc_girdi[k]) this.kenarlar.push({ tur: 'pn', bas: g, son: k, e: egri(this.pozGlom[g], this.pozKc[k], 0.18) });
      for (const m of this.y.kc_hedef[k]) this.kenarlar.push({ tur: this.y.mbon_grup[m], bas: k, son: m, e: egri(this.pozKc[k], this.pozMbon[m], 0.12) });
    }
    this.darbeler = [];
  }

  // Her kare: t (denemenin 0-1 zamanı), parlaklıklar, ağırlıklar
  kare(d) {
    const { t, glomParlak, kcParlak, mbonParlak, mbonAkt, pamParlak, ppl1Parlak, aplParlak, wy, wk, dopamin } = d;
    this.y.glomerul.forEach((_, i) => renkYaz(this.glom, i, RENK.pn, 0.18 + 0.7 * glomParlak[i]));
    this.glom.geometry.attributes.color.needsUpdate = true;
    this.aktif.forEach((k, i) => renkYaz(this.kcAktif, i, RENK.kc, t >= 0.28 ? 0.15 + 0.9 * kcParlak[i] : 0.03));
    this.kcAktif.geometry.attributes.color.needsUpdate = true;
    const maks = Math.max(1e-9, ...mbonAkt);
    this.y.mbon.forEach((_, m) => renkYaz(this.mbon, m, RENK[this.y.mbon_grup[m]],
      0.25 + (t > 0.52 ? 0.6 * mbonAkt[m] / maks : 0) + 0.9 * mbonParlak[m]));
    this.mbon.geometry.attributes.color.needsUpdate = true;
    this.y.pam.forEach((_, i) => renkYaz(this.pam, i, RENK.pam, 0.15 + 1.3 * pamParlak[i]));
    this.y.ppl1.forEach((_, i) => renkYaz(this.ppl1, i, RENK.ppl1, 0.2 + 1.3 * ppl1Parlak[i]));
    this.pam.geometry.attributes.color.needsUpdate = this.ppl1.geometry.attributes.color.needsUpdate = true;
    renkYaz(this.apl, 0, RENK.apl, 0.2 + aplParlak); this.apl.geometry.attributes.color.needsUpdate = true;
    this.cizgileriCiz(t, wy, wk, glomParlak, dopamin);
    this.darbeleriCiz();
    if (dopamin) {
      this.dopamin.position.copy(dopamin.odul ? this.merkezPam : this.merkezPpl1);
      this.dopamin.material.color = dopamin.odul ? RENK.pam : RENK.ppl1;
      this.dopamin.material.opacity = 0.35 * dopamin.guc;
    } else this.dopamin.material.opacity = 0;
    if (this.beyin.material.opacity < this.beyinOpaklik) this.beyin.material.opacity += 0.01;
    this.kontrol.target.lerp(this.hedefMerkez, 0.03);
    this.kontrol.update();
    this.composer.render();
  }

  cizgileriCiz(t, wy, wk, glomParlak, dopamin) {
    const p = this.cizgi.geometry.attributes.position, c = this.cizgi.geometry.attributes.color;
    let n = 0;
    const solma = t < 0.92 ? 1 : Math.max(0, (1 - t) / 0.08);
    const bastirilan = dopamin ? (dopamin.odul ? 'kac' : 'yaklas') : null;
    for (const k of this.kenarlar) {
      if (k.tur !== 'pn' && t < 0.28) continue;
      let renk, guc;
      if (k.tur === 'pn') { renk = RENK.pn; guc = 0.03 + 0.08 * glomParlak[k.bas]; }
      else {
        const w = k.tur === 'yaklas' ? wy[k.bas] : wk[k.bas];
        renk = (bastirilan === k.tur) ? RENK[k.tur].clone().lerp(dopamin.odul ? RENK.pam : RENK.ppl1, 0.7) : RENK[k.tur];
        guc = 0.02 + 0.16 * Math.min(1, w);
      }
      guc *= solma;
      const noktalar = k.e.getPoints(6);
      for (let i = 0; i < 6 && n < MAKS_CIZGI; i++, n++) {
        p.setXYZ(2 * n, noktalar[i].x, noktalar[i].y, noktalar[i].z);
        p.setXYZ(2 * n + 1, noktalar[i + 1].x, noktalar[i + 1].y, noktalar[i + 1].z);
        c.setXYZ(2 * n, renk.r * guc, renk.g * guc, renk.b * guc);
        c.setXYZ(2 * n + 1, renk.r * guc, renk.g * guc, renk.b * guc);
      }
    }
    this.cizgi.geometry.setDrawRange(0, 2 * n);
    p.needsUpdate = c.needsUpdate = true;
  }

  // atım: kaynağı atan kenarlarda bir ışık doğar ve eğri boyunca ilerler
  darbeEkle(glomAtti, kcAtti, t) {
    if (this.darbeler.length > MAKS_DARBE - 50) return;
    const aktifSira = new Map(this.aktif.map((k, i) => [k, i]));
    for (const k of this.kenarlar) {
      const atti = k.tur === 'pn' ? glomAtti[k.bas] : (t >= 0.28 && kcAtti[aktifSira.get(k.bas)]);
      if (atti) this.darbeler.push({ e: k.e, s: 0, renk: k.tur === 'pn' ? RENK.pn : RENK[k.tur] });
    }
  }

  darbeleriIlerlet(adim) { this.darbeler = this.darbeler.filter(d => (d.s += adim) <= 1); }

  darbeleriCiz() {
    const p = this.darbe.geometry.attributes.position;
    this.darbeler.forEach((d, i) => {
      const k = d.e.getPoint(d.s); p.setXYZ(i, k.x, k.y, k.z);
      renkYaz(this.darbe, i, d.renk, 0.9);
    });
    this.darbe.geometry.setDrawRange(0, this.darbeler.length);
    p.needsUpdate = this.darbe.geometry.attributes.color.needsUpdate = true;
  }
}
