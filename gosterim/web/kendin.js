// "Kendin test et": test galerisi, fotoğraf yükleme ve sonuç kartı. Kararlar sunucudan (deneydeki eğitilmiş sinek).
const $ = id => document.getElementById(id);
const KOL_KISA = { gercek: 'Sinek yapısı', bizim: 'Bizim yapı' };

let sifirla = () => {};
export const galeriSifirla = () => sifirla();

export function kendinKur({ sec, cik, gorev }) {
  const panel = $('kendin_panel');
  let yuklendi = false;
  sifirla = () => { yuklendi = false; if (panel.classList.contains('acik')) galeriDoldur(); };

  async function galeriDoldur() {
    if (yuklendi) return;
    const durum = await fetch('/api/durum').then(r => r.json()).catch(() => ({}));
    $('clip_notu').textContent = durum.clip === false ? durum.clip_kurulum : '';
    const liste = await fetch(`/api/galeri?gorev=${gorev()}&kol=gercek`).then(r => r.json());
    $('galeri').innerHTML = '';
    for (const f of liste) {
      const img = document.createElement('img');
      img.src = f.resim; img.loading = 'lazy';
      img.title = f.resim.endsWith('foto-yok.svg') ? 'fotoğraf yerelde yok (python indir.py pets); karar yine CLIP vektöründen' : 'sineğe göster';
      img.onclick = async () => {
        document.querySelectorAll('#galeri img.secili').forEach(e => e.classList.remove('secili'));
        img.classList.add('secili');
        const sonuc = await fetch(`/api/dene?gorev=${gorev()}&indeks=${f.indeks}`).then(r => r.json());
        sec({ sonuclar: sonuc, resim: f.resim, etiket: f.etiket, indeks: f.indeks });
      };
      $('galeri').appendChild(img);
    }
    yuklendi = true;
  }

  async function yukle(dosya) {
    if (!dosya || !dosya.type.startsWith('image/')) return;
    $('yukle_durum').textContent = 'sinek kokluyor… (ilk seferde CLIP yükleniyor)';
    const cevap = await fetch(`/api/yukle?gorev=${gorev()}`, { method: 'POST', body: dosya, headers: { 'Content-Type': dosya.type } });
    const veri = await cevap.json();
    if (!cevap.ok) { $('yukle_durum').textContent = veri.hata || 'olmadı'; return; }
    $('yukle_durum').textContent = '';
    sec({ sonuclar: veri.kararlar, resim: veri.resim, etiket: null, clip: veri.clip });
  }

  $('kendin').onclick = () => {
    const acik = panel.classList.toggle('acik');
    $('kendin').classList.toggle('secili', acik);
    if (acik) galeriDoldur(); else { kartGizle(); cik(); }
  };
  $('dosya').onchange = e => yukle(e.target.files[0]);
  panel.ondragover = e => { e.preventDefault(); panel.classList.add('surukle'); };
  panel.ondragleave = () => panel.classList.remove('surukle');
  panel.ondrop = e => { e.preventDefault(); panel.classList.remove('surukle'); yukle(e.dataTransfer.files[0]); };
  $('kart_kapat').onclick = () => kartGizle();
}

export function kartGoster(sonuclar, kol, etiket, siniflar, kolAdi) {
  const BUYUK = siniflar.map(x => x.toLocaleUpperCase('tr'));
  const s = sonuclar[kol], kart = $('kart');
  $('kart_karar').textContent = BUYUK[s.karar];
  $('kart_karar').style.fontSize = BUYUK[s.karar].length > 9 ? '40px' : '60px';
  $('kart_karar').style.color = s.karar === 1 ? 'var(--yaklas)' : 'var(--kac)';
  $('kart_guven').textContent = `%${Math.round(100 * Math.abs(s.guven))} emin · yaklaş ${s.yaklas.toFixed(0)} / kaç ${s.kac.toFixed(0)} · ${kolAdi[kol]}`;
  const sinif = etiket === null ? '' : (s.dogru ? 'dogru' : 'yanlis');
  kart.className = `panel acik ${sinif}`;
  $('kart_gercek').className = sinif;
  $('kart_gercek').textContent = etiket === null ? 'senin fotoğrafın' :
    `${s.dogru ? '✓ bildi' : '✗ bilemedi'} · doğru cevap: ${siniflar[etiket]}`;
  $('kart_diger').innerHTML = Object.entries(sonuclar).filter(([k]) => k !== kol).map(([k, x]) => {
    const isaret = etiket === null ? '' : (x.dogru ? ' <span style="color:var(--iyi)">✓</span>' : ' <span style="color:var(--kotu)">✗</span>');
    return `<div>${kolAdi[k]}<br><b>${siniflar[x.karar]}</b>${isaret} · %${Math.round(100 * Math.abs(x.guven))}</div>`;
  }).join('');
}

export function kartGizle() { $('kart').className = 'panel'; }
