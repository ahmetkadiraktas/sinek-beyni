"""Proxy videodan kare başına küçük özellikler çıkarır (Reels bölme için).

Kullanım:
    python reels_ozellik.py veri/kisisel/proxy/<kayit>.mp4

Çıktı: veri/kisisel/ara/<ad>_ozellik.npz
    kucuk      (N, 201, 90) gri, 6x küçültülmüş tam ekran (kaydırma kestirimi, ekran tipi)
    alt        (N, 36, 270) gri, y 1066..1101 şeridi, x 2'de bir
    cubuk      (N, 3, 270) ilerleme çubuğu satır ortalamaları: tekil, sekme, ikonsuz düzen
    ipucu      (N, 2) "2 kat hızda kilitlemek için..." yazısı skoru, iki olası konumda
    kalp       (N, 2) sağ sütunda dolu kırmızı kalp lekesi: alan, merkez y (beğeni)
    yazi       (N, B) arayüz bölgelerinde beyaz piksel maskesi (paketli bit; anlık Reels geçişi için)
    kirmizi    (N,) sağ ikon sütununda kırmızımsı piksel sayısı
    beyaz      (N,) sağ ikon sütununda beyaz piksel sayısı (arayüz görünür mü)
    fps        kare hızı (proxy sabit 15)

Şablonlar: veri/kisisel/sablon/ipucu_maske.png ("2 kat hızda..." yazısı) ve kalp_maske.png (dolu beğeni kalbi);
ikili maskeler, orijinal kayıtlardan birer karede elle kesildi (Instagram Türkçe arayüzü, 540 px genişlik).
Video tek geçişte, düşük öncelikle ve tek iş parçacığıyla çözülür.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

GENISLIK, YUKSEKLIK = 540, 1206
KUCULTME = 6
ALT_Y = (1066, 1102)
CUBUK_SATIRLARI = ((1076, 1079), (1095, 1097), (1166, 1169))  # tekil, sekme, ikonsuz
IPUCU_YLER = (1018, 1108)
IPUCU_X = 80
SAG_SUTUN = (470, 540, 300, 1000)  # x0, x1, y0, y1
YAZI_BOLGELERI = ((0, 540, 880, 1080), (470, 540, 300, 880))  # hesap adı/açıklama ve ikon sütunu
KOK = Path(__file__).parent / "veri" / "kisisel"
SABLON = KOK / "sablon"


def gri(rgb: np.ndarray) -> np.ndarray:
    """RGB (uint8) -> gri (uint8), BT.709 ağırlıklarıyla."""
    agirlik = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    return np.clip(rgb.astype(np.float32) @ agirlik + 0.5, 0, 255).astype(np.uint8)


def kucult(goruntu: np.ndarray, k: int) -> np.ndarray:
    """Blok ortalamasıyla k kat küçültür; kenarda artan pikseller atılır."""
    y, x = (goruntu.shape[0] // k) * k, (goruntu.shape[1] // k) * k
    bloklar = goruntu[:y, :x].reshape(y // k, k, x // k, k).astype(np.float32)
    return (bloklar.mean(axis=(1, 3)) + 0.5).astype(np.uint8)


def kirmizi_say(rgb: np.ndarray) -> int:
    """Instagram beğeni kırmızısına (~255,48,64) yakın piksel sayısı."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    return int(((r > 190) & (g < 100) & (b < 120) & (r - g > 120)).sum())


def beyaz_say(gri_bolge: np.ndarray) -> int:
    """Neredeyse beyaz piksel sayısı (ikon/yazı katmanı)."""
    return int((gri_bolge > 225).sum())


def ipucu_skoru(gri_kare: np.ndarray, maske: np.ndarray, y0: int, x0: int = IPUCU_X) -> float:
    """Yazı maskesi üstündeki beyaz oranı eksi maske dışındaki beyaz oranı (-1..1)."""
    bolge = gri_kare[y0:y0 + maske.shape[0], x0:x0 + maske.shape[1]] > 200
    if bolge.shape != maske.shape:
        return 0.0
    return float(bolge[maske].mean() - bolge[~maske].mean())


def sekil_benzerligi(leke: np.ndarray, sablon: np.ndarray) -> float:
    """İki ikili maskenin şablon boyutuna getirildikten sonraki kesişim/birleşim oranı."""
    boyut = (sablon.shape[1], sablon.shape[0])
    olcekli = np.asarray(Image.fromarray(leke.astype(np.uint8) * 255).resize(boyut, Image.NEAREST)) > 127
    birlesim = (olcekli | sablon).sum()
    return float((olcekli & sablon).sum() / birlesim) if birlesim else 0.0


def kalp_mi(rgb_sutun: np.ndarray, kirmizi: np.ndarray, etiket: np.ndarray, no: int,
            dilim: tuple, sablon: np.ndarray) -> bool:
    """Leke beğeni kalbi mi: boyut, renk (~250,28,55), kalp şekli ve çevresinin kırmızı olmaması."""
    yuk, gen = dilim[0].stop - dilim[0].start, dilim[1].stop - dilim[1].start
    if not (28 <= gen <= 48 and 24 <= yuk <= 44):
        return False
    leke = etiket[dilim] == no
    renk = rgb_sutun[dilim][leke].mean(axis=0)
    if not (renk[0] >= 225 and renk[1] <= 75 and renk[2] <= 95):
        return False
    y0, y1 = max(0, dilim[0].start - 6), dilim[0].stop + 6
    x0, x1 = max(0, dilim[1].start - 6), dilim[1].stop + 6
    halka = kirmizi[y0:y1, x0:x1].sum() - leke.sum()
    halka_alani = (y1 - y0) * (x1 - x0) - yuk * gen
    return halka <= 0.1 * halka_alani and sekil_benzerligi(leke, sablon) >= 0.7


def kalp_bul(rgb_sutun: np.ndarray, sablon: np.ndarray) -> tuple[int, int]:
    """Sağ sütunda dolu kırmızı beğeni kalbi: (alan, merkez_y); yoksa (0, 0)."""
    r, g, b = (rgb_sutun[..., i].astype(np.int16) for i in range(3))
    kirmizi = (r > 200) & (r - g > 130) & (r - b > 110)
    etiket, _ = ndimage.label(kirmizi)
    for no, dilim in enumerate(ndimage.find_objects(etiket), start=1):
        if dilim is not None and kalp_mi(rgb_sutun, kirmizi, etiket, no, dilim, sablon):
            return int((etiket[dilim] == no).sum()), (dilim[0].start + dilim[0].stop) // 2
    return 0, 0


def yazi_maskesi(gri_kare: np.ndarray, esik: int = 215) -> np.ndarray:
    """Arayüz katmanı bölgelerindeki beyaz (yazı/ikon) piksellerinin 2x seyreltilmiş, paketlenmiş maskesi."""
    parcalar = [gri_kare[y0:y1:2, x0:x1:2] > esik for x0, x1, y0, y1 in YAZI_BOLGELERI]
    return np.packbits(np.concatenate([p.ravel() for p in parcalar]))


def kare_ozellikleri(rgb: np.ndarray, sablon: dict) -> dict:
    """Tek karenin özellikleri; sablon: {"ipucu": maske, "kalp": maske}."""
    g = gri(rgb)
    x0, x1, y0, y1 = SAG_SUTUN
    alan, merkez = kalp_bul(rgb[y0:y1, x0:x1], sablon["kalp"])
    return {
        "kucuk": kucult(g, KUCULTME),
        "alt": g[ALT_Y[0]:ALT_Y[1], ::2],
        "cubuk": np.stack([g[a:b, ::2].mean(axis=0) for a, b in CUBUK_SATIRLARI]).astype(np.uint8),
        "ipucu": np.array([ipucu_skoru(g, sablon["ipucu"], y) for y in IPUCU_YLER], np.float32),
        "kalp": np.array([alan, merkez + y0 if alan else 0], np.int32),
        "yazi": yazi_maskesi(g),
        "kirmizi": kirmizi_say(rgb[y0:y1, x0:x1]),
        "beyaz": beyaz_say(g[y0:y1, x0:x1]),
    }


def kareleri_oku(yol: Path):
    """Proxy'yi ffmpeg ile RGB kareler olarak sırayla verir."""
    komut = ["nice", "-n", "15", "ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
             "-hwaccel", "videotoolbox", "-i", str(yol), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    boyut = GENISLIK * YUKSEKLIK * 3
    with subprocess.Popen(komut, stdout=subprocess.PIPE) as surec:
        while True:
            tampon = surec.stdout.read(boyut)
            if len(tampon) < boyut:
                break
            yield np.frombuffer(tampon, np.uint8).reshape(YUKSEKLIK, GENISLIK, 3)


def sure_sn(yol: Path) -> float:
    """ffprobe ile video süresi (sn)."""
    cikti = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(yol)], capture_output=True, text=True, check=True)
    return float(cikti.stdout.strip())


def sablon_oku(klasor: Path = SABLON) -> dict:
    """İkili şablon maskeleri: 2x ipucu yazısı ve dolu beğeni kalbi."""
    return {ad: np.asarray(Image.open(klasor / f"{ad}_maske.png").convert("L")) > 127
            for ad in ("ipucu", "kalp")}


def ozellik_cikar(yol: Path, fps: int = 15) -> dict:
    """Videonun bütün karelerinin özelliklerini önceden ayrılmış dizilere yazar."""
    sablon = sablon_oku()
    azami = int(sure_sn(yol) * fps) + 30
    ornek = kare_ozellikleri(np.zeros((YUKSEKLIK, GENISLIK, 3), np.uint8), sablon)
    toplu = {ad: np.zeros((azami, *np.shape(d)), np.asarray(d).dtype if np.ndim(d) else np.int32)
             for ad, d in ornek.items()}
    adet = 0
    for adet, rgb in enumerate(kareleri_oku(yol), start=1):
        for ad, deger in kare_ozellikleri(rgb, sablon).items():
            toplu[ad][adet - 1] = deger
    return {ad: dizi[:adet] for ad, dizi in toplu.items()} | {"fps": fps}


def main() -> None:
    yol = Path(sys.argv[1])
    cikis = KOK / "ara" / f"{yol.stem}_ozellik.npz"
    cikis.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cikis, **ozellik_cikar(yol))
    print(f"yazıldı: {cikis}")


if __name__ == "__main__":
    main()
