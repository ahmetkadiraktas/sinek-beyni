"""Nöron görünümünün çizim parçaları (pygame). Durum tutmaz; verilen yüzeye çizer."""
import numpy as np
import pygame

from gosterim.eski.gorunum_model import GENISLIK, YUKSEKLIK, Yerlesim

ZEMIN = (6, 8, 18)
RENK = {
    "pn": (170, 120, 255), "kc": (255, 214, 90), "kc_soluk": (60, 55, 40), "yaklas": (70, 150, 255),
    "kac": (255, 150, 60), "pam": (60, 230, 120), "ppl1": (255, 70, 80), "apl": (220, 220, 255),
    "yazi": (205, 210, 230), "soluk_yazi": (110, 118, 150), "cizgi": (40, 48, 80), "iz": (90, 255, 160),
}
RASTER = pygame.Rect(20, 625, 860, 255)
OSILOSKOP = pygame.Rect(900, 625, 520, 255)
PANEL = pygame.Rect(1215, 110, 205, 170)


def yazi_tipleri() -> dict:
    ad = "helveticaneue,helvetica,arial"
    return {"kucuk": pygame.font.SysFont(ad, 13), "orta": pygame.font.SysFont(ad, 16),
            "buyuk": pygame.font.SysFont(ad, 22, bold=True), "mono": pygame.font.SysFont("menlo,monaco", 12)}


_PARILTI = {}


def parilti(yaricap: int, renk: tuple) -> pygame.Surface:
    """Merkezi parlak, kenara sönen daire; BLEND_ADD ile basılır."""
    anahtar = (yaricap, renk)
    if anahtar not in _PARILTI:
        boyut = 2 * yaricap + 1
        y, x = np.mgrid[:boyut, :boyut] - yaricap
        guc = np.clip(1 - np.sqrt(x ** 2 + y ** 2) / yaricap, 0, 1) ** 2.2
        rgb = (guc[..., None] * np.array(renk)[None, None, :]).astype(np.uint8)
        yuzey = pygame.Surface((boyut, boyut))
        pygame.surfarray.blit_array(yuzey, rgb.transpose(1, 0, 2))
        _PARILTI[anahtar] = yuzey
    return _PARILTI[anahtar]


def parlat(ekran, konum, yaricap: int, renk: tuple, guc: float) -> None:
    if guc <= 0.02:
        return
    seviye = round(min(guc, 1.0) * 12) / 12  # önbellek küçük kalsın diye parlaklık 12 seviyeye yuvarlanır
    r = max(2, int(yaricap * (0.6 + 0.4 * seviye)))
    olcekli = tuple(int(c * seviye) for c in renk)
    ekran.blit(parilti(r, olcekli), (konum[0] - r, konum[1] - r), special_flags=pygame.BLEND_ADD)


def karistir(a: tuple, b: tuple, oran: float) -> tuple:
    return tuple(int(x + (y - x) * oran) for x, y in zip(a, b))


def statik_zemin(yer: Yerlesim, yazi: dict, devre_adi: str) -> pygame.Surface:
    """Değişmeyen katman: zemin, bölge çerçeveleri, etiketler."""
    z = pygame.Surface((GENISLIK, YUKSEKLIK))
    z.fill(ZEMIN)
    for y in range(0, 600, 3):  # hafif dikey ışık
        pygame.draw.line(z, karistir(ZEMIN, (14, 18, 40), 1 - abs(y - 330) / 330), (0, y), (GENISLIK, y))
    pygame.draw.circle(z, RENK["cizgi"], (240, 330), 150, 1)
    z.blit(yazi["orta"].render("Anten lobu · 56 glomerül (PN)", True, RENK["soluk_yazi"]), (130, 490))
    for ad, (x, y, rx, ry) in yer.bolge_merkez.items():
        pygame.draw.ellipse(z, RENK["cizgi"], pygame.Rect(x - rx - 8, y - ry - 8, 2 * rx + 16, 2 * ry + 16), 1)
    z.blit(yazi["orta"].render(f"Mushroom body · {len(yer.kc)} Kenyon hücresi", True, RENK["soluk_yazi"]),
           (560, 555))
    z.blit(yazi["kucuk"].render("APL", True, RENK["soluk_yazi"]), (yer.apl[0] + 14, yer.apl[1] - 6))
    z.blit(yazi["kucuk"].render("PPL1 · ceza", True, RENK["ppl1"]), (965, 170))
    z.blit(yazi["kucuk"].render("PAM · ödül", True, RENK["pam"]), (965, 505))
    z.blit(yazi["orta"].render("yaklaş = köpek", True, RENK["yaklas"]), (1100, 120))
    z.blit(yazi["orta"].render("kaç = kedi", True, RENK["kac"]), (1110, 515))
    z.blit(yazi["kucuk"].render(f"devre: {devre_adi}", True, RENK["soluk_yazi"]), (20, YUKSEKLIK - 18))
    for rect, baslik in ((RASTER, "Atım kaydı (raster): her satır bir nöron, her çizgi bir atım"),
                         (OSILOSKOP, "Osiloskop: üç nöronun zarı (mV)")):
        pygame.draw.rect(z, (12, 15, 30), rect)
        pygame.draw.rect(z, RENK["cizgi"], rect, 1)
        z.blit(yazi["kucuk"].render(baslik, True, RENK["soluk_yazi"]), (rect.x, rect.y - 18))
    return z


def kc_katmani(yer: Yerlesim, kc_yaklas: np.ndarray, kc_kac: np.ndarray) -> pygame.Surface:
    """KC noktaları; renk hücrenin öğrendiği tarafı gösterir (mavi köpek, turuncu kedi, gri nötr, koyu gri doymuş)."""
    k = pygame.Surface((GENISLIK, YUKSEKLIK))
    k.set_colorkey((0, 0, 0))
    denge = np.clip(kc_yaklas - kc_kac, -1, 1)
    doymus = (kc_yaklas + kc_kac) / 2 < 0.25  # iki bağı da tükenmiş hücre: koyu gri
    for (x, y), d, dy in zip(yer.kc.astype(int), denge, doymus):
        hedef = RENK["yaklas"] if d > 0 else RENK["kac"]
        renk = (38, 40, 50) if dy else karistir((62, 66, 88), hedef, min(1, abs(d) * 2.5))
        pygame.draw.rect(k, tuple(c * 0.8 + 1 for c in renk), pygame.Rect(x, y, 2, 2))
    return k


def raster_kaydir(yuzey: pygame.Surface, piksel: int) -> None:
    if piksel > 0:
        yuzey.scroll(-piksel, 0)
        yuzey.fill((12, 15, 30), pygame.Rect(yuzey.get_width() - piksel, 0, piksel, yuzey.get_height()))


def raster_isle(yuzey: pygame.Surface, satirlar: np.ndarray, renk: tuple, satir_yuk: float, x: int) -> None:
    for s in satirlar:
        y = int(s * satir_yuk)
        pygame.draw.line(yuzey, renk, (x, y), (x, y + max(1, int(satir_yuk))))


def osiloskop(ekran, yazi, izler: list, etiketler: list) -> None:
    yuk = OSILOSKOP.height // len(izler)
    for i, (iz, etiket) in enumerate(zip(izler, etiketler)):
        ust = OSILOSKOP.y + i * yuk
        if len(iz.noktalar) > 1:
            x = np.linspace(OSILOSKOP.x + 4, OSILOSKOP.right - 4, len(iz.noktalar))
            y = ust + yuk - 8 - (np.array(iz.noktalar) + 80) / 115 * (yuk - 16)
            pygame.draw.lines(ekran, RENK["iz"], False, list(zip(x, y)), 1)
        metin = yazi["mono"].render(etiket, True, RENK["yazi"])
        pygame.draw.rect(ekran, (12, 15, 30), pygame.Rect(OSILOSKOP.x + 4, ust + 3, metin.get_width() + 6, 16))
        ekran.blit(metin, (OSILOSKOP.x + 7, ust + 4))


def basari_paneli(ekran, yazi, egitim_egri: np.ndarray, test_egri: np.ndarray, n_egitim: int, toplam: int,
                  ort_yaklas: float, ort_kac: float) -> None:
    pygame.draw.rect(ekran, (12, 15, 30), PANEL)
    pygame.draw.rect(ekran, RENK["cizgi"], PANEL, 1)
    ekran.blit(yazi["kucuk"].render("başarı", True, RENK["soluk_yazi"]), (PANEL.x + 6, PANEL.y + 4))
    grafik = pygame.Rect(PANEL.x + 6, PANEL.y + 22, PANEL.width - 12, 70)
    pygame.draw.line(ekran, RENK["cizgi"], (grafik.x, grafik.bottom - grafik.height // 2),
                     (grafik.right, grafik.bottom - grafik.height // 2))
    for egri, bas, renk in ((egitim_egri, 0, RENK["pam"]), (test_egri, n_egitim, RENK["ppl1"])):
        if len(egri) > 1:
            x = grafik.x + (bas + np.arange(len(egri))) / toplam * grafik.width
            y = grafik.bottom - egri * grafik.height
            pygame.draw.lines(ekran, renk, False, list(zip(x, y)), 1)
    if len(test_egri):
        ekran.blit(yazi["orta"].render(f"test %{100 * test_egri[-1]:.1f}", True, RENK["ppl1"]),
                   (PANEL.x + 110, PANEL.y + 2))
    ekran.blit(yazi["kucuk"].render("ortalama bağlantı gücü", True, RENK["soluk_yazi"]), (PANEL.x + 6, PANEL.y + 100))
    for i, (deger, renk, ad) in enumerate(((ort_yaklas, RENK["yaklas"], "yaklaş"), (ort_kac, RENK["kac"], "kaç"))):
        y = PANEL.y + 120 + i * 22
        pygame.draw.rect(ekran, renk, pygame.Rect(PANEL.x + 92, y + 3, int(105 * min(deger, 1)), 10))
        ekran.blit(yazi["kucuk"].render(f"{ad} {deger:.2f}", True, RENK["yazi"]), (PANEL.x + 6, y))
