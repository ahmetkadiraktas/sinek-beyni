"""Aşama 3.2a: fotoğrafları CLIP'ten geçir, 512 boyutlu vektörleri kaydet.

Kafes kontrolü için her fotoğrafa CLIP'in "kafeste/barınakta" olasılığı da yazılır.
Çıktı: veri/clip.npz (vektorler, etiketler, yollar, kafes).
"""
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

MODEL, AGIRLIK = "ViT-B-32", "laion2b_s34b_b79k"
SINIFLAR = {"kedi": 0, "kopek": 1}
KAFES_METINLERI = ["a photo of an animal in a cage or animal shelter", "a photo of an animal"]


def cihaz() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def yollar_ve_etiketler(kok=Path("veri")) -> tuple[list[Path], np.ndarray]:
    ciftler = [(p, e) for ad, e in SINIFLAR.items() for p in sorted((kok / ad).glob("*.jpg"))]
    return [p for p, _ in ciftler], np.array([e for _, e in ciftler])


@torch.no_grad()
def vektorler(model, on_isleme, yollar, aygit, parti=64) -> np.ndarray:
    def parti_vektoru(grup):
        resimler = torch.stack([on_isleme(Image.open(p).convert("RGB")) for p in grup]).to(aygit)
        return torch.nn.functional.normalize(model.encode_image(resimler), dim=-1).cpu().numpy()

    return np.concatenate([parti_vektoru(yollar[i:i + parti]) for i in range(0, len(yollar), parti)])


@torch.no_grad()
def kafes_olasiligi(model, tokenizer, resim_vektorleri, aygit) -> np.ndarray:
    metin = model.encode_text(tokenizer(KAFES_METINLERI).to(aygit))
    metin = torch.nn.functional.normalize(metin, dim=-1).cpu().numpy()
    benzerlik = 100 * resim_vektorleri @ metin.T
    olasilik = np.exp(benzerlik - benzerlik.max(axis=1, keepdims=True))
    return (olasilik / olasilik.sum(axis=1, keepdims=True))[:, 0]


def model_yukle():
    """(model, on_isleme, aygıt)"""
    aygit = cihaz()
    model, _, on_isleme = open_clip.create_model_and_transforms(MODEL, pretrained=AGIRLIK, device=aygit)
    return model.eval(), on_isleme, aygit


def main():
    model, on_isleme, aygit = model_yukle()
    yollar, etiketler = yollar_ve_etiketler()
    v = vektorler(model, on_isleme, yollar, aygit)
    kafes = kafes_olasiligi(model, open_clip.get_tokenizer(MODEL), v, aygit)
    np.savez("veri/clip.npz", vektorler=v, etiketler=etiketler, yollar=[str(p) for p in yollar], kafes=kafes)
    print(f"{len(yollar)} fotoğraf, vektör boyutu {v.shape[1]}, aygıt {aygit}")


if __name__ == "__main__":
    main()
