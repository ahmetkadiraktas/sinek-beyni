# Data licenses / Veri lisansları

The code in this repository is MIT-licensed (`LICENSE`). The data files listed below are **not** covered by the MIT
license. Each is a numerical derivative of a third-party dataset (or of the author's own recordings) and carries the
license stated here. Raw third-party data (photos, connectome tables, interaction logs) is not redistributed; see
`VERI.md` for how to download and re-derive it.

Bu repodaki kod MIT lisanslıdır. Aşağıdaki veri dosyaları MIT kapsamında **değildir**; her biri bir üçüncü taraf veri
setinin (ya da yazarın kendi kayıtlarının) sayısal türevidir ve burada yazan lisansa tabidir. Ham veri repoda yok;
indirme ve yeniden üretme için `VERI.md`.

| File | Derived from | License of this file | Attribution required |
| --- | --- | --- | --- |
| `veri/pets/clip.npz` | Oxford-IIIT Pet (CLIP ViT-B-32 image embeddings, labels) | CC BY-SA 4.0 | Parkhi et al. 2012 |
| `veri/kuairand/oduller.npz` | KuaiRand-Pure (watch ratio per impression, `tab=1`) | CC BY-SA 4.0 | Gao et al. 2022 |
| `veri/flywire/mb_sag.npz` | FlyWire FAFB v783 (right mushroom body connectivity) | CC BY-NC 4.0 | Dorkenwald et al. 2024; Schlegel et al. 2024; Zheng et al. 2018 |
| `gosterim/onbellek/yapi_gercek.json` | FlyWire FAFB v783 (cell positions, connectivity) | CC BY-NC 4.0 | as above |
| `gosterim/onbellek/kc_sinaps.npz` | FlyWire synapse coordinates | CC BY-NC 4.0 | as above |
| `gosterim/onbellek/yapi_bizim.json` | random circuit sized after `mb_sag.npz` | CC BY-NC 4.0 (conservatively, as above) | as above |
| `sonuclar/evrim/*gercek*.npz` | FlyWire PN→KC matrix after evolution (Exp. 6) | CC BY-NC 4.0 | as above |
| `veri/kisisel/clip.npz`, `veri/kisisel/reels.csv`, `veri/kisisel/dislananlar.csv`, `sonuclar/13_isaretler.csv` | the author's own screen recordings (Exp. 13), numbers only | CC BY 4.0 | "Kadir Aktaş, sinek-beyni" |
| `veri/kisisel/sablon/*.png` | binary UI masks cut from the same recordings | CC BY 4.0 | as above |

## Notes on each license

- **Oxford-IIIT Pet.** The official page (https://www.robots.ox.ac.uk/~vgg/data/pets/, checked 2026-12-02) states
  CC BY-SA 4.0 for commercial and research use; image copyright stays with the original owners. The embeddings are an
  adaptation and are shared under the same license (ShareAlike). No image is included.
- **KuaiRand.** The `LICENSE` file inside `KuaiRand-Pure.tar.gz` is CC BY-SA 4.0. The Zenodo record 10439422 lists
  CC BY 4.0 in its metadata (checked 2026-12-02). The stricter of the two (CC BY-SA 4.0) is applied.
- **FlyWire.** FlyWire's citation guidelines (https://flywire.ai/guidelines, checked 2026-12-02) state "FlyWire's public
  release data is made available under license CC BY-NC 4.0"; the Zenodo record 10676866 ("FlyWire Whole-brain
  Connectome Connectivity Data") lists CC BY 4.0. The stricter license is applied: **non-commercial use only, with
  attribution**. Cite the papers listed in `VERI.md` and follow FlyWire's guidelines when publishing.
- **Personal set (Exp. 13).** Only numbers: CLIP embeddings of cropped/full screen frames, per-segment timing and
  interface signals, and ad-marker scores. Recording names are anonymised (`kayit_1`, `kayit_2`, chronological), and
  file paths, clock times, notes and account names are removed. No frame, video or account name is included.
  The underlying videos belong to their creators; only derived vectors are shared.

## Not included (and why)

- `microsoft/cats_vs_dogs` photos and their CLIP embeddings: the dataset card lists the license as "unknown".
  `python indir.py kedi-kopek` downloads and re-derives them.
- MicroLens-100k covers and embeddings: the dataset page prohibits secondary distribution of modified data.
- YouTube thumbnails, statistics and embeddings (Exp. 9): owned by the channel and YouTube.
- Raw FlyWire tables, Oxford-IIIT Pet images, KuaiRand logs: available from the original sources.
