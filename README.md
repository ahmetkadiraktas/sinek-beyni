# Sinek beyni: a mushroom-body learning model fed with image embeddings

**English** · [Türkçe](README.tr.md)

## Abstract

We built a small model of the *Drosophila* mushroom body (projection neurons → Kenyon cells → two output pools, with
APL-like winner-take-all sparsity and a dopamine-gated, depression-only plasticity rule) and used it as a binary
classifier for images. Images were converted to 512-dimensional CLIP embeddings, compressed to 50-56 "odor channels"
(or kept as 512 raw dimensions) and presented once, in sequence, with a reward or punishment signal. Across 13
experiments we compared the model with logistic regression, a linear SVM and a linear readout of the model's own Kenyon
cell code, over 20 random seeds and with shuffled-label controls. The circuit learns an easy task (cats vs. dogs,
98.1 ± 1.1%) and, when the dominant linear direction is removed, beats logistic regression on the same channels
(71.7 ± 3.8% vs. 56.8 ± 2.8%). On naturally fine-grained tasks (similar breed pairs) it trails logistic regression by
6-8 points while staying within 0-3 points of its own linear ceiling, which locates the loss in the sparse binary code
rather than in the learning rule. Replacing the random PN→KC wiring with the right-hemisphere mushroom body of the
FlyWire connectome did not improve learning; how image channels are assigned to glomeruli mattered more (sorted 97.7%
vs. reversed 65.9%). Evolving developmental parameters of the circuit generalized to unseen tasks (+2.3 / +2.8 points),
whereas evolving individual wires memorized the validation set. In a separate foraging simulation, an extra
"uncertainty dopamine" term, added by assumption, made the agent neglect food for a "phone" whose mean reward was held
constant; with rewards drawn from a real short-video log (KuaiRand), uncertainty roughly halved food intake relative to
a constant phone of the same mean. In a personal set of 228 Reels, watching was predictable from the first frame only
through ad recognition. This is a hobby project, not a fly brain simulation, and it is not peer reviewed.

## 1. Background

**Mushroom body circuit.** In the fly olfactory system, projection neurons (PNs) from antennal-lobe glomeruli contact
a large population of Kenyon cells (KCs). PN→KC connectivity is consistent with random convergence, each KC sampling a
few glomeruli (Caron et al. 2013). Inhibition from the anterior paired lateral (APL) neuron keeps KC odor responses
sparse and decorrelated, which improves learned odor discrimination (Lin et al. 2014). KC axons in the lobes are tiled
into compartments, each pairing mushroom body output neurons (MBONs) with dopaminergic neurons (DANs) (Aso et al.
2014a); MBON activity encodes valence and biases approach or avoidance (Aso et al. 2014b). Pairing KC activity with
dopamine depresses the corresponding KC→MBON synapses (Hige et al. 2015), so a punished odor loses its drive onto
approach-promoting MBONs, and a rewarded odor onto avoidance-promoting ones.

**Reward prediction and uncertainty.** In primates, phasic dopamine signals reward prediction error (Schultz et al.
1997), and a slower, sustained dopamine component grows with reward uncertainty and is largest at a reward probability
of 0.5 (Fiorillo et al. 2003). We used the latter only as motivation for a modelling assumption (Section 2.3); we did
not test it.

**Fly-inspired algorithms.** A sparse random expansion followed by winner-take-all has been used as a
locality-sensitive hash for similarity search ("fly hash", Dasgupta et al. 2017). Our classifier is that idea plus a
dopamine-like readout; we do not claim the architecture is new.

## 2. Model

### 2.1 Circuit (`devre.py`)

- **Input.** An odor vector x ∈ [0, 1]^P, one entry per channel (glomerulus): P = 50 (Exp. 1, 3), 56 (FlyWire
  glomerulus count) or 512 (raw CLIP dimensions).
- **PN → KC.** Drive h = W x. In the *random circuit*, each KC row of W has exactly k ones at random positions
  (k = 7 in Exp. 1 and 3; k = 4 elsewhere, the rounded FlyWire mean). In the *FlyWire circuit*, W is the right-hemisphere
  glomerulus-to-KC synapse count matrix (2,597 × 56), each row normalised to sum 1.
- **APL sparsity.** The top 5% of KCs by drive fire (z_i = 1); all others are silent (z_i = 0).
- **KC → MBON.** Two pools, approach a = Σ_i w_app,i z_i and avoid v = Σ_i w_av,i z_i, all weights initialised to 1.
  Decision: approach (label 1) if a − v > 0.
- **Learning.** Reward (label 1, PAM-like): w_av,i ← w_av,i (1 − η z_i). Punishment (label 0, PPL1-like):
  w_app,i ← w_app,i (1 − η z_i). The rule only depresses. The training set is presented once, in random order.
  η = 0.2 in Exp. 1 and 3, η = 0.05 from Exp. 4 on.
- **Optional extensions** (off by default; earlier results are unchanged): graded KC output, per-KC homeostatic
  thresholds, and two recovery rules (decay of all weights towards 1; potentiation of the opposite weight of active KCs).

For FlyWire, the 48 right-hemisphere MBONs were pooled by their dominant dopaminergic input: 16 PAM-dominated MBONs
form the avoid pool, 27 PPL1-dominated MBONs the approach pool, and 5 without DAN input were left out. With one dopamine
factor per pool, pooling is lossless for this linear readout.

### 2.2 Images to odors (`koku.py`, `kollar.py`)

Images were embedded with OpenCLIP ViT-B-32 (`laion2b_s34b_b79k`) and unit-normalised. PCA was fitted on the training
split only; each component was scaled so that its 1st-99th percentile maps to [0, 1], then clipped. In the "raw 512"
variant each CLIP dimension was scaled the same way. For the FlyWire circuit the image channels have to be assigned to
glomeruli; the default "sorted" assignment maps the most informative component to the most strongly represented
glomerulus (Exp. 4.2). The two standard arms are the random circuit (2,597 KCs, 4 inputs each, 56 channels) and the
FlyWire circuit with sorted assignment.

### 2.3 Foraging agent (`bagimlilik.py`, Exp. 10-12)

A 20-step path connects food and a "phone". Energy drops by 0.002 per step and rises by 0.03 per step of eating;
hunger = 1 − energy; reaching zero energy counts as a death and resets energy to 1. The brain is the same circuit
(50 PN, 2,000 KC, 5%), with input = cue (food or phone, 20 channels) + hunger (30-channel population code). Value =
(a − v) / active KCs; P(phone) = sigmoid(10 (value_phone − value_food)). On arrival the agent stays 20 steps. Food
reward = current hunger. The phone pays 0.2 per scroll on average: mostly 0.1, plus a bonus with probability p
(p = 1, 0.5, 0.2, 0.05; bonus 2.1 at p = 0.05). Dopamine = reward prediction error (capped at 3); learning rate
0.05 × |error|, with potentiation of the opposite weight. **Brain A** (k = 0): prediction error only. **Brain B**: an
additional "uncertainty dopamine" k × (running SD of phone rewards), k = 0.5 or 1, for the phone only. This term is our
assumption, motivated by Fiorillo et al. (2003). Hypotheses were written down before each run.

## 3. Methods

**Datasets.** `microsoft/cats_vs_dogs` (500 + 500 images, seed 0); Oxford-IIIT Pet (37 breeds, 7,390 images; four
similar pairs of ~400 images); FlyWire FAFB v783 (right mushroom body); MicroLens-100k (9,870 covers labelled by
monthly top vs. bottom view quartile); thumbnails of one YouTube channel (117 videos from 2024-26, 375 from 2020-26);
KuaiRand-Pure (`tab=1` watch ratios: 1,178,025 random-feed and 223,513 algorithmic-feed impressions); 228 Reels from
two screen recordings of one person. Versions, licenses and download: `VERI.md`.

**Controls and baselines.** Untrained circuit; shuffled labels (dopamine sign randomised); logistic regression (LR) and
linear SVM on the same odor channels; LR on raw 512-d CLIP; "ceiling" = LR on the circuit's own KC code (the best
linear readout of the representation). Odor transforms were always fitted on the training split only.

**Seeds and splits.** Unless stated otherwise: 20 seeds, each with a new stratified 80/20 split, a new odor transform
and a new random circuit; ± is the SD across seeds. Exp. 8: 5 random splits and one time-based split (oldest 80% for
training). Exp. 9 A: 5-fold CV × 20 repeats; 100 label shuffles give the null mean and 95th percentile. Exp. 13:
stratified *grouped* 5-fold CV × 20 repeats (repeated views of the same Reel stay in one fold), labels shuffled within
recording, 100 shuffles. Simulations: 20 seeds, 30,000 steps, metrics over the last 10,000.

**Metrics.** Accuracy on held-out data; AUC where classes are unbalanced (Exp. 13; the fly's score is a − v). For
simulations: share of time at food and at the phone, mean hunger, share of time on the phone while hunger > 0.5,
number of flies that died at least once, and total deaths.

## 4. Results

Numbers are percentages unless stated, taken from `SONUCLAR.md` or `sonuclar/*.json` and rounded to one decimal.
Section numbers follow `SONUCLAR.md` (there is no section 2).

### Exp. 1. Toy data (`deney_sahte.py`)

50 PN → 2,000 KC (7 inputs), η = 0.2, two prototype odors plus noise, 600 samples, 20 seeds (only means were printed).

| Noise | Untrained | Shuffled labels | Trained |
| --- | --- | --- | --- |
| 0.1 | 50.1 | 48.1 | 100.0 |
| 0.3 | 50.1 | 46.9 | 100.0 |
| 0.5 | 50.1 | 46.1 | 98.7 |
| 0.8 | 50.1 | 47.4 | 91.6 |
| 1.2 | 50.1 | 47.0 | 80.4 |

Learning comes from the dopamine rule; both controls stay at chance.

### Exp. 3. Cats vs. dogs

The first PCA channel alone nearly separates the classes (`sonuclar/3_2_koku_haritasi.png`). A CLIP zero-shot "cage
or shelter" probability > 0.5 occurred for 17% of cats and 16% of dogs, so background was not a confound.

**3.3 Full and "hard" mode** (hard = most informative PCA channels removed; 2,000 KC, k = 7, η = 0.2):

| Mode | Untrained | Shuffled | Fly | Ceiling (LR on KC code) | LR (odor) | SVM (odor) | LR (raw 512) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full (50 ch) | 50.0 | 48.4 ± 7.0 | **98.1 ± 1.1** | 98.9 ± 0.8 | 99.6 ± 0.4 | 99.2 ± 0.5 | 99.6 ± 0.4 |
| PC1 removed | 50.0 | 50.5 ± 4.6 | **71.7 ± 3.8** | 84.2 ± 2.0 | 56.8 ± 2.8 | 93.6 ± 1.9 | 99.6 ± 0.4 |
| PC1-5 removed | 50.0 | 50.1 ± 4.3 | **69.2 ± 4.1** | 80.2 ± 3.0 | 55.1 ± 3.2 | 90.9 ± 2.4 | 99.6 ± 0.4 |

Without PC1 the remaining information is non-linear (SVM 93.6%): the KC expansion lets the fly exceed LR on the same
channels by ~15 points, and the best linear readout of the same KC code reaches 84.2%.

**3.4 Where the 12-point loss comes from** (fly / ceiling):

| Setting | Full | Hard (PC1 removed) |
| --- | --- | --- |
| default (η 0.2, 1 pass, 5%, 2,000 KC) | 98.1 ± 1.1 / 98.9 | 71.7 ± 3.8 / 84.2 |
| η 0.05 | 98.4 ± 1.0 / 98.9 | 79.3 ± 3.5 / 84.2 |
| η 0.5 | 77.9 ± 7.2 / 98.9 | 62.9 ± 3.4 / 84.2 |
| 3 passes | 78.3 ± 7.2 / 98.9 | 63.1 ± 3.6 / 84.2 |
| sparsity 10% | 72.7 ± 9.3 / 99.2 | 60.9 ± 3.6 / 84.9 |
| 5,000 KC | 98.6 ± 0.9 / 99.0 | 72.8 ± 4.1 / 89.2 |
| η 0.05 + 2% + 5,000 KC | 98.6 ± 0.9 / 98.7 | **82.2 ± 3.5** / 86.8 |

Because the rule only depresses, frequently active KCs lose both output weights (saturation); harsher learning hurts
even the full task. Gentle learning closes most of the gap; the best setting moves away from biological KC numbers.

**3.5 Recovery rules.** Decay towards 1 or potentiation of the opposite weight made repeated training robust in full
mode (η 0.2, 3 passes: 78.3% → 99.0% with decay 0.001) but never beat depression-only learning in hard mode (η 0.05,
1 pass: 79.3%).

### Exp. 4. FlyWire connectivity

**4.1 Right mushroom body (v783).** 2,597 KCs (KCg-m 1,120, KCab 799, KCapbp 466, KCg-d 148, KCab-p 61); 139
uniglomerular PNs from 56 glomeruli; 48 MBONs (35 types); 165 DANs (PAM 153, PPL1 8, PPL2 4); 1 APL. PN→KC: 158,898
synapses, 3.9 glomeruli per KC on average, 246 KCs without olfactory input. KC→MBON: 72,674 synapses.

**4.2 Real vs. random wiring** (56 channels, η 0.05, 5%, channel→glomerulus assignment random per seed):

| Condition | Full (PC 1-56) | Hard (PC 2-57) |
| --- | --- | --- |
| random, matched size (2,597 KC, 4 inputs) | 97.9 ± 1.1 | **75.4 ± 3.4** |
| real, glomeruli shuffled within each KC | 97.3 ± 1.1 | 71.2 ± 2.6 |
| **real** (row-normalised input, MBON weights 1) | 94.9 ± 5.7 | 69.5 ± 4.1 |
| real, untrained | 50.0 | 50.0 |
| real, ceiling (KC code + LR) | 95.9 ± 5.2 | 76.2 ± 3.4 |
| real, raw synapse counts | 87.2 ± 14.4 | 56.8 ± 2.6 |
| real + real KC→MBON weights | 87.4 ± 8.1 | 59.2 ± 4.4 |
| LR (odor) | 99.6 ± 0.4 | 56.9 ± 2.8 |

Glomerular representation in the real circuit is very unequal (median 38.8; DP1m 128.5; VP1l+ reaches no KC). The
assignment of image channels to glomeruli dominates (full / hard): random 94.5 / 69.7, **sorted 97.7 / 73.5**,
reversed 65.9 / 64.5. In full mode, accuracy correlated with the representation of the glomerulus receiving PC1
(r = 0.56).

**4.3 Homeostasis does not close the remaining gap** (prediction written before the test; not supported):

| Arm | Full | Hard | + homeostasis, full | + homeostasis, hard |
| --- | --- | --- | --- | --- |
| random circuit | 98.1 ± 0.9 | 75.8 ± 3.8 | 95.2 ± 1.7 | 75.9 ± 3.5 |
| real, random assignment | 94.5 ± 6.1 | 69.7 ± 3.6 | 91.5 ± 5.5 | 68.9 ± 4.3 |
| real, sorted assignment | 97.7 ± 1.1 | 73.5 ± 3.6 | 97.0 ± 1.3 | 72.7 ± 3.6 |

Most of the remaining hard-mode gap came from the variable number of inputs per KC (random circuit with the real
in-degree distribution: 55.5% without normalisation, 74.1% with it); the rest was below the seed SD (±3.6).

### Exp. 5. Similar breed pairs (Oxford-IIIT Pet)

~400 images per pair (320 train / 80 test), 56 channels, η 0.05, 5%, 2,597 KC.

| Pair | Random circuit | FlyWire (sorted) | FlyWire (random assignment) | LR (odor) | SVM (odor) | LR (raw 512) |
| --- | --- | --- | --- | --- | --- | --- |
| Pit bull / Staffordshire | 78.6 ± 3.9 | 78.5 ± 5.0 | 73.4 ± 5.6 | 86.3 ± 2.9 | 88.2 ± 3.5 | 82.9 ± 2.8 |
| Birman / Ragdoll | 81.7 ± 4.7 | 80.2 ± 3.1 | 75.6 ± 4.9 | 87.7 ± 3.9 | 87.6 ± 2.8 | 87.3 ± 3.4 |
| British Shorthair / Russian Blue | 84.9 ± 4.7 | 82.9 ± 4.5 | 79.1 ± 5.9 | 92.6 ± 3.4 | 92.8 ± 3.0 | 92.0 ± 2.9 |
| Bengal / Egyptian Mau | 85.3 ± 3.9 | 83.7 ± 3.0 | 76.6 ± 4.6 | 90.2 ± 3.1 | 92.2 ± 3.0 | 88.4 ± 3.4 |

The fly trails LR by 6-8 points but is within 0-3 points of its own ceiling (81.4, 80.3, 85.4, 86.1): the loss is in
the sparse binary code, not in the learning rule. The best setting of 3.4 did not help here.

### Exp. 6. Evolving the PN→KC layer

- **6a-6c, wire-level evolution** (population 30, 40 generations; fitness = validation accuracy). Validation accuracy
  rose (6c: +6.7 random, +4.5 FlyWire), but the change on the held-out pair was +0.02 / −0.06 points: memorisation. In
  the 6a pilot, validation rose 73.8 → 79.4 while test fell 81.2 → 80.0.
- **6d, gene-level evolution with a confidence bonus** (genes: glomerulus preference, inputs per KC, sparsity, η,
  graded output; developmental noise; a new validation split each generation). Evolution pushed η to its upper bound
  (0.40); held-out pair −4.8 / −4.4 points: reward hacking.
- **6e, gene-level evolution, accuracy only** (leave one pair out; mean of 20 outer splits):

| Start | Held-out pair | Before → after | LR | Genes (inputs, sparsity, η, graded) |
| --- | --- | --- | --- | --- |
| random | Pit bull / Staffordshire | 79.6 → 79.9 | 86.3 | 11, 0.18, 0.011, 0.00 |
| random | Birman / Ragdoll | 80.6 → 86.0 | 87.7 | 11, 0.25, 0.069, 0.81 |
| random | British / Russian | 85.5 → 87.2 | 92.6 | 10, 0.25, 0.060, 0.88 |
| random | Bengal / Mau | 85.5 → 87.2 | 90.2 | 11, 0.19, 0.011, 0.58 |
| FlyWire | Pit bull / Staffordshire | 78.5 → 80.8 | 86.3 | (4), 0.25, 0.050, 0.00 |
| FlyWire | Birman / Ragdoll | 80.2 → 83.6 | 87.7 | (4), 0.25, 0.030, 0.05 |
| FlyWire | British / Russian | 82.9 → 86.6 | 92.6 | (4), 0.25, 0.025, 0.43 |
| FlyWire | Bengal / Mau | 83.7 → 85.7 | 90.2 | (4), 0.25, 0.043, 0.49 |

Mean change on the never-seen pair: **+2.3** (random) and **+2.8** (FlyWire). Evolution consistently chose a denser
code (18-25%, at the search bound), slower learning (0.01-0.07), more inputs per KC in the random circuit (10-11) and,
in most runs, graded output (0.4-0.9), all of which relax the binary-code bottleneck found in Exp. 5.

### Exp. 7. Number of channels (random circuit, default settings)

| Task | 56 PCA | 128 PCA | 256 PCA | 512 (raw CLIP for pairs) | LR (56) |
| --- | --- | --- | --- | --- | --- |
| Pit bull / Staffordshire | 79.6 | 73.6 | 63.3 | 84.6 | 86.3 |
| Birman / Ragdoll | 80.6 | 76.4 | 64.6 | 85.7 | 87.7 |
| British / Russian | 85.5 | 80.2 | 68.7 | 88.8 | 92.6 |
| Bengal / Mau | 85.5 | 82.6 | 71.5 | 86.2 | 90.2 |
| Cats vs. dogs, hard (PCA 2..N+1) | 75.0 | 69.3 | 62.7 | 55.0 | 56.9 |

More PCA channels hurt: trailing components are mostly noise but are scaled to the same range, and each KC weights its
inputs equally; with a common scale most of the drop disappeared. Raw CLIP dimensions helped.

### Exp. 8. Short-video covers (MicroLens-100k)

9,870 videos; label = top vs. bottom view quartile within each month (4,940 / 4,930).

| Arm | Random split (5 seeds) | Time-based split |
| --- | --- | --- |
| random circuit (raw 512) | 68.6 ± 0.8 | 67.0 |
| random circuit (56 PCA) | 67.0 ± 1.3 | 62.5 |
| FlyWire (56, sorted) | 68.6 ± 0.9 | 67.8 |
| LR (56) | 71.8 ± 0.8 | 71.5 |
| SVM (56) | 72.3 ± 1.0 | 70.8 |
| LR (raw 512) | 72.0 ± 0.8 | 71.1 |

**8b.** Gene-level evolution on the older 80% made results worse on new videos (random 512: 67.6 → 60.6; FlyWire
56: 67.8 → 64.9). Evolution ran on 2,250-image subsets, where fast learning (η 0.20-0.28) helps; with the full 7,896
images the same η saturates.

### Exp. 9. YouTube thumbnails of one channel

A: 2024-26 only (117 videos), label = above the 3-year median, 5-fold CV × 20. B: 2020-26 (375 videos), label = above
a centred 31-video running median, oldest 300 for training / newest 75 for testing.

| Arm | A | A, shuffled 95th pct. | B | B, shuffled 95th pct. |
| --- | --- | --- | --- | --- |
| random circuit (raw 512) | **64.7 ± 2.6** | 58.2 | **61.6 ± 4.4** | 57.3 |
| random circuit (56) | 60.4 ± 3.3 | 58.1 | 57.9 ± 3.4 | 57.4 |
| FlyWire (56) | 62.4 ± 2.7 | 56.5 | 60.0 | 58.7 |
| LR (raw 512) | 62.5 ± 1.9 | 59.1 | 61.3 | 58.7 |
| LR (56) | 59.3 ± 2.2 | 58.2 | 54.7 | 58.7 |
| SVM (56) | 62.6 ± 2.7 | 59.0 | 60.0 | 60.0 |
| majority | 50.4 | | 52.0 | |

On the same splits the fly led LR in 12 of 20 repeats (mean +2.2 points): within noise.

### Exp. 10. The "addicted fly" (phone mean reward fixed at 0.2)

Last 10,000 steps, 20 seeds:

| Uncertainty | Brain | Food | Phone | Mean hunger | Phone while hungry | Flies that died |
| --- | --- | --- | --- | --- | --- | --- |
| none (p = 1) | all identical | 20.0 ± 0.9 | 47.1 ± 2.0 | 0.095 ± 0.006 | 0.0 | 0/20 |
| p = 0.5 | A | 20.9 ± 0.7 | 45.2 ± 1.0 | 0.090 ± 0.003 | 0.0 | 0/20 |
| p = 0.5 | B, k = 1 | 15.8 ± 0.7 | 55.8 ± 1.4 | 0.121 ± 0.006 | 0.0 | 0/20 |
| p = 0.2 | A | 22.1 ± 1.0 | 43.5 ± 1.3 | 0.086 ± 0.004 | 0.0 | 0/20 |
| p = 0.2 | B, k = 1 | 12.6 ± 0.7 | 63.9 ± 1.9 | 0.158 ± 0.011 | 0.3 ± 0.6 | 1/20 |
| p = 0.05 | A | 22.4 ± 1.0 | 42.9 ± 1.3 | 0.085 ± 0.004 | 0.0 | 0/20 |
| p = 0.05 | B, k = 0.5 | 12.7 ± 0.7 | 63.4 ± 1.8 | 0.155 ± 0.007 | 0.1 ± 0.1 | 0/20 |
| p = 0.05 | B, k = 1 | **8.1 ± 0.5** | **75.9 ± 1.3** | **0.263 ± 0.018** | **6.2 ± 2.8** | **9/20** (13 deaths) |

H1 (prediction error alone does not produce addiction) and H2 (with uncertainty dopamine, food intake falls with
uncertainty in a dose-dependent way) held. Without uncertainty the three brains are identical. The mechanism that
produces the effect was put in by us.

### Exp. 11. Feeding at the screen, then moving the food away

Phase 1 (steps 0-20k) as Exp. 10 with p = 0.05; phase 2 (20-30k) food next to the phone, with a mixed cue while
eating; phase 3 (30-40k) food D steps away. 20 seeds (only means stored). Values: fed at screen / control.

| Brain | D | Steps to first meal | Hunger then | Deaths, first 2,000 steps | Phase-3 hunger | Phase-3 deaths |
| --- | --- | --- | --- | --- | --- | --- |
| A | 20 | 79 / 36 | 0.20 / 0.16 | 0 / 0 | 0.087 / 0.086 | 0 / 0 |
| A | 40 | 99 / 46 | 0.24 / 0.18 | 0 / 0 | 0.120 / 0.118 | 0 / 0 |
| B | 20 | **342** / 138 | 0.55 / 0.44 | **11** / 2 | 0.284 / 0.263 | 21 / 10 |
| B | 40 | **362** / 156 | 0.59 / 0.48 | **12** / 2 | 0.305 / 0.291 | 15 / 8 |

The predicted mechanism (the phone gains value) did not hold: phone value at the end of phase 2 was 0.549 vs. 0.558.
Food lost value instead: mean dopamine while eating in phase 2 was −0.067 in brain B (control +0.006).

### Exp. 12. Phone rewards from a real feed (KuaiRand)

| Feed (`tab=1`) | Skipped | Valid view | Long view | Like/follow/comment/share | Watch ratio mean (median) |
| --- | --- | --- | --- | --- | --- |
| random | 82.1 | 17.7 | 8.5 | 0.56 | 0.227 (0.037) |
| algorithmic | 49.8 | 49.8 | 35.2 | 2.39 | 0.420 (0.136) |

Phone reward per scroll = a watch ratio drawn from the corresponding feed (capped at 3). The algorithmic feed roughly
doubles the mean (0.420 vs. 0.227) with almost the same SD (0.58 vs. 0.57).

**12a** (last 10,000 steps, 20 seeds, means):

| Phone | Brain | Food | Phone | Mean hunger | Phone while hungry | Flies died | Deaths |
| --- | --- | --- | --- | --- | --- | --- | --- |
| slot machine (mean 0.2) | A | 22.4 | 42.9 | 0.085 | 0 | 0/20 | 0 |
| slot machine | B | 8.1 | 75.9 | 0.263 | 6.2 | 9/20 | 13 |
| random feed (0.227) | A | 21.9 | 43.4 | 0.086 | 0 | 0/20 | 0 |
| random feed | B | 6.9 | 79.4 | 0.336 | 15.8 | 14/20 | 34 |
| algorithmic feed (0.420) | A | 14.8 | 57.9 | 0.131 | 0.1 | 0/20 | 0 |
| algorithmic feed | B | **4.7** | **85.9** | **0.420** | **30.6** | **19/20** | **137** |
| constant 0.227 | A and B | 18.3 | 50.3 | 0.104 | 0 | 0/20 | 0 |
| constant 0.420 | A and B | 10.7 | 68.4 | 0.185 | 0.6 | 0/20 | 0 |

**12b** (Exp. 11 repeated, brain B, food 20 steps away; fed at screen / control): steps to first meal 342 / 138 (slot
machine), 634 / 120 (random feed), 1,562 / 334 (algorithmic feed), 142 / 106 (constant 0.420); deaths in the first
2,000 steps 11 / 2, 26 / 7, 53 / 20, 0 / 1.

**12c, reward scale** (brain B; food share / deaths):

| Scale | Random feed | Constant, same mean | Algorithmic feed | Constant, same mean |
| --- | --- | --- | --- | --- |
| ×0.5 | 12.7 / 1 | 26.3 / 0 | 10.7 / 2 | 19.3 / 0 |
| ×1 | 6.9 / 34 | 18.3 / 0 | 4.7 / 137 | 10.7 / 0 |
| ×2 | 0.2 / 396 | 9.9 / 1 | 0.2 / 394 | 1.2 / 335 |

Robust at ×0.5 and ×1: in brain B, uncertainty roughly halves food intake relative to a constant phone with the same
mean. Not robust: death counts, and the ranking of the algorithmic feed against the slot machine (Section 5). At ×2
uncertainty and a high mean can no longer be separated.

### Exp. 13. A personal "will I watch it?" fly

Two screen recordings of one person scrolling Instagram Reels; 228 Reels (85 + 143) after excluding 4 truncated
segments and 1 non-Reel card. Input: CLIP embedding of the cropped frame 0.3 s after the scroll settled. Label: content
time (2× playback counted double) ≥ threshold. 55 Reels carry a "Sponsored" marker, detected by template matching and
never given to the models. Grouped 5-fold CV × 20; labels shuffled within recording, so the null AUC is 57-63%, not 50.

| Threshold | Majority | Fly | Fly (balanced) | LR | Shuffled 95th (LR acc.) | Fly AUC | Balanced AUC | LR AUC | Shuffled AUC 95th | Ad rule |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 s | 71.9 | 71.9 ± 0.0 | 83.6 ± 0.8 | **86.6 ± 0.6** | 72.4 | 86.2 ± 0.9 | 86.0 ± 1.0 | 86.0 ± 0.8 | 60.2 | 91.7 |
| **3 s** | 55.3 | 56.5 ± 1.7 | **63.8 ± 1.6** | **63.6 ± 1.2** | 57.0 | 68.3 ± 1.9 | 68.4 ± 1.9 | **70.7 ± 1.1** | 57.3 | 68.9 |
| 5 s | 66.2 | 66.2 ± 0.0 | 60.0 ± 2.7 | 63.9 ± 1.4 | 67.1 | 62.9 ± 2.0 | 65.0 ± 2.3 | 66.5 ± 1.7 | 59.8 | 66.2 |
| 10 s | 79.8 | 79.8 ± 0.0 | 69.5 ± 2.0 | 79.8 ± 0.2 | 80.3 | 60.1 ± 3.5 | 69.9 ± 3.0 | 72.0 ± 1.6 | 62.6 | 79.8 |

A rule that looks only at the "Sponsored" marker (68.9% at 3 s) beats every model. None of the 55 ads was watched for
3 s, and ads are recognisable from the cropped first frame (LR 95.2% vs. 75.9% majority). Without ads (173 Reels),
every arm at every threshold stayed below the shuffled ceiling (3 s: AUC 50.3 ± 3.1 fly, 48.5 ± 3.2 balanced fly,
51.5 ± 2.8 LR; ceiling 60.2), and learning curves stayed flat around 50% from 20 to 138 training Reels. With unbalanced
classes the fly's decision collapses to the majority class while its ranking (AUC) remains; presenting a
class-balanced training sequence to the same circuit brings accuracy level with LR (+0.2 ± 2.0 points) with AUC 1-2
points lower.

## 5. Limitations and retracted claims

- **Not a fly brain.** The circuit is a few hundred lines; we chose every mechanism, including the depression-only rule,
  pooled MBONs and winner-take-all APL. Image embeddings are not odors, and every FlyWire result depends on how image
  channels are assigned to glomeruli.
- **Addiction was assumed, not discovered.** Brain B's uncertainty term is our assumption; brain A never developed
  the behaviour. The foraging world, the reward scale (one fully watched video = eating at full hunger) and the values
  of k are arbitrary choices fixed before the runs. KuaiRand rewards were drawn independently (feed order was not
  preserved), and that `tab=1` is a Reels-like single-column feed is not documented (not verified).
- **Small effects.** Many differences are within the seed SD; single-split results (time-based, across recordings) are
  weak evidence. Exp. 13 is one person, two days, 228 Reels.
- **Retracted or downgraded:**
  - "The algorithmic feed is more dangerous than a slot machine" (12, H9): reversed at reward scale ×0.5 (12c).
  - "19 of 20 flies died": holds only at scale ×1; 2 of 20 at ×0.5 (12c).
  - "With little data the fly is at least as good as logistic regression" (9): did not hold in Exp. 13.
  - "Evolution improves the circuit" (6a-6c): memorisation of the validation set; 6d was reward hacking. Only 6e
    generalised.
  - Homeostasis explains the FlyWire gap (4.3): not supported.
  - Feeding at the screen makes the phone more valuable (11, mechanism of H5): not supported; food lost value
    instead. Effect of distance (H6): weak.
  - "Most cats are in cages" (3.1): an impression from 8 images; measurement did not support it.
- The `*_tani.txt` files are outputs of ad-hoc diagnostic runs whose scripts are not in the repository.

## 6. Reproducibility

**Setup** (tested with Python 3.12.15):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # core: experiments, tests, demo, indir.py
pip install -r requirements-clip.txt     # optional: CLIP (torch, open_clip_torch), yt-dlp, pygame
python -m pytest                         # run from the repository root
```

With only `requirements.txt` and no downloads: 177 passed, 16 skipped (~16 s). Skipped tests name the missing file or package (cats-vs-dogs
regression guards and demo checks, the MicroLens demo task, `yt-dlp`, `pygame`).

**What runs without downloads**

| Exp. | Command | Data | Time | Re-run in a clean clone |
| --- | --- | --- | --- | --- |
| 1 | `python deney_sahte.py` | none | 31 s | table identical to `SONUCLAR.md` 1 |
| 5 | `python deney_irk.py` | Oxford-IIIT Pet + FlyWire (in repo) | 34 s | `5_irk.json` byte-identical |
| 6a-6e | `deney_evrim.py --pilot`, `deney_evrim_genel.py`, `deney_evrim_bdb.py`, `deney_evrim2.py [--sadece-dogruluk]` | same | long (6b: 44 min with 6 processes) | not re-run |
| 10 | `python deney_bagimlilik.py` | none | 37 s | `10_bagimlilik.json`, `.png`, `10_ornek_iz.npz` byte-identical |
| 11 | `python deney_besleme.py` | none | ~31 s (original run) | not re-run |
| 12 | `python deney_algoritma.py` | KuaiRand (in repo) | 110 s | `12_algoritma.json`, `.png` byte-identical |
| 12c | `python deney_olcek.py` | KuaiRand (in repo) | not measured | not re-run |
| 13 | `python deney_kisisel.py`, then `python kisisel_grafik.py` | personal set (in repo) | several hours (first section, 4 thresholds: 33 min) | first section of `13_kisisel.json` identical (rest not re-run); `13_kisisel.png` byte-identical |
| demo | `python -m gosterim.sunucu` → http://127.0.0.1:8765 | Oxford-IIIT Pet + FlyWire (in repo) | ready in ~3 s | — |

Each experiment script overwrites its result file in `sonuclar/`, so `git diff sonuclar/` shows any difference. Times
were measured on a fanless laptop; scripts use at most 2 processes.

**What needs a download** (`indir.py`; details in `VERI.md`)

| Exp. | Command |
| --- | --- |
| 3.2-3.5, 4.2, 4.3, 7, `simulasyon.py`, cats-vs-dogs demo task | `python indir.py kedi-kopek` (722 MB, then CLIP) |
| images in the demo's breed tasks | `python indir.py pets` (234 MB) |
| re-deriving `veri/kuairand/oduller.npz` | `python indir.py kuairand` (47 MB), then `python kuairand_oduller.py` |
| re-deriving `veri/flywire/mb_sag.npz` | FlyWire login required; `python indir.py flywire` prints the steps |
| 8, 8b | MicroLens-100k, manual (`VERI.md` 4) |
| 9 | YouTube collection, manual (`VERI.md` 6) |

Checked on 2026-12-02 in a clean clone: `python indir.py kuairand` followed by `python kuairand_oduller.py` reproduced
the arrays in `veri/kuairand/oduller.npz` exactly. The Hugging Face downloads were not run end to end; the pinned
revisions were checked to serve files whose SHA-256 equals that of the files used in the experiments.

**Demo** (`gosterim/`, not used as evidence): a browser view of the 3D FlyWire mushroom body, switching between the
random and FlyWire circuits and their evolved variants, and "try it yourself" on held-out images. Without downloads the
breed-pair tasks work with placeholder thumbnails; the cats-vs-dogs and Reels tasks are listed as unavailable together
with the command that enables them. Uploading your own photo needs `requirements-clip.txt` (the first upload downloads
the ~605 MB CLIP weights); otherwise the page shows the install command.

**Your own Reels dataset.** `reels_*.py` and `kisisel_*.py` turn a phone screen recording into an Exp. 13 dataset;
see `veri/kisisel/OKU.md`. The pipeline is tuned to the Turkish Instagram interface at 540 × 1206 and needs `ffmpeg`.

## 7. Data and licenses

- **Code** (`*.py`, `tests/`, `gosterim/`): MIT (`LICENSE`).
- **Texts and our result files** (`README*.md`, `SONUCLAR.md`, `VERI.md`, `sonuclar/` except FlyWire-derived files):
  CC BY 4.0, attribution "Kadir Aktaş, sinek-beyni".
- **Data derivatives in this repository** (`veri/LICENSE-DATA.md`): Oxford-IIIT Pet embeddings and KuaiRand watch
  ratios under CC BY-SA 4.0; FlyWire-derived files under CC BY-NC 4.0 (FlyWire's guideline and its Zenodo record
  disagree; the stricter license is applied: non-commercial use, with attribution); the personal Reels numbers under
  CC BY 4.0.
- **Not redistributed:** cats-vs-dogs images and embeddings (license "unknown"), anything from MicroLens (secondary
  distribution prohibited), YouTube thumbnails, raw FlyWire / Oxford-IIIT Pet / KuaiRand files, and every frame or
  video of the personal recordings.

## 8. Repository layout

| Path | Content |
| --- | --- |
| `devre.py`, `koku.py`, `kollar.py` | circuit and learning rule; CLIP → odor; the two standard arms |
| `flywire.py`, `gercek_devre.py` | FlyWire tables → right mushroom body circuit |
| `evrim.py`, `evrim2.py` | wire-level and gene-level evolution |
| `bagimlilik.py` | foraging world (Exp. 10-12) |
| `deney_*.py` | one script per experiment |
| `indir.py`, `veri_hazirla.py`, `clip_cikar.py`, `pets_clip.py`, `microlens_clip.py`, `kuairand_oduller.py`, `youtube_topla.py`, `youtube_clip.py` | data download and preparation |
| `reels_*.py`, `kisisel_*.py` | screen recording → personal dataset and Exp. 13 |
| `gosterim/` | browser demo (reads experiment code, never writes results) |
| `veri/` | shared numerical derivatives (`veri/LICENSE-DATA.md`) |
| `sonuclar/` | results: `*.json` raw, `*_cikti.txt` console output, `*_tani.txt` diagnostics, `*.png` figures |
| `SONUCLAR.md` | lab notebook (Turkish): every setting, number, observation and retraction |
| `VERI.md` | datasets, versions, licenses, download |
| `tests/` | unit tests and regression guards |

Code comments and the lab notebook are in Turkish. Much of the code and analysis was written with an AI coding
assistant; decisions and interpretations are recorded in `SONUCLAR.md`.

## 9. References

Biology and theory

- Aso, Y., Hattori, D., Yu, Y., et al. (2014a). The neuronal architecture of the mushroom body provides a logic for associative learning. *eLife* 3, e04577. https://doi.org/10.7554/eLife.04577
- Aso, Y., Sitaraman, D., Ichinose, T., et al. (2014b). Mushroom body output neurons encode valence and guide memory-based action selection in *Drosophila*. *eLife* 3, e04580. https://doi.org/10.7554/eLife.04580
- Caron, S. J. C., Ruta, V., Abbott, L. F., Axel, R. (2013). Random convergence of olfactory inputs in the *Drosophila* mushroom body. *Nature* 497, 113-117. https://doi.org/10.1038/nature12063
- Dasgupta, S., Stevens, C. F., Navlakha, S. (2017). A neural algorithm for a fundamental computing problem. *Science* 358, 793-796. https://doi.org/10.1126/science.aam9868
- Fiorillo, C. D., Tobler, P. N., Schultz, W. (2003). Discrete coding of reward probability and uncertainty by dopamine neurons. *Science* 299, 1898-1902. https://doi.org/10.1126/science.1077349
- Hige, T., Aso, Y., Modi, M. N., Rubin, G. M., Turner, G. C. (2015). Heterosynaptic plasticity underlies aversive olfactory learning in *Drosophila*. *Neuron* 88, 985-998. https://doi.org/10.1016/j.neuron.2015.11.003
- Lin, A. C., Bygrave, A. M., de Calignon, A., Lee, T., Miesenböck, G. (2014). Sparse, decorrelated odor coding in the mushroom body enhances learned odor discrimination. *Nature Neuroscience* 17, 559-568. https://doi.org/10.1038/nn.3660
- Schultz, W., Dayan, P., Montague, P. R. (1997). A neural substrate of prediction and reward. *Science* 275, 1593-1599. https://doi.org/10.1126/science.275.5306.1593

Connectome

- Dorkenwald, S., et al. (2024). Neuronal wiring diagram of an adult brain. *Nature* 634, 124-138. https://doi.org/10.1038/s41586-024-07558-y
- Schlegel, P., et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature* 634, 139-152. https://doi.org/10.1038/s41586-024-07686-5
- Zheng, Z., et al. (2018). A complete electron microscopy volume of the brain of adult *Drosophila melanogaster*. *Cell* 174, 730-743.e22. https://doi.org/10.1016/j.cell.2018.06.019
- FlyWire Codex: https://codex.flywire.ai ; http://dx.doi.org/10.13140/RG.2.2.35928.67844

Datasets and models

- Elson, J., Douceur, J. R., Howell, J., Saul, J. (2007). Asirra: a CAPTCHA that exploits interest-aligned manual image categorization. *Proc. 14th ACM CCS*, 366-374. https://doi.org/10.1145/1315245.1315291
- Parkhi, O. M., Vedaldi, A., Zisserman, A., Jawahar, C. V. (2012). Cats and dogs. *IEEE CVPR 2012*, 3498-3505. https://doi.org/10.1109/CVPR.2012.6248092
- Ni, Y., Cheng, Y., Liu, X., Fu, J., Li, Y., He, X., Zhang, Y., Yuan, F. (2023). A content-driven micro-video recommendation dataset at scale. arXiv:2309.15379.
- Gao, C., Li, S., Zhang, Y., Chen, J., Li, B., Lei, W., Jiang, P., He, X. (2022). KuaiRand: an unbiased sequential recommendation dataset with randomly exposed videos. *CIKM '22*, 3953-3957. https://doi.org/10.1145/3511808.3557624
- Ilharco, G., et al. (2021). OpenCLIP. Zenodo. https://doi.org/10.5281/zenodo.5143773
- Cherti, M., et al. (2023). Reproducible scaling laws for contrastive language-image learning. *CVPR 2023*, 2818-2829. https://doi.org/10.1109/CVPR52729.2023.00276

## Acknowledgements

The FlyWire team and community; the authors of KuaiRand, MicroLens, Oxford-IIIT Pet and Asirra; the OpenCLIP and LAION
teams.

Video (Turkish): https://youtu.be/1jTs3VNdQcA
