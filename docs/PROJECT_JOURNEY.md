# Our journey through the AN2DL 2026/27 challenge

*Al Dente Layers. A plain-language account of what we did, why, what worked, what did not, and what we got.
Written on 6 December 2026, two days before the deadline.*

This document is for a team member who was not following every experiment. It tries to explain every idea without
assuming deep-learning jargon; a glossary is at the start. Numbers come from our executed notebooks, our research
logs (`src/RESEARCH_LOG*.md`) and the Kaggle submission history (`src/final/inputs/kaggle_submissions.csv`).

---

## 0. Glossary: the words used below

| Word | Meaning in our project |
|---|---|
| **Weighted F1** | The competition score. For each class, F1 balances "how many of my predictions of this class are right" (precision) and "how many images of this class I found" (recall). The ten class F1 values are averaged, weighted by how common each class is. 1.0 is perfect. |
| **Public / private leaderboard** | Kaggle scores our test predictions on a hidden part of the 14,736 test images (public, visible during the challenge) and, at the end, on a different hidden part (private, decides the final ranking). We never saw any test label. |
| **Training / validation** | We learn from labelled training images and measure on labelled images the model did *not* learn from (validation), to estimate how it will do on the test set. |
| **Fold, cross-validation** | We split the labelled images into 5 groups (folds). Training on some folds and validating on another, then rotating, lets every image be used once for validation. |
| **OOF (out-of-fold) prediction** | The prediction for an image made by a model that never saw that image. Collecting OOF predictions for all development images gives our main offline score. |
| **Strict OOF** | Our final validation protocol: folds 1–4 (2,104 images), group-safe, fold 0 sealed (never used). Explained in Section 3. |
| **Backbone** | The big "feature extractor" part of a network, usually pretrained by someone else on millions of generic images. We add a small classification **head** on top. |
| **Pretrained / fine-tuning** | Starting from a network that already learned generic visual features, then continuing training on our galaxies. *Partial* fine-tuning trains only the last layers; *full* fine-tuning trains everything. |
| **ViT (Vision Transformer)** | A network type that cuts the image into patches and lets every patch "look at" every other one (self-attention). DINOv2 ViT-B/14 is the "base" size, with 14×14-pixel patches. |
| **ConvNeXt** | A modern convolutional network (CNN): it scans the image with small filters, building local-to-global features. Sizes T (tiny) < S < B (base) < L (large). |
| **DINOv2 / DINOv3** | Families of general-purpose backbones from Meta, trained *without labels* (self-supervised) on huge generic image collections. Allowed by the rules (not astronomy-specific). |
| **Epoch** | One pass over all training images. |
| **Seed** | The random number that fixes initialisation and data order. Two runs with different seeds give slightly different models. |
| **Ensemble / bag** | Averaging the predicted probabilities of several models. A *bag* is the average of the same recipe trained with several seeds. |
| **TTA (test-time augmentation)** | Predicting the same image several times in rotated/flipped versions and averaging. **C4** = the 4 rotations by 90°; **D4** = 4 rotations × with/without mirror = 8 views. Galaxies have no "up", so these views are all valid. |
| **Log-polar view** | Re-drawing the image in polar coordinates around the centre (angle on one axis, log of the distance on the other). A rotation of the galaxy becomes a simple sideways shift, and spiral arms become nearly straight slanted lines. |
| **Paired bootstrap** | A statistical check: we resample the validation images (by duplicate group) 2,000 times and see how often model A beats model B. P(Δ > 0) = 0.9 means A wins in 90% of the resamples. |
| **Promotion gate** | Our rule, fixed *before* looking at results, for accepting a change: OOF gain ≥ +0.003 **and** P(Δ > 0) ≥ 0.9 (and usually not negative on any seed). It protects us from chasing noise. |

---

## 1. The task in one paragraph

SPAGHETTI-1 is an (imaginary) telescope. We get 4,328 labelled **256×256 RGB images of galaxies** in 10 classes
named after pasta shapes, and 14,736 unlabelled test images to classify. The score is the weighted F1. Classes are
unbalanced: class 4 (Penne, cigar-shaped) has only 83 training images (1.9%), class 2 (Gnocchi, round and smooth)
744 (17.2%). The rules allow general-purpose pretrained models but forbid external data and astronomy-specific
models. The deliverables are a predictions CSV on Kaggle, a 3-page report and a ZIP of executed notebooks.

| Class | Name | What it looks like |
|---|---|---|
| 0 | Spaghetti alla rinfusa | disturbed / merging galaxy, "a tangled mess" |
| 1 | Gemelli | two galaxies close together |
| 2 | Gnocchi | round and smooth |
| 3 | Ravioli | round-ish, smooth-ish, in between |
| 4 | Penne | smooth, cigar-shaped |
| 5 | Fusilli con la sbarra | spiral with a bar across the middle |
| 6 | Fusilli stretti | tightly wound spiral |
| 7 | Riccioli | loose spiral |
| 8 | Linguine | thin, flat, seen edge-on |
| 9 | Lasagna | edge-on with a bump (bulge) in the middle |

---

## 2. How we organised the work

We had three computers plus free cloud GPUs, and each machine explored a different family of models in parallel:

| Machine | Hardware | Main line of research |
|---|---|---|
| **X58** (server) | GTX 1050 Ti, 4 GB | Custom CNNs from scratch, rotation-invariant designs (Shared-C4), geometry (polar/log-polar analysis); Kaggle CLI submissions |
| **Dell** (laptop) | Intel Arc GPU (XPU) | Transfer learning with pretrained CNNs: EfficientNetV2, then DINOv3 ConvNeXt T/B/L; most final fits |
| **HP** (laptop) | GTX 1050, 4 GB | Foundation models: DINOv2 ViTs (the HP6 model), ensembles, statistics |
| **Kaggle** | 2×T4 GPUs, TPU v5e | Many-seed experiments (kernels k1–k21), the ViT-L member |
| **Colab** | free T4 | A few extra experiment runs |

Each machine kept a research log (`src/RESEARCH_LOG_X58.md`, `_DELL.md`, `_HP.md`) and worked in "waves" of
experiments. On 6 December all research branches were merged into `andre/main`.

We used AI assistants heavily for planning, coding, debugging and reviews (see Section 11), and we wrote every
decision rule down before running the experiment it judged.

---

## 3. Phase 1 (24–25 Nov): detective work on the data

Before training anything we looked at the images, and this turned out to be one of the most valuable parts.

**Grey copies (996 images, 23% of training).** A simple statistic, the brightness of the sky around the galaxy, has
two separate modes. One mode is 996 "grey" images that are **photometric copies of other training images**: the same
galaxy, about twice as bright (gain ≈ 2.04), with extra noise and clipping. They exist only in classes 2, 3, 5 and 6,
and their labels are **systematically swapped** with respect to their clean originals: 2↔3 and 5↔6 in every one of the
735 verified pairs. They look like a deliberate label-noise trap. Only ~2.75% of a test sample looked grey.

**Cartoon overlays (332 images).** Some images have an opaque pasted cartoon (an alien face) covering 13–36% of the
frame, usually over the galaxy centre. We located them with masked template matching (normalised cross-correlation).
None appear in the test set. Occluded pixels cannot be recovered; inpainting is only an approximation.

**Near-duplicates.** Many images are copies of the same galaxy (rotated, rescaled). If a copy lands in training and
another in validation, validation becomes too easy. We therefore linked copies into **safety groups** and always kept a
group inside one fold. Six near-duplicates had *different* labels and were removed.

**Result: the clean population.** 2,979 of 4,328 images are approved for training (notebook
`src/final/00_data_preparation`): we removed 982 grey copies, 332 overlays, 14 doubly flagged, 14 borderline, 1 blank
image and 6 conflicting duplicates.

**First baselines and a lesson.**

| Model | Offline (clean validation fold) | Public LB |
|---|---|---|
| Hand-crafted features (shape, colour, concentration, HOG…) + gradient boosting | 0.620 | 0.5741 |
| Small CNN from scratch, 30 epochs | 0.590 | — |
| Small CNN, 80 epochs, cosine schedule, 3 seeds, D4 TTA | 0.745 | 0.6661 |

The public scores were far below our offline numbers (−0.046 and −0.079). Our validation used only *clean*
images, while the test set evidently contains harder images. This mismatch drove much of what followed: build a
validation protocol we can trust, and find out what is different in the test set.

Findings worth remembering: cleaning the training set did not change the score of the feature model; class
weighting helped the boosting model but hurt the CNN; sky normalisation made the thumbnails worse.

---

## 4. Phase 2 (25–26 Nov): three machines, three model families

| Machine | Model | Dev OOF | Public LB |
|---|---|---|---|
| Dell | EfficientNetV2-S (ImageNet), last stage fine-tuned, 3 seeds, D4 TTA | 0.7185 | 0.7074 |
| X58 | Shared-C4 CNN from scratch (filters shared over 4 rotations, 584k parameters) | 0.7367 | 0.7365 |
| HP | DINOv2 ViT-B/14, last 2 blocks fine-tuned, C4 TTA | 0.7856 | 0.7846 |
| HP + Dell | 70/30 ensemble | 0.7964 | 0.7933 |
| HP + X58 | 4-block DINOv2 + Shared-C4, 50/50 | 0.8095 | 0.8274 |

The new 4-fold development protocol now agreed with the leaderboard to within about 0.01. Two lessons:
**self-supervised foundation models (DINOv2) transfer much better** than ImageNet CNNs or from-scratch CNNs, and
**averaging different model families helps** even when one is clearly weaker.

What did not work here: frozen features with a linear classifier (much weaker than fine-tuning), extra
continuous-rotation augmentation, training on the grey copies with corrected labels (better on grey images, worse on
clean ones), knowledge distillation (below its gate).

---

## 5. Phase 3 (26–28 Nov): the strict protocol, HP6 and the DINOv3 ConvNeXt

**Strict protocol.** An independent review found that some duplicate links had been missed and that fold 0 had
been looked at several times. We rebuilt everything on a **strict split**: improved grouping, fold 0 sealed for good,
folds 1–4 (2,104 images, 2,097 groups) for all decisions. Every number called "strict OOF" below uses it. Final
models are then trained on all 2,979 clean images.

**HP6.** On HP, fine-tuning more of DINOv2's last transformer blocks improved the score step by step: 1 → 2 → 4 → 6
blocks. The 6-block model, trained 20 epochs with C4 TTA, is **HP6**: strict OOF 0.8161, public 0.8250. It remained
our single most important ViT.

**DINOv3 ConvNeXt-T.** Dell found that a ConvNeXt-Tiny pretrained with DINOv3 is far better than EfficientNet
(last two stages fine-tuned: 0.8111 OOF, 0.8198 public). With HP6 at 50/50: OOF 0.8267, public **0.8372**.

Things that failed in this phase (HP waves 7–8, X58 waves 4–6, Dell waves 9–12):

* a second HP6 seed (no gain), a label-smoothing curriculum, stopping at epoch 16;
* frozen DINOv3 ViT-S probes and recurrent heads on frozen features;
* on X58, a small log-polar branch added to the Shared-C4 CNN failed clearly (0.604 vs 0.739 on fold 4), and
  corruption-robust training made class 0 collapse;
* ConvNeXt V2, foreground crops and two-view fusion on Dell.

---

## 6. Phase 4 (29 Nov): full fine-tuning and the colour-channel discovery

**Full fine-tuning (Dell "D2_full").** Training the *whole* ConvNeXt-T, with smaller learning rates for early layers
(2·10⁻⁵ early stages, 5·10⁻⁵ last stage, 10⁻³ head; AdamW, 12 epochs, D4 views), beat partial tuning. Alone 0.8371
public; with HP6 (S-next-3) **0.8413**. Dell also tried LoRA, adapters, progressive unfreezing, EMA and SWA: plain
full fine-tuning won.

**The grey-swap test.** If the test contained grey copies with swapped labels, swapping our predictions on bright-sky
test images should help. It did not: 0.8383 and 0.8312 vs 0.8413. The swap is a *training-set* trap only, so we keep
excluding grey images and never swap.

**The colour-channel discovery (biggest single trick).** About 30% of the test images have their **R, G, B
channels in a different order** (e.g. BGR). A galaxy then has the wrong colours: a red core becomes blue. We built a
small detector (logistic regression on 27 colour statistics) that recognises the channel order; it is trained "for
free" by showing every clean training image in all 6 orders. It is right 96.9% of the time, and 99.0% on the images it
decides to correct. On test it confidently flags **4,522 of 14,736 images**; for those, the models average their
predictions over the likely orders.

| Submission | What changed | Public LB |
|---|---|---|
| S-next-3 | HP6 + full ConvNeXt-T | 0.8413 |
| S-next-6 | + channel correction on the ConvNeXt | 0.8519 |
| S-next-6b | + channel correction on HP6 as well (OOF on permuted copies +0.0185) | 0.8552 |

---

## 7. Phase 5 (30 Nov): seed bags, many failed tweaks, and ConvNeXt-B

**Weight 0.35 and seed bags.** Averaging 5 seeds of the ConvNeXt-T and giving HP6 weight 0.35 (chosen by nested
selection on the folds; it was 0.30–0.35 in every fold) gave **S-next-7**: OOF 0.8367, public 0.8559. This 0.35/0.65
split between a "ViT slot" and a "ConvNeXt slot" stayed fixed until the end.

**A long list of reasonable ideas that did not pass the gate** (each tested with 3 or more seeds):

| Idea | Why we tried it | Outcome |
|---|---|---|
| Label smoothing 0.1 | labels near class boundaries are noisy | worse on every seed |
| Class-weighted loss | class 0 has poor recall | worse, did not even help class 0 |
| Continuous rotations | more rotation invariance | neutral |
| asinh brightness input | astronomers' contrast stretch | worse (the earlier HP single-seed gain was seed noise) |
| Native 256 px (no resize) | an instructor hint about image size | fail |
| Weight decay 0.01, 24 epochs | regularisation / longer training | fail |
| ConvNeXt-Small | bigger backbone | fail with 5 seeds |
| Dark-sky gain augmentation | 12.7% of test images have darker sky | effect ≈ 0.0002, not needed |

An important by-product: two runs that differ only by seed can differ by ±0.005, so **single-seed comparisons are
unreliable**. From here on, every recipe was compared with several paired seeds.

**ConvNeXt-B as a diversity member.** ConvNeXt-B alone was better than T, but what really mattered was that
*mixing* T and B beat mixing T with more T (6 of 6 seeds). Swin-T, CLIP and ViT-S as extra members did not help.
S-next-8a (T bag + B): public **0.8594**.

---

## 8. Phase 6 (1 Dec): ConvNeXt-L and the log-polar idea

**ConvNeXt-L.** Better again, consistently across 8 seeds (formally failing the gate on one seed at exactly 0).
T+B+L in the ConvNeXt slot: OOF 0.8466, public 0.8629 → 0.8646 with more seeds (S-next-9 to 9d).

**Log-polar view (LP).** An independent AI review of our errors showed they concentrate in classes 0, 6 and 7
(disturbed galaxies and tight vs loose spirals). The geometry analysis from X58 had suggested polar coordinates: in a
**log-polar image** the galaxy's rotation becomes a sideways shift and spiral arms become straight slanted lines whose
slope relates to how tightly they wind. The idea had failed on X58's small from-scratch CNN (Phase 3); this time the
view was fed to a strong pretrained network. Feeding the same ConvNeXt-T this view (a 224×224 grid, radius 1.5–128 px on a
log scale) gave:

* alone: +0.013 over the normal ConvNeXt-T, on 6 of 6 seeds;
* errors that differ from the other members (the error-set overlap is 0.46–0.47 with the ViTs vs 0.74 between B and L).

Replacing the plain T with LP in the ConvNeXt slot gave **10c = 0.35·HP6 + 0.65·mean(LP, B, L)**: OOF 0.8499,
public **0.8688**, our best for several days.

**Dead ends of the same day:** an "asymmetry" extra input channel; re-centring the log-polar origin on the galaxy
(worse by ~0.01); a hybrid radius grid; reweighting hard image groups (group DRO); a kNN / label-propagation graph
over train and test; correcting for a shift of class frequencies (there is none); temperature scaling; stacking.

**Pseudo-labelling.** An instructor confirmed that training on our own confident predictions of the test set is
allowed. We tested it honestly (teacher trained without the validation fold, test images labelled when confidence ≥
0.9, compared with a student trained the same number of steps on real data only). It looked positive at first, but with
proper controls the gain was the same as simply adding more seeds: **no new information**, so not used.

**Literature check.** Our dataset resembles Galaxy10-DECaLS, where published per-class F1 for disturbed galaxies is
about 0.54 and for tight/loose spirals about 0.75. Our 0.49 / 0.80 / 0.77 with only ~3k labels is at that level: the
0/6/7 confusions are partly a property of the labels themselves.

---

## 9. Phase 7 (2–5 Dec): last refinements, mostly negative

| Experiment | Result | Public |
|---|---|---|
| **S-next-12**: add a log-polar ConvNeXt-L (LPL) to the ConvNeXt slot | OOF 0.8521 (+0.0023, P 0.87) | **0.8685** |
| S-next-11 / 11b / 11c (LPL replacing L or B) | similar OOF | 0.8652 – 0.8670 |
| DINOv2 ViT-L/14 with the HP6 recipe (6 of 24 blocks) | worse than HP6 | not submitted |
| HP6 at 252 px; HP6 with mirrored views; HP6 seed bag | all below the gate | not submitted |
| HP6 recipe on Kaggle TPU, second ViT-B bag in the ViT slot (13b) | OOF 0.8520 | 0.8698 |
| Full fine-tuning of ViT-B with layer-wise rates and TrivialAugment (TPU) | +0.009 alone, +0.001 in the blend | — |
| "Weight editing": per-model temperature + class bias fitted on OOF (S-next-14) | +0.0015, P 0.80 | 0.8694 |

**Why does the public score plateau around 0.870?** A diagnosis on 5 December (rank 55 of 173 at the time; top
0.8915) found no hidden bug. About 186 of our ~300 OOF errors are made by *every* member: likely ambiguous or noisy
labels. Blurred test images are flagged by the channel detector less often (a small residual hole of ~5% of the test).
Blur, dark sky, class-frequency shift, the grey swap and the 7 test images that copy a training galaxy are not levers.

---

## 10. Phase 8 (6 Dec): final wave and the final choice

The last wave tested new members in the ViT slot of 13b, and new ConvNeXt variants:

| Candidate | Strict OOF vs 13b | Public |
|---|---|---|
| **W6-ViTL14**: second ViT-B bag → DINOv2 ViT-L/14 bag (last 12 of 24 blocks, 3 seeds × 4 fold models, D4 TTA) | +0.0015 (P 0.78) | **0.8700** |
| SigLIP2-B/16 in the same slot | −0.0009 | 0.8700 |
| MaxViT-T in the same slot | −0.0028 | 0.8676 |
| Dense morphology supervision (DMS) replacing LP | +0.0019 / +0.0006 | 0.8691 / 0.8685 |
| LP with an auxiliary loss on classes 0/6/7 | −0.0002 | 0.8693 |

**Final selection (team decision, 6 Dec).** No candidate passed our promotion gate against the others, so we chose
two different, well-founded files:

| Final submission | Recipe | Strict OOF | Public LB |
|---|---|---|---|
| **S-next-12** | 0.35·HP6 + 0.65·mean(LP, B, L, LPL) | 0.8521 | 0.8685 |
| **W6-ViTL14** | 0.35·mean(HP6, ViT-L) + 0.65·mean(LP, B, L) | 0.8535 | 0.8700 |

They agree on 97.8% of test images (329 differ).

---

## 11. The final solution, step by step

1. **Clean the training set** (2,979 images) and build the strict group-safe split.
2. **Train six kinds of members**, each on all 2,979 images, with seed bags:

   | Member | Backbone | Trained part | Input | Seeds | Strict OOF (bag) |
   |---|---|---|---|---|---|
   | HP6 | DINOv2 ViT-B/14 | last 6 of 12 blocks, 20 epochs | 224 px, C4 | 1 | 0.8161 |
   | ViT-L | DINOv2 ViT-L/14 | last 12 of 24 blocks, 20 epochs | 224 px, D4 | 3 × 4 fold models | 0.8229 |
   | LP | DINOv3 ConvNeXt-T | everything, 12 epochs | log-polar | 3 | 0.8382 |
   | B | DINOv3 ConvNeXt-B | everything, 12 epochs | 224 px, D4 | 2 | 0.8339 |
   | L | DINOv3 ConvNeXt-L | everything, 12 epochs | 224 px, D4 | 3 | 0.8408 |
   | LPL | DINOv3 ConvNeXt-L | everything, 12 epochs | log-polar | 3 | 0.8417 |

3. **Predict the test set** with TTA; for the 4,522 channel-permuted images, average over the detected channel orders.
4. **Average probabilities**: 0.35 for the ViT slot, 0.65 for the ConvNeXt slot; take the most probable class.

Common training settings: AdamW with linear warm-up and cosine decay, cross-entropy loss, a fixed number of epochs
(no picking the best epoch on validation), random rotation/flip views.

---

## 12. What we learned (the main messages for the report and the oral)

1. **Look at the data first.** Grey copies with swapped labels, overlays, duplicates and permuted test channels
   explained most of our early surprises. The channel correction alone was worth about +0.014 public.
2. **Validation must resemble the test and must be group-safe.** Clean-only validation was optimistic by 0.05–0.08.
   With the strict protocol, OOF and public agree well: correlation 0.99 over 10 submissions, the public score always
   ~0.015 higher (final models see all 2,979 images instead of ~1,580 per fold model, and are seed-bagged).
3. **Pretrained self-supervised backbones dominate** small from-scratch models on 3k images (0.74 → 0.82+).
4. **Diversity beats size.** Averaging different families (ViT + ConvNeXt, plain + log-polar view) helps more than a
   bigger single network: +0.036 over HP6 alone.
5. **Small differences are noise.** Seeds differ by up to 0.016 on OOF; the public leaderboard has a standard error of
   about 0.004. Among our five best candidates, the OOF and public rankings are unrelated. Hence the predeclared gate
   and multi-seed comparisons.
6. **Most remaining errors are shared** (classes 0, 6, 7), so more ensembling cannot fix them.

Honest caveats (also in the report): a post-hoc analysis shows HP6 adds nothing measurable to S-next-12 on OOF (the
0.35 weight was fixed early and kept); class 0 has F1 ≈ 0.49 with a quarter of it predicted as class 7.

Report figures that show these points: `docs/report/figures/` (built by `src/final/08_report_benchmarks.ipynb`).

---

## 13. The full list of things that did not work

| Area | Idea | Verdict |
|---|---|---|
| Data | sky normalisation, global denoising, inpainting overlays | worse or no effect |
| Data | training on grey copies with corrected labels | better on grey, worse on clean |
| Data | swapping grey labels on test | worse on public (0.8383 / 0.8312 vs 0.8413) |
| Loss | label smoothing, class weights, group DRO, focal-style reweighting | worse or neutral |
| Augmentation | continuous rotation, TrivialAugment on ConvNeXt, gain (dark sky) | neutral |
| Input | asinh stretch, native 256 px, 252/288 px, re-centred log-polar, asymmetry channel | fail |
| Backbones | ConvNeXt-S, ConvNeXt V2, Swin-T, CLIP, ViT-S, SigLIP2, MaxViT, ViT-L with HP6 recipe | no blend gain |
| Training | 24 epochs, weight decay 0.01, checkpoint averaging, LoRA/adapters, progressive unfreezing | fail or no better than full FT |
| Ensembling | geometric/log pooling, stacking, per-class biases, temperature edits, weight re-tuning | noise-level |
| Semi-supervised | hard and soft pseudo-labels, kNN graph with test nodes | no gain beyond more seeds |
| Other | knowledge distillation, recurrent heads, frozen-feature members | below gate |

---

## 14. Reproducibility and where things are

| What | Where |
|---|---|
| Delivery notebooks (all executed, with outputs) | `src/final/00`–`08` (see `src/final/README.md`) |
| Early exploration notebooks | `src/01`–`08` (data, corruption analysis, features, baselines, CNNs) |
| Machine-specific research notebooks | `src/09`–`12` (X58), `src/dell_*`, `src/hp_*` |
| Research logs | `src/RESEARCH_LOG.md`, `_X58.md`, `_DELL.md`, `_HP.md` |
| Submitted CSV files | `src/final/submissions/` |
| Report source and figures | `docs/report/` |
| Benchmarks summary | `docs/academic/REPORT_BENCHMARKS.md` |

Reproduction checks done on 6 December:

* `07_final_ensembles` rebuilds both submitted CSV files **byte for byte** from the member probabilities, and both
  match the files uploaded to Kaggle (traced by timestamp and sha256).
* Each member notebook re-runs the submitted checkpoint and reproduces its test probabilities; HP6 re-training was
  even bit-identical.
* Re-training every member with a new run changes only ~1% of the final labels.

---

## 15. AI and external tools

As required by the template, the report must list them with exact versions (each member confirms their own):

* **Claude Opus 5.5 (Anthropic) via Claude Code**: planning and running experiments on the three machines, code,
  debugging, statistical checks, reproducibility of the delivery notebooks, report drafting.
* **OpenAI Codex with `gpt-6.2-astra`** ("Astra" consultations in the HP log) and **`gpt-6.2-sol`**: independent
  reviews, idea ranking, the offline human-review app.
* **ChatGPT GPT-6.2**: planning and debugging (as recorded in `docs/academic/AI_EXTERNAL_TOOLS.md`).
* Pretrained weights: DINOv2 (Meta), DINOv3 via `timm`, ImageNet EfficientNetV2-S. No external data.

Every member must be able to explain the whole solution at the oral exam; Section 12 is the short version.
