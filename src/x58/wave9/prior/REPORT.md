# X58 Wave 8 — Acquisition-invariant residual C4-equivariant CNN

2026-11-27/28 · X58 (GTX 1050 Ti) · Claude (Opus 5.5). Development only: strict folds 1–4 (2,104 images / 2,097 safety groups), fold 0 locked, no test images, no final fit, no Kaggle. All weights randomly initialised; only competition training data. Wave 7 finals, X1–X4, S1–S3 untouched.

## Dashboard (the six questions)

| # | Question | Answer |
|---|---|---|
| 1 | Can blur-invariant normalisation remove the demonstrated shortcut? | **Only in combination with the new architecture.** N2 is blur-stable (denominator ratio .93 vs .63 at σ0.7), mode-uniform and colour-preserving (class-0 \|Δcolour\| .012 vs .075). Retrained on Shared C4 (B), blur damage stays (σ0.7 +.004 vs A; frozen benefit FAIL), because the network relearns sky texture. On ResGC4 (D), blur and sky damage almost vanish (fold 4: σ0.7 −.015, sky-only −.002 vs clean; folds 1–3: +.060 / +.086 vs A), and mode-B sky-blur confusion disappears. Inference-only N1 on old N0 checkpoints is a partial fix that is not uniformly safe (fold 3, σ1.0: −.154). |
| 2 | Does the new architecture outperform or complement Shared C4? | **Yes, on clean data, on independent folds, with either normaliser; robustness needs N2.** Folds 1–3 vs A: C (ResGC4/N0) clean +.041 [+.024, +.059]; D (ResGC4/N2) +.034 [+.014, +.053]; every fold positive for both. That is well above the ~.012 same-recipe noise floor (archived second Shared C4 realisation .729 on folds 1–3). C stays blur/texture-fragile (pooled σ0.7 .661 vs D .724; fold 4 sky-only −.138). Errors are not *less* correlated with HP6 (C .502, D .463 vs A .431): the ensemble benefit comes from higher accuracy and better class-0 ranking, not from decorrelation. Both arms failed the frozen fold-4 screen on class-0 decisions; that failure did not replicate on folds 1–3. |
| 3 | Do improved features preserve class-0 recognition? | **Ranking yes, standalone decisions inconsistent; preserved in the ensemble.** Fold 4: D AUROC/AP 0v7 .865/.761 vs .820/.686, but class-0 recall −.086 (3 of 35 images) → frozen screen FAIL. Independent folds 1–3: class-0 F1 +.023 [−.075, +.118], recall +.020. HP6 blend class-0 F1 is higher with D on fold 4 (.429 vs .377) and pooled 4-fold (.439 vs .416). |
| 4 | Is the late-training decision-boundary drift reproduced in the original control? | **No.** Frozen criterion false in all 4 folds of Shared C4/N0. True class-0 0→7 switches between epochs 40 and 80: 0/1/1/0. Class-0 recall at 80 ≥ recall at 40 in every fold. No arm (B/C/D) drifts either; ResGC4 learns class 0 late and monotonically. Wave 7's collapse is specific to permutation training. |
| 5 | Does the combination help the HP6 ensemble? | **Yes, modestly, under a post-screen addendum (H_D PASS).** Folds 1–3: HP6 + D .8203 vs HP6 + A .8131, +.0072 [−.0008, +.0155], class-0/macro safeguards pass. Pooled 4-fold: .8284 vs reference 0.824357, +.0040 (meets the +.003 target). Caveats: vs the stronger archived Shared C4 realisation the gain is only +.0025 on folds 1–3; one seed; fold 4 failed the frozen screen. No 3-member blend beat 0.825146 + .003. H_div (also post-screen) **PASS**: HP6 50 / A 25 / C 25 beats HP6 + A by +.0043 and the matched two-Shared-C4 blend by +.0021; HP6 + C equal blend .8237 (+.0105 [+.0030, +.0189]) on folds 1–3. The ensemble gain comes from the ResGC4 architecture, not just from adding a second CNN. |
| 6 | Which experiment is worth full confirmation? | **D = ResGC4 + N2** (anti-aliased residual C4 G-CNN + low-frequency noise normalisation): the only arm that is both more accurate and blur/sky-robust. Proposed: ≥3 seeds on strict folds 1–4 for D, C (matched clean comparator) and ≥2 Shared C4/N0 realisations, under the same frozen gates plus a robustness gate; then the fixed equal HP6 blend vs 0.824357. Only after that, a team decision on a final fit. Drop: N2 on Shared C4 (no benefit), inference-only N1/N2 swaps (unsafe or incompatible), background-consistency training (D already removes the texture pathway). Still open: the anti-aliasing ablation (E′; not reached within budget). |

## 0. Provenance and integrity

- **Instructor logbook** (read live via Drive, 2026-11-27 ~22:00 UTC). Latest entry is 27/11 "Validation Split"; the 28/11 entry is a placeholder with no content. Nothing new restricts this work.
- **Deep Research report on Dell** (`deep-research-report.md`). It ranks an E(2)/C4-equivariant CNN as the "physically principled" from-scratch branch. It recommends astronomy-pretrained models only if the rules permit them; the rules forbid them, so none were used.
- **Strict protocol** (Wave 5 `common.strict/members`, unchanged):
  - The manifest hash is checked against the Wave 4 audit.
  - Training and evaluation safety groups are disjoint for every fold.
  - HP6 strict seed-42 OOF is loaded through the Wave 6 verified loader. It reproduces the references exactly: HP6 + X58 original 0.824357; 60/20/20 0.825146.
- **Recipe.** The Wave 4 `train_strict` loop is replicated in `src/fit.py`: seed 43, AdamW 2e-3 / 1e-4, 3-epoch warm-up + cosine, 80 epochs, batch 64 / micro 16, label smoothing 0.1, dihedral + roll(8) geometry, FP32, fixed epoch-80 checkpoint. Snapshots at 20/40/60/80, plus a dense per-epoch class-0/7 trajectory.
- **Reproduction check, frozen rule.** The Shared C4 / N0 fold-4 rerun scored **0.7274** against the archived **0.7390**: Δ −0.0116, argmax agreement 0.92. Epoch-1 losses agree to 1e-4, so the gap comes from non-deterministic CUDA kernels compounding over 2,000 updates, not from a code difference.
  - By the frozen rule, archived controls were **not** reused for folds 1–3; A was retrained.
  - **Consequence for every comparison below:** two same-recipe runs differ by ~0.012 weighted F1 and disagree on 8% of fold-4 images. Single-fold arm differences of that size are run-to-run noise.

## 1. Stage A — blur-invariant normalisation (CPU, label-free, 2,104 dev images)

**Normalisers** (per-channel sky = border-ring median; then asinh(·/3) and a 2×2 box):

- **N0:** original ring-MAD noise.
- **N1:** N0 σ·√k̂, where log k̂ = HGB(ρ1, ρ2, channel) comes from the imgform deployable fix. It is calibrated on the *training folds only* of each fold (R² 0.939–0.941).
- **N2 (new):** white-equivalent **low-frequency** noise = 8 × MAD-σ of differences between adjacent 8×8 block means in the same ring. Differences cancel smooth sky gradients, and a blur of σ ≤ 1 px barely changes noise power at scales of 8 px or more.
- **N3:** per-channel intensity-quantile scaling. Rejected *a priori*, because it equalises the channel peaks and so erases genuine galaxy colour.

**Denominator stability:** σ_blurred / σ_clean, median over images × channels.

| | σ 0.5 | σ 0.7 | σ 1.0 | σ 1.5 | sky-only 0.7 | galaxy-only 0.7 | noise 8 | median \|log\| at 0.7 |
|---|---|---|---|---|---|---|---|---|
| N0 | 0.786 | **0.625** | 0.500 | 0.333 | 0.625 | 1.000 | 1.111 | 0.470 |
| N1 | 0.955 | 0.976 | 0.945 | 0.973 | 0.987 | 1.000 | 1.167 | 0.066 |
| N2 | 0.965 | 0.930 | 0.885 | 0.809 | 0.931 | 1.000 | 1.046 | 0.072 |

**What blur 0.7 does to the galaxy in normalised space:**

| | Outskirt (faint-annulus) inflation, all / class 0 | Core inflation | Colour shift R−B, all / class 0 | \|colour shift\| class 0 | Inter-channel distortion | Sky texture amplitude |
|---|---|---|---|---|---|---|
| N0 | **1.43 / 1.45** | 1.23 | −0.048 / −0.066 | 0.075 | 0.121 | 1.19 (blurred sky *amplified*) |
| N1 | 1.03 / 1.04 | 1.01 | −0.016 / −0.018 (mode A −0.108) | 0.039 | 0.150 | 0.76 |
| N2 | 1.07 / 1.07 | 1.04 | **−0.003 / −0.005** | **0.012** | **0.063** | 0.79 |

**Acquisition-mode dependence** (σ 0.7 ratio by mode A/B/C):

- N0: 0.56 / 0.58 / 0.67.
- N1: 0.88 / 0.96 / 1.02. Its texture model over-corrects mode C and under-corrects mode A.
- N2: 0.94 / 0.93 / 0.93, i.e. uniform across modes.

On clean images, N2 denominators are ×1.67 larger than N0 (A 1.53, B 1.57, C 1.87: correlated-noise modes carry more low-frequency noise power). The colour-index correlation between N0 and N2 is 0.91. No floor hits and no non-finite values occurred.

**Frozen selection rule:** N2 *and* N1 both meet criterion (a), median |log| ≤ 1/3 of N0's 0.47; both have 0 floor hits. **N2 was selected** for retraining, as pre-specified: N1 equals N0 on clean training images, so a matched N1 retrain would almost duplicate the control. Galleries: `metrics/normdiag/gallery_class0.png`; per image: `per_image.csv`.

**Inference-only compatibility screen** (archived Wave 4 N0 checkpoints, own OOF fold). This is *not* matched retraining.

| fold | N0 clean / σ0.7 / σ1.0 / sky0.7 | N1 clean / σ0.7 / σ1.0 / sky0.7 | N2 (mismatched) clean |
|---|---|---|---|
| 1 | .719 / .651 / .539 / .649 | .721 / .695 / .589 / .705 | .460 |
| 2 | .730 / .603 / .409 / .617 | .724 / .706 / .637 / .708 | .491 |
| 3 | .736 / .660 / .608 / .658 | .732 / **.650 / .454** / .643 | .196 |
| 4 | .739 / .700 / .496 / .702 | (rerun A: .722 / .710 / .692 / .717) | .546 |

- N1 is a cheap partial fix (clean −0.003 to −0.006), but it is **not uniformly safe**: fold 3 loses −0.154 at σ 1.0.
- N2 is not checkpoint-compatible (scale shift), so it requires retraining.

## 2. Stage B — architecture

**Why earlier true group convolutions looked uncompetitive.**

Wave 1 C4CNN (420k parameters) scored 0.705 at epoch 80, against 0.716 for the matched CNN and 0.737 for Shared C4. Four reasons make that weak evidence:

1. It was a non-strict fold, a single seed, and the run-to-run noise floor we now know is ~0.012.
2. It was a plain 9-layer stack with no residual paths.
3. Its widths (12, 24, 48, 64) gave about half of Shared C4's stage-1 compute.
4. It used ordinary max pooling.

None of this contraindicated a residual design.

**ResGC4** (`src/gcnn.py`, 602,074 parameters vs Shared C4's 584,170):

- **Reused unchanged from `symmetry.py`:** `LiftC4`, `GroupConvC4`, `GroupBN`.
- **New modules:**
  - `GroupConv1x1C4` projection skips;
  - `ResGC4Block`, two 3×3 group convs with orientation-shared BN and post-activation residual;
  - `EquivariantDown`.
- **Layout:** four stages at widths 16/32/64/64 per orientation, which is half of Shared C4's widths. That matches its parameter count at ~1.2× its MACs. Then orientation + spatial mean pooling and a 10-way linear head.
- **Anti-aliased downsampling** (written independently from the description in Zhang 2019): max 3×3 stride 1, then a fixed [1,3,3,1]⊗[1,3,3,1]/64 blur at stride 2, pad 1. The even 4-tap kernel samples at 2o+½, so quarter turns map the sampling lattice to itself.
- **References:** Cohen & Welling 2016 (group convolutions); Weiler & Cesa 2019 (the C4 regular representation only); Zhang 2019. No code copied. Reflections are not built in.

**Qualification** (`qualification/equivariance.json`):

| Check | Result |
|---|---|
| FP64 feature equivariance, every module and the full network | ≤ 1e-15 |
| Output invariance | 5.6e-17 |
| FP32 probability invariance | 1.5e-8 |
| GPU probability invariance | 1.8e-7 |
| Negative control: 3-tap stride-2 blur | breaks equivariance (1.53) |
| 1×1 group conv vs centre-tap 3×3 | equal |
| Gradients | all finite and non-zero |
| Checkpoint round trip; repeat inference | Δ = 0 |
| Reflection (reported, not claimed) | 2.4e-3 |
| GPU throughput / peak memory | 71.6 train img/s and 1,078 MiB, vs Shared C4 79.3 img/s and 1,224 MiB |

## 3. Stage C — factorial screen (fold 4, 525 images, 35 class 0; frozen gates)

| Arm | Clean wF1 [95% CI] | Macro | Class-0 F1 / recall / #pred | AUROC / AP 0v7 | σ0.7 | σ1.0 | σ1.5 | Sky-only 0.7 | Galaxy-only 0.7 | Mixed | Perm mean | Grayscale | NLL / ECE / Brier | HP6 + arm (0.5/0.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A Shared C4 / N0 | .7274 [.686, .766] | .7113 | .340 / .257 / 18 | .820 / .686 | .687 | .570 | .369 | .696 | .724 | .537 | .570 | .581 | .780 / .059 / .368 | .8420 |
| B Shared C4 / N2 | .7382 | .7102 | .275 / .200 / 16 | .846 / .671 | .692 | .555 | .318 | .710 | .737 | .565 | .587 | .668 | .750 / .069 / .349 | .8452 |
| C ResGC4 / N0 | .7458 | .7190 | .264 / .200 / 18 | .839 / .649 | **.615** | .449 | .285 | **.608** | .758 | .562 | .578 | **.273** | .753 / .084 / .347 | .8412 |
| **D ResGC4 / N2** | **.7512** [.709, .789] | **.7302** | .255 / .171 / 12 | **.865 / .761** | **.736** | **.695** | **.577** | **.749** | .757 | **.601** | .601 | .568 | **.731** / .100 / **.339** | **.8517** |
| A + N1 (inference only) | .7222 | .6995 | .353 / .257 | .820 / .694 | .710 | .692 | — | .717 | — | .606 | — | — | .787 / .061 | .8401 |
| C + N1 (inference only) | .7397 | .7129 | .255 / .200 | .829 / .634 | .714 | .509 | — | .712 | — | .561 | — | — | .757 / .080 | .8418 |
| archived Shared C4 / N0 (2nd realisation) | .7390 | .7124 | .314 / .229 | .853 / .718 | .700 | .496 | .352 | .702 | .740 | .579 | .603 | — | .746 / .061 | .8426 |

**Frozen gate vs A.** Safety: clean ≥ −.005, macro ≥ −.01, class-0 F1 and recall ≥ −.05, other classes ≥ −.12, NLL ≤ +.08, ECE ≤ +.035, HP6 blend ≥ −.005. Benefit: B/D need σ0.7 ≥ +.02 and sky ≥ +.01; C needs clean ≥ 0 or HP6 blend ≥ +.002.

| Arm | Verdict | Failed checks | Δ clean [CI] | Δ σ0.7 [CI] | Δ class-0 F1 [CI] | Δ HP6 blend [CI] |
|---|---|---|---|---|---|---|
| B | **FAIL** | class-0 F1 (−.065), class-0 recall (−.057), blur benefit (+.004 < .02) | +.011 [−.018, +.040] | +.004 [−.032, +.042] | −.065 [−.200, +.062] | +.003 [−.005, +.012] |
| C | **FAIL** | class-0 F1 (−.075), class-0 recall (−.057) | +.018 [−.009, +.046] | −.072 [−.114, −.035] | −.075 [−.207, +.053] | −.001 [−.008, +.007] |
| D | **FAIL** | class-0 F1 (−.084), class-0 recall (−.086: 9→6 of 35), ECE (+.041) | +.024 [−.006, +.054] | +.048 [+.008, +.086] | −.084 [−.235, +.066] | **+.0097 [−.001, +.022]** |

As frozen, there was **no confirmation** of B, C or D. Gates were not altered.

**Reading the factorial (fold 4, one seed; differences below ~.012 are within same-recipe noise):**

- **Normalisation alone (B − A) does not remove the blur shortcut once the network is retrained.**
  - B's clean→σ0.7 loss is −.046, against A's −.040.
  - The 58% "normalisation pathway" measured at inference on N0 models does not carry over to a retrained model.
  - With the gain-inflation route closed, Shared C4 reads acquisition texture instead: its sky-only loss is −.029.
- **Architecture alone (C − A) raises clean F1 but makes the model *more* texture/colour-dependent.**
  - σ0.7 −.131 vs clean; sky-only −.138 while galaxy-only blur is +.012; grayscale .27.
  - Inference-time N1 repairs most of the σ0.7 damage (.615 → .714). C's fragility therefore runs through the noise denominator.
- **Combination (D) shows a strong interaction.**
  - σ0.7 −.015, sky-only −.002, galaxy-only +.005; σ1.0 .695 vs .570; σ1.5 .577 vs .369; mixed +.064.
  - By acquisition mode, sky-blur accuracy for mode B is .781 → .771 and mode C .754 → .754. For A it is .752 → .703 and .719 → .724.
  - So the mode-B → C texture confusion found in the image-formation study is essentially gone in D (`metrics/accuracy_by_mode_fold4.json`).
- **Class 0.** D ranks class 0 vs 7 best (AUROC .865, AP .761 vs A's .820 / .686). Yet it predicts class 0 less often: 12 predictions vs 18, at the same precision of .50.
  - In the HP6 blend this flips: **HP6 + D class-0 F1 .429 (recall .343) vs HP6 + A .377 (.286)**; macro .839 vs .828.
- **Complementarity with HP6.**
  - Error correlation with HP6: A .428, B .437, C .458, D .495. D is *more* correlated, yet the blend is better because D is more accurate and its class-0 probabilities carry ranking information that HP6 can use. The double-fault rate is unchanged (.116 vs .112).
  - Agreement with A: D .848. For comparison, the two same-recipe A realisations agree at .920.

**Late-decision drift (frozen criterion; snapshots 20/40/60/80 plus dense per-epoch history):**

| Arm | Class-0 recall at 40 → 80 | True class 0 predicted 0 at 40 → 7 at 80 | log(p0/p7) at 40 → 80 | AUROC at 40 → 80 | Drift reproduced? |
|---|---|---|---|---|---|
| A | .200 → .257 | 0 | +.044 → −.127 | .820 → .820 | **no** |
| B | .171 → .200 | 3 | +.428 → −.197 | .802 → .846 | no (recall rose) |
| C | .057 → .200 | 0 (4 moved 7 → 0) | −.448 → −.091 | .802 → .839 | no |
| D | .029 → .171 | 0 (3 moved 7 → 0) | −.299 → −.057 | .782 → .865 | no |

The original control does **not** show the Wave 7 epoch-40 peak followed by collapse. The dense history shows class-0 recall fluctuating between .11 and .26 after epoch 40 (each image counts .029). Wave 7's drift (.314 → .114) is therefore specific to permutation training. The ResGC4 arms learn class 0 *late*: recall rises monotonically and the margin improves through epoch 80. That argues against early checkpoints for them.

**Post-hoc (fold 4, exploratory, `metrics/posthoc_fold4_blend_diversity.json`).** A second Shared C4 realisation does not help a three-member blend: HP6 50 / A 25 / archived 25 = .8381. ResGC4 members do: HP6 50 / A 25 / D 25 = .8504; HP6 50 / C 25 / D 25 = .8515. This motivated the addenda. Caution: the two-Shared-C4 control is itself unusually low (below HP6 + A), which flatters the contrasts.

## 4. Addenda after the screen (pre-registered before any fold 1–3 result)

Both addenda were frozen after the fold-4 screen and **before any fold 1–3 training of A-rerun, C or D**. Hashes are in `configs/protocol.sha256`. Neither re-tests or overrides a screen verdict.

| Addendum | Frozen (UTC) | Hypothesis |
|---|---|---|
| `configs/protocol_addendum2_HD.json` | 00:34 | H_D: D improves the fixed equal HP6 blend on independent folds 1–3 |
| `configs/protocol_addendum_Hdiv.json` | 23:57 | H_div: ResGC4/N0 adds architecture-specific diversity in a 3-member blend |

- **GPU order after the screen:** A-rerun folds 1–3 → D folds 1–3 → C folds 1–3.
- **Ablation:** the optional ResGC4-max ablation was moved to the N2 context (E′). The original N0 version was killed after 4 uninformative epochs and kept as `runs/ABORTED_*`.

### 4.1 H_D, D = ResGC4/N2, folds 1–3 (1,579 images): **PASS**

Gate: primary Δ ≥ +.003, blend class-0 F1 drop ≤ .03, macro drop ≤ .005, no fold below −.01.

| Folds 1–3 pooled | wF1 [95% CI] | Macro | Class-0 F1 |
|---|---|---|---|
| HP6 alone | .8099 | | |
| HP6 + A (rerun) | .8131 | | |
| HP6 + archived Shared C4 (2nd realisation) | .8178 | | |
| **HP6 + D** | **.8203** | ✓ | ✓ |
| HP6 50 / A 25 / D 25 | .8198 | | |
| HP6 60 / D 20 / mild 20 | .8210 | | |
| HP6 60 / A 20 / mild 20 | .8196 | | |

- **Primary:** HP6 + D − HP6 + A = **+.0072 [−.0008, +.0155]**.
- **Per fold:** −.0002 / +.0048 / +.0176. The fold guard passes.
- **Versus the stronger Shared C4 realisation:** HP6 + D − HP6 + archived = +.0025. The gain over Shared C4 in the blend is therefore of the same order as Shared C4's own run-to-run spread in blend space (A vs archived: .0047).

**Standalone D vs A, folds 1–3.** This is descriptive, because D failed the screen. All original safety checks pass on independent data.

| Measure | A | D | Δ [95% CI] |
|---|---|---|---|
| Clean wF1 | .7293 | .7633 | **+.034 [+.014, +.053]**; per fold +.049 / +.035 / +.020 |
| Macro | | | +.048 |
| Class-0 F1 | .246 | .270 | +.023 [−.075, +.118] |
| Class-0 recall | | | +.020 |
| σ0.7 | .659 | .719 | +.060 [+.038, +.081] |
| Sky-only 0.7 | .660 | .745 | +.086 [+.064, +.108] |
| Mixed | .584 | .621 | +.037 [+.013, +.059] |
| Permutation mean | .562 | .625 | |
| Grayscale | **.618** | .532 | D is lower (more colour-reliant) |
| NLL | .797 | .718 | |
| ECE | .057 | .054 | |
| Brier | .373 | .331 | |

- **Per class:** largest gains on class 4 (.465 → .638, support 30), 9 (.823 → .901), 8 (.794 → .857), 6, 7, 1 and 0. Small loss on class 2 (−.013).
- **Late drift:** none in any fold. Class-0 recall rises 40 → 80 in all four folds (e.g. .029 → .176).

**Pooled folds 1–4 (descriptive; fold 4 was hypothesis-generating):**

| Blend | wF1 | Class-0 F1 | Macro |
|---|---|---|---|
| HP6 + D | **.8284** | .439 | .816 |
| HP6 + A rerun | .8208 | .416 | .804 |
| HP6 + archived Shared C4 | .8244 | | |

- HP6 + D − HP6 + A rerun: CI [+.0011, +.0144].
- HP6 + archived Shared C4 = **.8244** is the 0.824357 reference. Against it, HP6 + D is **+.0040**, which meets the +.003 practical target together with the class-0/macro safeguards.
- No fixed 3-member blend beat the 0.825146 + .003 bar: the best was HP6 50 / A 25 / D 25 = .8278.

### 4.2 H_div, C = ResGC4/N0 as an additional member, folds 1–3: **PASS**

| Folds 1–3 | wF1 | Δ vs reference [CI] |
|---|---|---|
| HP6 50 / A 25 / C 25 (primary) | .8175 | vs HP6 + A .8131: **+.0043** [−.0012, +.0103]; vs matched HP6 50 / A 25 / archived 25 (.8154): **+.0021** [−.0035, +.0081] |
| HP6 + C (descriptive) | **.8237** | vs HP6 + A: **+.0105 [+.0030, +.0189]** |

- **Fold deltas:** +.0025 / +.0014 / +.0090.
- **Safeguards:** macro .8016 vs .7950; class-0 F1 .425 vs .428.

**Standalone C vs A on independent folds 1–3** (descriptive):

- Clean **.7702 vs .7293, +.041 [+.024, +.059]**; every fold positive (+.051 / +.029 / +.044).
- Macro +.064; class-0 F1 +.033; class-0 recall +.031; NLL −.070; ECE +.012.
- **But C does not make the CNN robust:** σ0.7 .673 (+.014 vs A), sky-only .680 (+.021), pooled 4-fold σ0.7 .661 vs A .667 vs D .724. Its fold-4 screen failure on class-0 decisions did not replicate.
- **Inference-only N1 repairs most of C's blur damage:** pooled 4-fold C + N1 σ0.7 .721, sky .728, clean .761. That approaches D, but N1 was shown unsafe for Shared C4 on fold 3.
- **Drift:** none in any fold.

**What the 2×2 now says (independent folds 1–3; one seed per arm):**

- The **architecture (ResGC4)** carries the clean-accuracy and HP6-ensemble gain: C +.041 / HP6 + C +.0105; D +.034 / HP6 + D +.0072. Pooled 4-fold, HP6 + C .8283 and HP6 + D .8284 are tied.
- The **N2 normaliser** carries the robustness, and only on ResGC4: D vs C on folds 1–3 is σ0.7 +.046 and sky-only +.065, at a clean cost of −.007.
- Since about 24% of non-grey test images show a blur-like texture signature (imgform k̂ > 1.6), **D is the deployable candidate**. C is the matched clean-only comparator.

## 5. Stage D (background consistency)

**Not run.** The frozen trigger required B to pass the screen; it failed. Moreover, the factorial shows that the 42% texture pathway is already removed by the D architecture–normaliser combination: mode-B sky-blur accuracy fell .781 → .771, against A's .752 → .703.

## 6. Compute and resources

| | Shared C4 (584,170 params) | ResGC4 (602,074 params) |
|---|---|---|
| Training time per 80-epoch strict fold | 30.0–30.6 min (20.5–20.9 s/epoch) | 33.4–33.7 min (22.7–23.0 s/epoch), ≈ +11% |
| Peak allocated GPU memory | 1,227 MiB | 1,077 MiB |
| Peak GPU temperature | ≤ 53 °C | ≤ 53 °C |

- **Runs:** 13 training runs (A ×4, B ×1, C ×4, D ×4), about 7.0 GPU-hours of training. The ablation was aborted after 4 epochs. This was one GPU job at a time, with the thermal pause at > 80 °C never triggered.
- **Budget:** from 22:00 to about 05:45 UTC, inside the 8 h budget. No new training started after 05:15.
- **CPU work:**
  - Stage A diagnostics: 12 min on 4 threads (plus one 13-min run lost to a pandas `.mode` attribute bug, fixed and rerun).
  - Benchmark rendering: about 25 min.
  - Minimum host memory available during training: 7.3 GiB.
- **Disk:** 19 GiB, mostly the regenerable render cache (`cache/`, excluded from `SHA256SUMS` and from transfer).
- **Operational incidents, all fixed before affecting results:**
  - Module-name shadowing of `fit`/`analyze` by older wave directories on `sys.path`, fixed with explicit file imports; the benchmark step was retried.
  - The main chain was stopped deliberately after the screen to run the frozen addenda.
- Details: `reports/compute.json`, per-epoch `resource` fields in every `runs/*/history.json`.

## 7. Limitations

- One training seed per arm. Fold-level paired bootstrap intervals are conditional on the fitted models.
- Same-recipe nondeterminism is ~0.012 weighted F1 on fold 4.
- Fold 4 has 35 class-0 images, so one image equals 0.029 of recall.
- HP6 corrupted probabilities are not available on X58. All ensemble results are therefore clean only, and no mismatched clean/corrupted members are mixed.
- The acquisition-mode labels are inferred from noise texture (imgform), not from metadata.
- The anti-aliasing ablation (E′ = resgc4_max/N2) was **not run**: it was skipped by the frozen 05:15 UTC no-new-training cutoff. The contribution of the blur-pool versus ordinary max pooling is therefore untested.
- Addenda were defined after observing fold 4, though before any fold 1–3 data. They are labelled as such and never override a screen verdict.

## 8. Artifacts

- `configs/`: protocol, addenda, hashes.
- `src/`: `gcnn`, `w8_common`, `fit`, `bench`, `analyze`, `normdiag`, `hd`, `hdiv`, `posthoc`, `tables`, `test_gcnn`, `repro`.
- `runs/`: per run configuration, memberships, `last.pt` + epoch 20/40/60, history, `ordinary.csv` OOF, metadata.
- `metrics/`: per run × condition probability CSVs and JSONs, snapshot predictions, `normdiag/`, `screen_fold4/`, `confirmation_*`, `addendum*.json`, `reproduction_check.json`.
- `reports/`: `tables.md`, `compute.json`.
- `reproduce.md`, `SHA256SUMS`, `status.json`, `results.json`.
