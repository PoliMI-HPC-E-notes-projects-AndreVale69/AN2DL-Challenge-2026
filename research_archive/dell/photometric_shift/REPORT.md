# Photometric domain shift and morphology-preserving augmentation — research report

Al Dente Layers · AN2DL 2026 galaxy challenge · host `andre-dell` (Intel XPU, PyTorch 2.14.1+xpu) · 2026-11-26

All artifacts are in `outputs/runs/dell/photometric_shift/`, which is git-ignored. Nothing was committed, pushed or submitted. No dataset, checkpoint, notebook or shared config outside this directory was modified. Fold 0 and the test labels were never used. The test images were only described, never used to fit anything (§3).

---

## 1. Executive summary

- **The shift is real and large.** A classifier separates clean training images from test images with AUC 0.966 [0.962, 0.970]. A train-vs-train null gives 0.482. Almost all of the signal sits in the sky-noise statistics (AUC 0.955), not in galaxy structure (0.557).
- **The teammate's "~57 %" is reproduced, and it has a more precise meaning.** We built detectors calibrated on training data, each set to a 1 % false-positive rate on train. At that setting, the union of *channel-permutation*, *saturation* and *intensity (gamma-like)* detections flags **57.5 %** of the test set, against 5.3 % of the train null (55.1 % after null correction). Adding a separate *blur* family brings the total to 72.8 % (6.2 % null). Simple mean-RGB definitions reach only 4–24 %.
- **The most plausible explanation is synthetic photometric corruption of the test archive**, not natural variation and not a change in class mix:
  - About 32 % of test images have their RGB channels permuted. All five non-identity permutations appear in roughly equal numbers (6–8 % each). This is visible in the sky-noise colour ellipse and in the "G-channel-in-the-middle" check.
  - About 30 % have a gamma-like tone change: peaks are preserved while the noise/sky ratio shifts as gamma predicts.
  - About 24 % are blurred with σ ≈ 0.7–0.8 px, beyond the training range.
  - The class mix predicted for test is close to train, and predicted class is unrelated to corruption (Cramér's V 0.015).
- **It is harmful, but much less so for our strongest models.**
  - The projected first-order loss on test is about −0.06 wF1 for the Dell CNN, −0.024 for the HP DINOv2 and −0.13 for the X58 from-scratch CNN.
  - The HP70/Dell30 ensemble loses about −0.026.
  - Channel permutation causes the largest share of the damage.
- **Morphology-preserving augmentation fixes most of it, at no measurable clean cost.**
  - Channel permutation is exactly morphology-preserving: Δ = 0 on all morphology features.
  - In matched training (EfficientNetV2-S, identical budget), permutation augmentation improves mixture_A (a fixed mix of tone, blur and permutation corruptions, §7) by **+0.057 to +0.094 wF1** on 3 seeds × fold 4, and by **+0.043** on fold 3. All 95 % CIs exclude 0.
  - Mean wF1 on the permuted benchmarks rises from about 0.60 to about 0.72.
  - Clean wF1 changes by +0.009 on average (CIs include 0).
  - An inference-time permutation canonicaliser, calibrated on training data only, recovers a similar amount from the *existing* models without retraining.
- **The strongest evidence supports permutation augmentation** (or canonicalisation). Tone and blur augmentation each fix only their own corruption. "Full" (tone + blur + perm) is no better than perm alone on robustness and has a lower worst-class F1. Blur + perm matches perm and adds blur robustness, but has a lower worst-class F1 (§11).
- **Recommendation:** adopt permutation augmentation in the final training recipes. It is cheap, clearly inside the rules and well supported. Deploying the canonicaliser at inference time needs a team decision on the rules first. Do not invest further in tone, blur or "physical" augmentation without new evidence.

## 2. Prior work review

### Internal (read-only)

- **`src/RESEARCH_LOG.md` and the consolidation worktree logs (`RESEARCH_LOG_DELL/HP/X58`):** these list the current recipes. Only geometric D4/C4 augmentation was used, and colour jitter appeared only as an untested idea. No log measured the train/test photometric difference.
- **`deep-research-report.md`:** it suggests "colour/photometric jitter" generically, with no measurements behind it.
- **Notebooks 01/04 (photometric sections):** they report per-channel histograms and the teammate's "57 % different colour characteristics". The definition behind that number was not documented.
- **`outputs/runs/dell/wave4/research_consolidation.md` and the wave7 protocol:** they define the DELL-W7-003-control recipe that Stage D copies.

### External literature (cited from memory, primary sources)

- **Shortcut learning and texture/colour bias:** Geirhos et al., 2020, *Nature MI*; Geirhos et al., 2019, ICLR.
- **Corruption robustness benchmarks:** Hendrycks & Dietterich, 2019, ICLR (ImageNet-C). Our Stage B follows that design.
- **Augmentation policies:** AugMix (Hendrycks et al., 2020, ICLR) and RandAugment (Cubuk et al., 2020, CVPR W). Their lesson is that broad, mixed augmentation can trade clean accuracy for robustness, and our "full" arm reproduces that trade-off on worst-class F1.
- **Galaxy-morphology CNNs:** Dieleman et al., 2015, MNRAS (rotation-invariant galaxy CNNs, the basis for our D4/C4 TTA); Walmsley et al., 2022, MNRAS (Galaxy Zoo DECaLS). These are consulted for methods only; no astronomy-pretrained weights were used.
- **RGB composite construction:** Lupton et al., 2004, PASP (asinh stretch). This explains why "gamma-like" tone changes look like a different display stretch.
- **Detecting dataset shift:** Rabanser et al., 2019, NeurIPS ("Failing loudly"); Lopez-Paz & Oquab, 2017, ICLR (classifier two-sample tests). Our domain-classifier AUC is exactly such a test.
- **Estimating the corrupted fraction:** Blanchard et al., 2010, and Scott, 2015 (mixture-proportion estimation). This motivates the null-corrected prevalence.
- **Domain adaptation and test-time adaptation:** DANN (Ganin et al., 2016, JMLR); TENT (Wang et al., 2021, ICLR); BN statistics adaptation (Schneider et al., 2020, NeurIPS). These are *transductive* methods, flagged and **not** performed (§3).

## 3. Rules assessment

### Sources checked

- `CHALLENGE.md`.
- The Kaggle Rules and Data pages, read via the Kaggle API (`competition_list_pages('an2dl2627')`).
- The instructor logbook, read via Drive. The most recent entry is the 26/11 advice "Look at Your Data". It contains no clarification on how test images may be used.

### What the rules say

- External data is prohibited.
- General-purpose pretrained models are allowed; space- or astronomy-specific models are prohibited.
- Hand labelling or human prediction of test records is prohibited.
- The Data page explicitly warns that the train archive and the new observations may differ.

### Classification of activities

| activity | status here |
|---|---|
| Descriptive analysis of the test images (no labels, no fitting) | **Done.** Used only to measure and interpret the shift (Stage A, projection in §7). |
| Training-only augmentation with ranges fixed a priori | **Done** (Stage D). Ranges were set before looking at the results and were not fitted to test statistics. |
| Inference-time per-image preprocessing (canonicaliser) calibrated on train only | **Evaluated on development data only.** It is not test-fitted: each image is processed independently by a rule calibrated on train. Deploying it on test is plausibly allowed, but it needs a **team decision**. |
| Augmentation fitted to test statistics (e.g. matching test prevalences) | **Not done.** The rules do not clearly allow it. |
| UDA, pseudo-labelling, TENT/BN adaptation on test | **Not done.** These are transductive, and the rules are silent on them. |
| Test labels, leaderboard probing, external galaxy identification | **Never done.** |

## 4. The 57 % investigation

### Definitions tried (results in `results/stageA_summary.json`)

**Naive definitions:** mean-RGB distance, hue or saturation outliers. These flag **4–24 %** of test, far from 57 %.

**Detectors calibrated on training data.** Each detector's threshold is set at a train quantile α, so it flags α of the clean training images by construction. There are four families:

| family (α = 0.01) | test | train null |
|---|---|---|
| intensity / tone (sky level, noise/sky ratio) | 29.6 % | 0.8 % |
| saturation (sky-noise chroma ratio) | 4.1 % | 1.0 % |
| blur (multi-scale noise ratio `ns_mid_fine`) | 24.1 % | 1.0 % |
| channel permutation (sky-noise chroma angle) | 32.2 % | 3.6 % |
| **any of the four** | **72.8 %** | 6.2 % |

**Colour-type union** (permutation ∪ saturation ∪ intensity), which is the natural reading of "different colour characteristics":

| α | test | null | null-corrected |
|---|---|---|---|
| 0.002 | 52.5 % | 4.0 % | 50.5 % |
| **0.01** | **57.5 %** | 5.3 % | **55.1 %** |
| 0.05 | 68 % | 12 % | 63.6 % |

The 57 % figure is reproduced almost exactly at α = 0.01. It is therefore an estimate that depends on the threshold: the colour-type corruption rate lies somewhere in **≈ 50–64 %**. It is not a sharply defined population. The blur family is mostly a separate group of images on top of this.

### Characteristics of the affected images

Example images by family are in `figures/A2_examples_by_family.png`.

- **Permuted images.** The sky-noise chroma angle clusters at the centres simulated for each permutation (RBG 40°, GRB −20°, GBR 80°, BRG −40°, BGR −80°; identity 20°).
  - Test counts: RGB 8,089; RBG 1,137; BGR 964; GRB 892; GBR 885; BRG 867; undetermined 1,902.
  - Train has a natural RBG tail of 78 images and almost nothing else.
  - Independent check: the share of images whose G channel is the middle intensity is 0.83 on train, 0.08–0.23 for the four permutations that move G, and 0.80 for BGR. BGR is the one non-identity permutation that keeps G in place, so 0.80 is the expected value.
- **Intensity-changed images.** Sky level shifts while peaks are preserved (about 197 in dark-sky images). The noise/sky ratio moves the way gamma predicts and not the way a gain would. In other words, these look like a display tone curve.
- **Blurred images.** Normal sky level, low fine-scale noise, `ns_mid_fine` 0.4–0.8 against a training maximum of about 0.39, consistent with Gaussian σ ≈ 0.7–0.8 px. The training `ns_mid_fine` is naturally bimodal; blurred test images lie beyond both modes.

## 5. Statistical evidence and visuals

### Domain classifiers

HistGradientBoosting, 5-fold, AUC with bootstrap 95 % CIs:

| feature set | AUC |
|---|---|
| all photometric features | **0.966 [0.962, 0.970]** |
| sky-noise only | 0.955 |
| galaxy colour only | 0.741 |
| structure / morphology only | 0.557 |
| null (train half vs half) | 0.482 |
| all, after removing detected corruptions | 0.885 |
| colour, after removing detected corruptions | 0.584 |

The residual AUC of 0.885 after removing detections means some shift remains below the detector thresholds: milder corruptions, or other undetected processing. We do not claim that the detectors capture everything.

### Other evidence

- Effect sizes per feature: `results/stageA_effect_sizes.csv`.
- Distributions: `figures/A1_distributions.png`.
- Extreme test images: `figures/A0_test_extremes_explore.png`.

## 6. Confounders

- **Class composition.**
  - Sky-noise descriptors barely depend on class (η² ≤ 0.04, `stageA_sky_descriptors_by_class.csv`), so a change in class mix cannot produce the sky-noise shift.
  - The test class mix predicted by the HP70/Dell30 submission is close to train. The largest differences are class 7 (17.1 % vs 14.9 %) and class 0 (4.3 % vs 6.1 %).
  - Predicted class is unrelated to detected corruption (Cramér's V 0.015, `stageA_predclass_by_corruption.csv`).
  - Caveat: these are *predicted* labels, so this is only weak evidence.
- **Natural variation.** Train already contains a natural RBG-like tail (78 images) and a bimodal blur statistic. The test populations sit at the *simulated* permutation centres, in nearly equal proportions across all five permutations, and the blur extends beyond the training range. That pattern is much better explained by an artificial process.
- **Grey and blank images, overlays.** All of these were excluded from the clean development set (2,382 images). Histogram forensics (`empty_bins`, `n_unique`, saturation fractions) showed no JPEG-style or quantisation corruption in the corrupted families.
- **Duplicate groups.** All splits and bootstraps respect duplicate groups (`split_v1`).

## 7. Model sensitivity (Stage B, existing checkpoints, no retraining)

### Setup

- Models: Dell (EfficientNetV2-S, fold 4), HP (DINOv2 ViT-B/14, fold 4), X58 (from-scratch C4 CNN, fold 4).
- Reproduction check: all three reproduce their saved fold-4 probabilities to ≤ 7e-6 (`stageB_model_verification.json`).
- Data: 603 clean fold-4 images under 24 deterministic corruption conditions (`stageB_metrics.csv`, `figures/B1_sensitivity.png`).
- **mixture_A**, used here and in §11, is a fixed per-image mix of corruptions:
  - gamma: p = 0.5, log-uniform [0.5, 2]
  - blur: p = 0.3, σ uniform [0.5, 1.5]
  - saturation: p = 0.3, log-uniform [0.5, 2]
  - channel permutation: p = 0.5

### ΔwF1 relative to the clean (identity) condition

| model (clean wF1) | permutations | blur 1.0 / 1.5 | grayscale | mixture_A | notable others |
|---|---|---|---|---|---|
| Dell C4 (0.744) | −0.093 … −0.180 | −0.042 / −0.086 | −0.101 | −0.094 | gamma 0.7–1.4 ≈ 0; hue −0.127 |
| HP (0.800) | −0.011 … −0.080 | −0.010 / −0.011 | −0.063 | −0.065 | gamma 2.0 −0.023; gain 1.5 −0.050 |
| X58 (0.762) | −0.039 … −0.249 | −0.147 / −0.318 | — | — | sat 2.0 −0.137; gain 1.5 −0.221 |
| HP70/Dell30 (0.809) | −0.018 … −0.086 | — | — | −0.063 [−0.089, −0.036] | — |

- Per class, the Dell model's permutation damage falls on class 6 (−0.34) and class 0 (−0.25); the HP model's falls on class 4 (−0.16).

### Behaviour on the real test set (label-free, `stageA_test_model_behaviour.csv`)

- On permutation-flagged test images, HP–Dell agreement drops from 0.772 to 0.650, and agreement of all three models drops from 0.699 to 0.548.
- On blur-only images, HP–X58 agreement drops to 0.725.
- Intensity-only and saturation-only images are about neutral.
- These real-test patterns match the controlled Stage B results.

### Projected impact on test

Computed as Σ over corruption families of (test prevalence × Δ). This is first-order, uses test only descriptively, and treats the blur and tone terms as upper bounds.

| model | total projected loss | recoverable by canonicalisation |
|---|---|---|
| Dell | −0.061 | +0.037 |
| HP | −0.024 | +0.016 |
| X58 | −0.130 | +0.045 |
| HP70/Dell30 ensemble | −0.026 | +0.018 |

The observed gap between development and public leaderboard is already small for strong models (HP OOF .7856 vs public .7846; ensemble .7964 vs .7933). The most likely reason is that the final fits use more training data, which offsets part of this loss. Treat the projection as an estimate of the *potential* gain, not as a leaderboard forecast.

## 8. Proposed methods

1. **Channel-permutation augmentation** (training only): with p = 0.5, apply one of the 5 non-identity RGB permutations, chosen uniformly.
2. **Inference-time permutation canonicaliser.** It estimates the permutation from the sky-noise chroma angle, rejects ambiguous images (anisotropy < 0.10 or margin < 4°) and applies the inverse permutation. Calibration uses training data only (`src/ps_stageC.py::detect_perm/canonicalise`).
3. **Tone augmentation:** gamma, log-uniform [0.5, 2], p = 0.5; saturation, log-uniform [0.5, 2], p = 0.3.
4. **Blur augmentation:** Gaussian σ uniform [0.5, 1.5], p = 0.3.
5. **Combinations:**
   - full = tone + blur + perm
   - physical = tone + blur + mild per-channel gain [0.8, 1.25], no permutation
   - permblur = blur + perm
6. **Rejected or deferred:** grayscale input (it loses colour information, and colour carries class signal), hue jitter (it is not morphology-neutral in this colour space), and test-fitted or transductive methods (§3).

## 9. Generated examples

- `figures/C1_augmentation_examples.png`: the same galaxies under each augmentation, alongside real flagged test images of each family for visual comparison.
- `figures/A2_examples_by_family.png`: real test examples per detected family.

## 10. Morphology preservation

Median |Δ| of morphology features, in units of the between-galaxy SD, on 200 images from folds 1–3 (`stageC_morphology_audit.csv`):

| transform | morphology Δ | notes |
|---|---|---|
| channel permutation | **0 (exact)** | colour features change by 1.2–1.4 SD, by design |
| per-channel gain | 0.014 | |
| grayscale | 0.05 | |
| gamma 0.7 | 0.08 | |
| gamma 0.5 / 1.4 | ≈ 0.13 | |
| gamma 2.0 | 0.44 | fine structure 0.90: **not** morphology-preserving at the extreme |
| blur 0.7 / 1.0 / 1.5 | 0.11 / 0.19 / 0.26 | fine structure 0.37 at σ = 1.5 |

- Permutation is exactly label-preserving for morphology.
- Strong tone changes and blur alter the fine structure the classifier depends on. That fits their lack of a clean-accuracy benefit in §11, and the worst-class drop under "full".

## 11. Controlled results (Stage D / E)

### Protocol

- Recipe matched exactly to DELL-W7-003-control: EfficientNetV2-S ImageNet-1k, last stage + head trainable, AdamW, 12 epochs, batch 16, BF16 training, random D4 view per exposure.
- Train on clean folds 1–3 (1,779 images), evaluate on clean fold 4 (603). The fold-3 check uses the corresponding split.
- Every arm has the same number of updates (1,344) and exposures (21,348). Augmentation replaces an exposure; it never adds one, which separates the effect of augmentation from the effect of seeing more data.
- Augmented variants are generated on the fly from the original image, so they always stay in its partition.
- Per-exposure seeds are deterministic.
- Clean metric: D4 TTA on fold 4. Robustness: C4 benchmarks.
- Comparisons are paired cluster bootstraps over duplicate groups, against the `none` arm with the same fold and seed.
- The in-loop control gives 0.742 for seed 42, against 0.750 saved for W7-003 (small non-determinism; noted).

### Results (`results/stageD_results.csv`, `logs/stageD_analysis_final.log`)

Fold 4, seeds 42/43/44, mean ± SD:

| arm | clean wF1 | Δ clean vs control, per seed [CI incl. 0?] | permuted benchmarks (mean) | mixture_A | Δ mixture_A, per seed (all CIs > 0?) | min class F1 per seed |
|---|---|---|---|---|---|---|
| none | 0.737 ± 0.007 | — | 0.603 | 0.647 | — | 0.385 / 0.302 / 0.407 |
| **perm** | **0.747 ± 0.005** | +0.003 / +0.022 / +0.003 (all incl. 0) | **0.719** | **0.723** | **+0.075 / +0.094 / +0.057 (yes)** | 0.367 / 0.286 / 0.276 |
| full | 0.738 ± 0.007 | −0.011 / +0.007 / +0.004 | 0.722 | 0.719 | +0.059 / +0.096 / +0.059 (yes) | **0.245 / 0.200 / 0.269** |
| permblur | 0.743 ± 0.007 | −0.007 / +0.019 / +0.003 (all incl. 0) | 0.719 | 0.723 | +0.059 / +0.097 / +0.070 (yes) | 0.208 / 0.259 / 0.275 |

Single seed (42), fold 4:

| arm | clean wF1 | Δ clean | benchmark it targets | mixture_A Δ [CI] |
|---|---|---|---|---|
| blur | 0.734 | −0.008 | blur 1.5: 0.651 → 0.715 | −0.004 [−0.028, 0.017] |
| tone | 0.740 | −0.002 | gamma 2.0: 0.715 → 0.734 | +0.001 |
| physical | 0.741 | −0.002 | blur 1.5 → 0.707 | +0.024 [−0.002, 0.049] |

Fold 3, seed 42 (check on a second fold):

| arm | clean wF1 | Δ clean [CI] | permuted benchmarks | mixture_A Δ [CI] |
|---|---|---|---|---|
| none | 0.728 | — | 0.612 | — |
| perm | 0.736 | +0.008 [−0.014, 0.031] | 0.726 | **+0.043 [+0.014, +0.070]** |

### Interpretation

- **Permutation augmentation** works in 4 of 4 runs across 2 folds: a large, significant robustness gain and no clean-accuracy cost. It also improves grayscale robustness (0.632 → 0.673).
- **Blur and tone augmentation** each repair only the corruption they target. They contribute nothing on mixture_A, where permutation dominates.
- **"Full"** matches perm on robustness, has the lowest minimum-class F1 in every seed and gives no clean gain. It is dominated by perm.
- **Minimum-class F1 is noisy** with about 20–40 images per minority class. Perm's minimum-class values are not consistently better or worse than the control's.
- **permblur:** it matches perm on clean wF1 and mixture_A, and adds blur robustness (blur 1.5: 0.721 mean vs 0.665 for perm and 0.637 for none). Like "full", it has lower minimum-class F1 (0.21–0.28). Blur is a reasonable addition **only for blur-sensitive models such as X58**; for HP/Dell, plain perm is the safer choice.

## 12. Compute costs (Dell, Intel XPU)

| step | wall time |
|---|---|
| feature extraction (train + test, 12 CPU processes) | 77 s |
| Stage A statistics and figures | 91 s |
| Stage B (3 models × 24 conditions, TTA) | ≈ 35 min |
| canonicaliser evaluation | ≈ 6 min |
| Stage D, per arm (12 epochs ≈ 300–350 s, plus evaluation of 13 conditions) | ≈ 7–9 min |
| Stage D/E total (20 arms) | ≈ 2.7 h |

## 13. Limitations and negative findings

- **Most training arms ran on a single architecture.** Only EfficientNetV2-S was retrained. Whether the gain transfers to HP DINOv2 or X58 is inferred from Stage B and C, not measured directly.
- **Few seeds and folds.** Seeds × folds = 3 × fold 4 + 1 × fold 3. The tone, blur and physical arms have a single seed.
- **Clean accuracy:** no augmentation produced a *significant* improvement.
- **Negative results:**
  - Tone, blur and physical augmentation gave no mixture_A gain.
  - "Full" lowered the worst-class F1.
  - Grayscale and hue were rejected.
- **Benchmark construction.** mixture_A and the benchmark ranges were designed by us. They match the detected families qualitatively, not the exact test generating process. The projection in §7 is first-order and ignores interactions between corruptions.
- **Detector limitations.** About 12 % of test images have an undetermined permutation. The domain AUC after removing detections is still 0.885, so the corruption model is incomplete.
- **Predicted labels.** The class-mix argument relies on predicted test labels and is weak evidence.
- **Reproduction gap.** The control reproduces W7-003 to within 0.008 wF1, not exactly.
- **Not tested:**
  - Perm-augmented model combined with the canonicaliser.
  - Augmentation on the HP and X58 recipes.
  - Full 5-fold training.

## 14. Prioritised next steps

1. **Add permutation augmentation** (p = 0.5, uniform over the 5 permutations) to the final HP and Dell training recipes. Validate it on a fold-4 run of each and compare against the existing checkpoints under the same protocol. *Low cost, highest expected value.*
2. **Team decision on deploying the canonicaliser at inference time.** It is calibrated on train only and works per image, but the rules do not explicitly address it. If approved, evaluate it on top of the perm-augmented models (cheap, no retraining).
3. **X58 recipe:** the from-scratch model is the most sensitive (−0.13 projected). Permutation *and* blur augmentation are the most likely to help it. Test them there.
4. **If more runs are possible,** extend the perm vs none comparison to folds 1–2 to tighten the clean-accuracy estimate.
5. **Do not pursue:** test-fitted augmentation, UDA, TENT or pseudo-labelling (rules are unclear), or broad photometric jitter ("full"/physical).

## 15. Reproduction instructions and artifact locations

Run from the repository root:

```bash
export PYTHONPATH=outputs/runs/dell/direct_deps   # isolated timm deps for the Dell model
P=outputs/runs/dell/photometric_shift/src
uv run --locked --no-sync python $P/ps_features.py          # results/features_{train,test}.csv
uv run --locked --no-sync python $P/ps_stageA.py            # Stage A stats + figures A1/A2
uv run --locked --no-sync python $P/ps_test_behaviour.py    # label-free test model agreement
uv run --locked --no-sync python $P/ps_verify_models.py     # checkpoint reproduction check
uv run --locked --no-sync python $P/ps_stageB.py            # 3 models × 24 conditions (≈35 min XPU)
uv run --locked --no-sync python $P/ps_stageB_analyse.py
uv run --locked --no-sync python $P/ps_stageC.py            # morphology audit, examples, canonicaliser
uv run --locked --no-sync python $P/ps_stageC_analyse.py
sh $P/run_queue.sh; sh $P/run_queue2.sh; sh $P/run_queue3.sh   # Stage D/E training arms
uv run --locked --no-sync python $P/ps_stageD_analyse.py
```

### Artifact locations (under `outputs/runs/dell/photometric_shift/`)

- `src/`: all code. `ps_transforms.py` holds the transforms; `ps_stageD.py::POLICIES` holds the augmentation policies.
- `results/`: CSV/JSON results. Per-condition probabilities are in `results/stageB_probs/`.
- `figures/`: A0–A2, B1, C1.
- `runs/PSD-<policy>_fold<f>_seed<s>/`: config, train/eval ids, history, `final.pt` (trainable weights only) and evaluation probabilities.
- `logs/`: logs for every stage.

---

## Final answers

- **Is the shift real?** Yes. Domain AUC is 0.966 against a null of 0.48. Training-calibrated detectors flag 73 % of test images and 6 % of train.
- **How reliable is the evidence?** High for the *existence* and the *permutation* component, which has several independent signatures and an exact simulation match. Moderate for the gamma and blur components. The exact prevalence depends on the threshold (colour-type 50–64 %).
- **What is the most plausible explanation?** Synthetic photometric corruption of the test archive: random RGB channel permutation (~32 %), gamma-like tone changes (~30 %) and mild Gaussian blur (~24 %). It is not class composition, and only a small part is natural variation.
- **Is it harmful?** Yes, depending on the model. The projected loss is about −0.024 (HP) to −0.13 (X58) wF1, about −0.026 for the submitted ensemble. Channel permutation contributes most of it.
- **Can augmentation mitigate it?** Yes. Permutation augmentation raises corrupted-benchmark wF1 by +0.04 to +0.09 (significant on 4/4 runs, 2 folds) with no clean cost.
- **Which intervention has the strongest evidence?** Channel-permutation augmentation (training only, clearly allowed). The train-calibrated inference canonicaliser comes second; it shows comparable recovery on the existing models but needs a rules decision.
- **Should we invest further?** Only in a focused way. Add permutation augmentation to the final HP/Dell (and X58) recipes and verify each on one fold. Decide on the canonicaliser. Stop exploring broader photometric augmentation.
