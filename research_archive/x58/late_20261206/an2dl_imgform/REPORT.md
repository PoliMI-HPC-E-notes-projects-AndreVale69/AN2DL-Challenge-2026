# Acquisition fingerprints in SPAGHETTI-1 images — what the sky noise reveals

2026-11-27 · Claude (discovery task, requested by Andre) · CPU-only, inference-only, no training, no submission,
no repo writes. Fold 0 never touched. Test images used only descriptively (no fitting, no labels).
All scripts and outputs in `~/an2dl_imgform/` on X58 (Dell copies: `~/an2dl_imgform/`).

## 1. Discovery: the sky noise carries a hidden, class-correlated acquisition variable

The lag-1 autocorrelation (ρ1) of the sky-noise residual (image minus 15-px box background, sources masked)
is **trimodal**, not continuous (clean train, n = 2,985):

| mode | n | ρ1 R / G / B | star FWHM (px) | stars / image | median r50 | reading |
|---|---|---|---|---|---|---|
| A | 130 | .18/.18/.17 | **3.4** | **14** | 35 px | coarser pixel scale, wider field, big galaxies |
| B | 1,825 | .40/.27/.30 | 4.85 | 1 | 20 px | band-dependent noise correlation |
| C | 1,030 | .50/.49/.47 | 4.92 | 1 | 24 px | strong, band-equal correlation |

B and C have the same angular sampling (identical star FWHM) but different noise processing → a different
processing pipeline/data release, not a zoom. Mode is strongly class-associated (χ² p = 5e-41): class 4 is 59 % C,
class 3 52 %, class 9 only 18 %. Grey copies and overlays inherit their source's mode.

**Does the mode add label information beyond HP6?** No. Cross-fitted per-mode class biases (+ temperature) on
HP6 strict OOF: −0.0016 wF1 [−0.0058, +0.0023]; NLL .5729 vs .5732 for a global-bias control. The association is
mediated by visible morphology → the mode is a *nuisance* (shortcut risk), not a missing signal.

## 2. Test shift on this axis
17 % of non-grey test images have ρ1 > 0.54, a region with **zero** clean training images. Gaussian blur leaves a
distinct signature (positive lag-2 ACF): ρ2 alone matches Dell's independent blur detector with AUC 0.973. Even
among images Dell does not flag, mode C is commoner (44.8 % vs 34.5 %) and 6.5 % sit in the train gap ρ1 0.39–0.42.

## 3. Mechanism: test-like blur damages CNNs through acquisition statistics, not morphology
X58 Shared-C4 seed-43 strict baselines, all 4 folds OOF (2,104 images), σ = 0.7; renders reproduce archived
probabilities to ≤ 1.5e-6. Paired family bootstrap (1,000):

| condition | wF1 | Δ vs clean [95 %] |
|---|---|---|
| full blur | .6590 | −.073 [−.092, −.054] |
| **sky-only blur** (galaxy pixels untouched) | .6612 | −.071 [−.089, −.053] |
| **galaxy-only blur**, sky untouched | .7327 | **+.001 [−.005, +.008]** |
| full blur, oracle noise normalisation | .7009 | (+.042 [+.022, +.061] vs blur) |
| sky-only blur, oracle normalisation | .6982 | −.034 [−.047, −.021] |

≈58 % of the damage = X58's SNR normalisation (blur lowers the MAD noise estimate → whole image inflated before
asinh); ≈42 % = sky texture. Blurring the galaxy itself costs nothing. With normalisation fixed, sky texture
hurts mode-B images only (acc .746→.695) and leaves C untouched (.747→.748): blurred B-sky is read as C-sky.
Sky-only blur reproduces the test-set class drift (class 7 17.4→22.5 %, 8 7.9→12.0 %, 2 and 9 down).
HP (DINOv2, Dell Stage-B fold 4) is texture-blind: blur σ 0.7 −0.007 wF1, no B/C asymmetry.

## 4. A deployable, label-free fix (cross-fitted)
Calibrate on the other folds' images (no labels): simulate blur σ ∈ [0.3, 1.5], learn
log k = log(σ²_before/σ²_after) from per-channel (ρ1, ρ2) (HGB, R² .94). Per image: k̂ from its own texture;
**re-noise** with white noise of variance σ²_meas(k̂ − 1). Unblurred images get k̂ ≈ 1 (train 99th pct 1.35).

| X58 strict OOF | wF1 | Δ [95 %] |
|---|---|---|
| clean + fix (false-positive cost) | .7300 | −.002 [−.008, +.005] vs clean |
| σ .7 → + fix | .6590 → .7192 | **+.060 [+.041, +.080]** |
| σ 1.0 → + fix | .5294 → .7043 | **+.175 [+.151, +.198]** |
| denominator-only correction, σ .7 | .6947 | +.036 [+.015, +.057] |

On test, k̂ > 1.6 for 24.4 % of non-grey images (Dell-flagged median 2.17).

**Ensemble caveat (important).** Fold 4, 525 matched images, 0.5 HP (Stage-B ckpt) + 0.5 X58: clean .8002,
blur .7 .8058, blur .7 + fix .8024, blur 1.0 .8041, blur 1.0 + fix .7972. The blend already absorbs the CNN's
blur damage; the fix brings no measurable blend gain here (single fold, one X58 seed, not HP6). Value is for
standalone CNNs / any CNN given more weight, and for understanding — not a demonstrated S3 improvement.

## 5. Resolution and the two-view (foreground) hypothesis
HP6 strict OOF error by within-class size quartile (smallest→largest): mode B .159/.159/.221/.190, mode C
.319/.188/.163/.142. Class-adjusted log-size × mode interaction −0.28 [−0.61, +0.03] — suggestive only.
At 224/14, the half-light diameter spans 1.4 / 2.1 / 2.8 / 3.8 patches (5/25/50/75 %).
Prediction for the frozen two-view probe: gains, if any, should come from small *mode-A/B* galaxies; small
mode-C galaxies have processing-smeared detail, so a crop would "merely enlarge pixels". Stratify by mode.

## 6. Corruption label mechanisms (closing the overlay question)
Grey: deterministic swap 2↔3, 5↔6 (previous work). **Alien overlays: supplied label independent of source**
(8/83 agreement ≈ chance, flat label-shift distribution, no modal mapping; with the earlier equal-count-per-class
finding → "paste face, draw label ~ Uniform(10)"). Non-invertible: those labels carry no information.

## 7. Recommended training-side actions (need team approval for compute)
1. **Stop using Gaussian blur as morphology augmentation for CNNs**; it was mostly teaching texture invariance.
   Replace with *texture randomisation*: re-noise / sky-only blur at train time, so the class cannot be read
   from noise correlation. Test on X58 with Astra's matched design (same exposures/steps), class-0 recall guard.
2. **Make CNN normalisation blur-invariant**: estimate noise with the k̂ correction, or normalise by a robust
   intensity scale instead of sky MAD. Zero-cost; removes the 58 % pathway.
3. Use the k̂ re-noise at inference for CNN members only if the team rules per-image train-calibrated
   preprocessing acceptable (same status as Dell's canonicaliser).
4. Report OOF stratified by acquisition mode; consider mode-reweighted validation as a test-likeness check
   (uses unlabeled test texture statistics → team rules decision first).
5. Two-view probe: stratify by mode (§5).

## Limitations
One X58 seed; HP results from Dell's Stage-B fold-4 checkpoint, not HP6; blend projection single fold.
Mode thresholds (ρ1 0.235/0.415) chosen from the histogram valleys. Blur model is Gaussian σ grid; test blur
may differ in kernel. Pipeline interpretation of B vs C is an inference from noise + PSF, not verified metadata.

## Reproduce (X58, from ~/an2dl_imgform)
noise_texture.py (train/test texture), explore1–4.py, mode_bias_probe[_T].py, decomp_stats.py, fix_stats.py,
blend_projection.py; x58_texture_interventions.py and x58_deployable_fix.py run from ~/AN2DL-X58
(FOLDS=1,2 / 3,4 NT=5). Dell: modes_only.py, star_psf.py, stageB_by_mode.py.
