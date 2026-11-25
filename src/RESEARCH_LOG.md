# Research log — AN2DL 2026/2027 (Al Dente Layers)

Concise record of every meaningful experiment, including unsuccessful ones. Numbers are copied from the executed notebooks (`outputs/executed/*.executed.ipynb`, not tracked). Each entry states hypothesis → method → configuration → cost → result → limitations → next step. **Measured** results are distinguished from **hypotheses**.

Common setup: Python 3.12, PyTorch 2.14.1 (Intel XPU build), NumPy/SciPy/scikit-learn from `uv.lock`; seed 42; Linux laptop with 22 CPU threads and an Intel XPU. Rules checked on 24 Nov 2026 via the Kaggle CLI (rules + foundational rules): no external data, pretrained models allowed, no hand labelling of validation/test records. Logbook checked on 24 Nov 2026: no technical guidance yet.

Validation protocol (`outputs/splits/split_v1.csv`, notebook 01 §11): duplicate-group-aware `StratifiedGroupKFold(5, shuffle, seed 42)`. **Fold 0 = held-out validation**; folds 1–4 = development (detector fit = 1–2, calibration = 3, evaluation = 4). Primary metric: weighted F1 on **VAL-CLEAN** (validation images that are not grey, not blank and have overlay decision `clean`), plus VAL-ALL.

---

## E01 — Photometric statistics and the grey mode (notebook 01 §8–9)
- **Hypothesis:** systematic corruptions appear as separate modes of simple statistics.
- **Method:** border-ring median (sky) per channel, robust high-pass noise, saturation.
- **Cost:** 10 s for 4,328 images (16 threads).
- **Result (measured):** sky level is bimodal (≈34 vs 55–113, empty gap at 50). **996 grey images (23.0 %)**, exclusively in classes 2, 3, 5, 6 (35–41 % of each). Grey images have ≈2× noise and more saturation. Test sample (2,000 images, descriptive only): **2.75 %** grey, ≈8× rarer.
- **Limitation:** test comparison is a sample; no test statistics are used for fitting.

## E02 — Near-duplicates and label conflicts (notebook 01 §10)
- **Hypothesis:** grey images are copies of other training images.
- **Method:** top-10 retrieval by dihedral-max correlation of blurred 64×64 thumbnails, then verification by **band-pass** (DoG σ 1.5–6) full-resolution correlation (dihedral max); link > 0.6 (valley of a bimodal score), connected components.
- **Cost:** ≈80 s.
- **Result (measured):** 1,857 images in 751 groups; **731 groups have conflicting labels**. Normal-vs-grey label pairs are **deterministically swapped**: 2→3 (278), 3→2 (249), 5→6 (207), 6→5 (182), one 0→3 pair; all grey copies of a source share one label (100 %).
- **Interpretation (hypothesis):** deliberate label-flip poisoning; the normal image carries the original label → tested in E12.
- **Consequence:** group-aware split (no galaxy in two folds).

## E03 — Grey-corruption generation model (notebook 02 §2)
- **Hypothesis H1:** $y = \mathrm{clip}(a x + b + \varepsilon)$, no geometry.
- **Method:** 734 development clean→grey pairs; best dihedral transform; per-channel least squares.
- **Result (measured):** identity transform in 734/734 pairs; gain **a = 2.04 ± 0.18** (range ≈1.64–2.43, equal across R/G/B); offset b ≈ 3; fresh noise σ_ε ≈ **7.7**; saturated fraction 0.3 % → 4.2 %.
- **Consequence:** per-image sky normalisation cancels the gain; noise and clipping are irreversible; grey copies add no new galaxies.

## E04 — Overlay template and pose search (notebook 02 §3)
- **Method:** template + mask from `train_00053` (brightness > 55 after σ=2 smoothing, holes filled); **masked NCC** (Padfield 2012) via FFT at 128 px with ≥ 50 % template overlap.
- **E04a broad pose search:** 288 templates (24 angles × 2 reflections × 6 scales ≤ 1.0) on 400 development images, 295 s. All 16 matches with NCC ≥ 0.9 use **unreflected multiples of 90°**; 0 % of low-scoring images do (chance level 8 %).
- **E04b restricted search:** 4 quarter-turns × 10 scales (0.55–1.225); train 290 s, test 1,138 s (CPU; the XPU FFT failed with an OpenCL error, and a 512-point FFT grid made a first attempt ≈4× slower — fixed by capping the scale).
- **Result:** strongly bimodal score; development images: 2,592 < 0.6, 542 in 0.6–0.7, … only 11 in 0.8–0.9, 262 ≥ 0.9.

## E05 — Shared foreground, mask and opacity (notebook 02 §4–5)
- **Method:** 147 strong (NCC ≥ 0.92), fully visible development instances aligned to the template frame; per-pixel median / MAD. Opacity by regression $J - s = \alpha(\hat F - s)$ and by noise leakage on flat skin.
- **Result (measured):** median of aligned instances reproduces the foreground (mean abs. difference 8 grey levels); agreement mask IoU **0.87** with the brightness mask (also covers the shaded neck). **α = 0.998** (IQR 0.993–1.002) → **opaque**. Noise-leakage bound weak (1−α ≤ 0.6).
- **Consequence:** occluded pixels are not recoverable; restoration = inpainting (approximation).

## E06 — Overlay extent and class association (notebook 02 §6)
- **Result (measured, development):** overlays cover 13–36 % of the frame; **≥ 50 % of the central 64×64 region in 85 %** of strong matches; 21 % partly outside the frame. Rates per class: 4.2 % (class 6) … **34.8 % (class 4, Penne)**. Equal-rate hypothesis rejected (χ² = 93.7, p = 3·10⁻¹⁶); equal-count-per-class not rejected (χ² = 11.0, p = 0.28). Overlay ∩ grey = 0.
- **Other corruption types:** one blank image (`train_03848`, label 8); stripe/colour outliers are natural survey artefacts. No separate colour-distortion corruption found.

## E07 — Detector cues and agreement (notebook 03 §3–5)
- **Method:** classical cues (bright fraction, noise-free bright area, skin colour, chromaticity, HOG 576-d, pHash min-Hamming to rotated fit-subset instances); agreement AUC against NCC extremes (≥ 0.92 vs ≤ 0.70) on the evaluation subset; logistic regression (HOG + scalar cues, no NCC) trained on fit-subset NCC pseudo-labels.
- **Cost:** cues 28 s; LR fit 0.6 s.
- **Result (agreement, not accuracy):** AUC skin 1.000, pHash 0.968, bright fraction 0.959, chromaticity 0.951, noise-free area 0.836; LR AUC **0.999** (confusion vs NCC on 840 evaluation images: 4 + 5 disagreements).
- **Limitation:** no human ground truth → no precision/recall claims.

## E08 — Threshold calibration (notebook 03 §6)
- **E08a (rejected):** 2-component Gaussian mixture on artanh(NCC), calibration fold → t_clean 0.67, t_corrupt **0.79**; anti-conservative (right-skewed clean mode; would auto-flag 2 grey images, which never carry overlays).
- **E08b (adopted):** non-parametric KDE valley on folds 1–3: valley minimum 0.847, 5 % edges 0.821–0.869 (stable across bandwidths 0.05–0.12) → **t_clean = 0.73, t_corrupt = 0.87**.
- **Result:** development: 3,166 clean / 25 uncertain / 271 corrupted; validation (counts only): 802 / 3 / 61; no grey image flagged. **Test (descriptive): 0 images ≥ t_corrupt, 0.44 % uncertain, no score above 0.85** → the test set contains no overlays at the template's poses.
- **Auto-exclusion remains disabled** until review measures precision on the evaluation subset.

## E09 — Review workload (notebook 03 §7, `src/review_app.py`)
- Manifest `outputs/review/candidates_v1.csv`: **445 development images** (271 auto-flags, 25 uncertain, 119 random low-score, 9 cue disagreements, 20 grey samples, 1 blank) ≈ 22 min at 3 s/image. Validation images refused by construction (tested: HTTP 403/400).
- **Not yet done:** human review. Until it is done, precision/recall of the detector are **not measured** and `AUTO_EXCLUDE_OVERLAY = False`.

## E10 — Preprocessing (notebook 04)
- **P1 normalisation** (734 clean→grey pairs, rRMSE over the galaxy segment): none 1.14, dataset z-score 3.04, **per-image sky 0.116**, noise units 0.124 → per-channel sky normalisation adopted.
- **P2 denoising — design limitation (negative result):** RMSE vs $\hat a x + \hat b$ increases with any filter (none 5.7, Gaussian σ=1 15.7), because the reference contains the clean image's own noise. Band-pass correlation: ≥ 0.94 for σ ≤ 0.75, 0.84 at σ = 1.5, 0.75 at σ = 2 → no global denoising. A valid benchmark needs a noise-free reference (e.g. average of several grey copies) — follow-up.
- **P4 localisation:** 0 segmentation failures on 2,382 clean development images; median centroid offset 1.4–5.3 px except class 1 (15 px, pairs); a central 128-px crop would cut the r80 circle of **47 %** of galaxies (first version of this statistic used a wrong formula and reported 91.5 %; corrected). Size is class-informative → keep, do not rescale.
- **P5 overlay handling (synthetic overlays with known truth, 120 images, 52 s):** median central coverage 86 %. Harmonic inpainting has the lowest pixel RMSE (32 vs 41 sky fill, 43 normalised convolution, 113 overlay left) and the lowest feature errors (e.g. concentration 0.35 vs 0.85 sky fill / 1.00 none). **Mask-aware / sky-fill features are worst for several features** (they delete most of the galaxy) — this contradicted the initial expectation and the notebook text was corrected. Errors remain large relative to class differences → inpainting is approximation, not recovery.

## E11 — Feature engineering (notebook 05)
- 172 features (36 scalar morphology/colour/structure + 8 PSD + 128 HOG), 52 ms/image single-process; 25–31 s per variant for 4,328 images with 16 processes; 0 non-finite values; 8 segmentation fallbacks (development).
- **Bugs found and fixed during the analysis:** (i) the major-axis-aligned HOG/PSD crop was off-centre by 32 px; (ii) the minor-axis width used the whole image column (sky noise dominated: ~30 px for every class). (iii) The designed 8-vs-9 cue "minor-axis width ratio centre vs ±r50" was **uninformative (AUC ≈ 0.5 at all offsets)** and was replaced by `central_light_frac` (fraction of major-axis light within ±0.25 r50; AUC 0.84 for 8 vs 9 on development images).
- HGB 4-fold development CV (clean images): all features **0.598 ± 0.011**; scalar only **0.611 ± 0.015**; removing colour −0.041, structure −0.039, size −0.015, CAS −0.014, shape −0.011; removing HOG +0.008, PSD −0.005 (within noise). Most important single features: `axis_ratio_in`, `colour_rb`, `colour_gb`, `pitch_inner`, inner Fourier modes, `centroid_offset`, `peak2_ratio`.
- Observation: gradient "pitch" is highest for edge-on classes 8/9, not spirals — it measures non-radial gradients in general.

## E12 — Classical baselines and cleaning strategies (notebook 06; validation fold, evaluated once)
- Fixed hyperparameters; 36 scalar features; all fits 158 s on CPU.
- **VAL-CLEAN weighted F1** (603 images): majority 0.04; logreg 0.54 (T0) / 0.57 (T2); random forest 0.58 / 0.59; SVM-RBF 0.60 / 0.60; HGB **0.611** (T0) / **0.596** (T2) [95 % CI ≈ ±0.04]. HGB variants: T1 −grey 0.604, T3 mask-aware 0.606, T3b inpainted 0.610, T4 grey relabelled 0.603, T5 −overlay 0.602; all 172 features 0.583.
- **Paired bootstrap HGB T2 − T0: −0.016, 95 % CI [−0.044, +0.013]** → cleaning has no measurable effect on test-like images at this model capacity.
- **VAL-ALL** (with corrupted labels): T0 0.574 vs T2 0.452 — only because VAL-ALL contains swapped-label grey copies that T0 learned to reproduce. VAL-ALL is misleading for model selection.
- **Label-swap test (H_swap):** model trained on ungrouped clean development galaxies; on unseen normal members of grey groups P(pred = supplied) 0.568 vs reference 0.540 and P(pred = swapped) 0.050; on grey copies P(pred = supplied) **0.097** vs P(pred = swapped-back) **0.428** → supports "normal label correct, grey label flipped".
- **Class weighting (HGB, T2):** 0.620 weighted / 0.602 macro vs 0.596 / 0.571 — improved, within CI (single run).
- **Pixels vs features:** 16×16 thumbnails, HGB: raw 0.466, sky-normalised + asinh 0.366 (worse, contrary to expectation); features 0.60.
- Weak classes: 0 (F1 0.05–0.41), 4 (0.38–0.55), 5/6 (0.42–0.59).

## E13 — Small CNN (notebook 07)
- XPU micro-benchmark (synchronised, batch 64, 128 px, 0.58 M parameters): 0.31 s/step on XPU vs 7.0 s/step on CPU → XPU used (CPU fallback in code).
- Train: clean development folds 1–3 (1,779 images); early stopping on clean fold 4 (603); dihedral augmentation; AdamW 1e-3; ≤ 30 epochs, patience 6. Run A 331 s, run B 407 s (≈7–17 s/epoch; CPU contention from parallel jobs).
- **Run A (CE): VAL-CLEAN weighted F1 0.590 [0.548, 0.634]**, macro 0.532; VAL-ALL 0.457. Still improving at epoch 30; inner-validation F1 very noisy.
- **Run B (class-weighted CE): 0.508** [0.467, 0.548] — worse; higher class-4 F1 (0.36 vs 0.13) but lower 2/3/7.
- Limitation: single seed, untuned, undertrained.

## E14 — First trial submission (2026-11-25)
- Model: class-weighted HGB from E12 (36 scalar plain features, trained on 2,382 clean dev images, fixed hyperparameters); VAL-CLEAN check before predicting 0.620.
- Test features: 14,736 images, 88 s on 16 processes (`outputs/features/features_v1_plain_test.csv`). File: `outputs/submissions/hgb_balanced_v1.csv`.
- **Public leaderboard weighted F1: 0.5741**, i.e. 0.046 below VAL-CLEAN. Predicted test class mix differs from the training mix (class 7: 18.6 % vs 11.0 %), consistent with a shift between the test set and our validation proxy.
- Leaderboard feedback is recorded only; it is not used for model selection or tuning.

## E15 — CNN, longer scheduled training (notebook 08)
- Hypothesis: run A (E13) was undertrained; a longer schedule improves the same 0.58 M-parameter CNN. Changes vs run A (not ablated separately): 80 epochs, 3-epoch warm-up to 2e-3 then per-step cosine decay to 0, label smoothing 0.1, dihedral + cyclic shift ±8 px augmentation, 8-view dihedral TTA, seeds 42/43/44 and their ensemble. Same data (1,779 clean images, folds 1–3), checkpoint by inner fold 4, evaluated once on fold 0.
- Cost: XPU 8.4 s/epoch, 2,372 s training (3 seeds), 825 s test inference (3 models × 8 views × 14,736 images). Smoke test (2 epochs) beforehand; first full launch crashed after 31 s on a logging bug of mine (fixed, rerun).
- **Single seeds (best, TTA) VAL-CLEAN 0.736 ± 0.013; ensemble 0.745 [0.710, 0.779]**, macro 0.716; VAL-ALL 0.579. Ensemble − class-weighted HGB: **+0.126 [+0.084, +0.168]** (paired bootstrap).
- TTA vs no TTA and best vs last epoch: differences ≤ 0.02, within seed noise.
- Inner-val F1 ≈ 0.3–0.6 at epoch 40 → ≈ 0.71 at epoch 80: most of the gain arrives while the learning rate decays.
- File `outputs/submissions/cnn_long_ens3_v1.csv`, submitted at the team's request (ref 58857907): **public leaderboard 0.6661** (HGB 0.5741). Gap to VAL-CLEAN −0.079 (HGB −0.046): the validation proxy is optimistic for both, more so for the CNN. Recorded only, not used for tuning.

## Negative results / failed attempts (kept for the report)
- XPU FFT for template matching: OpenCL error −1 → CPU.
- Global-hash and noise-only overlay cues are weaker than the masked template (AUC 0.84–0.97 vs NCC partition).
- Gaussian-mixture thresholds anti-conservative (E08a).
- Denoising benchmark invalid as designed (E10 P2).
- Minor-axis width ratio for bulges uninformative (E11).
- Sky-normalised thumbnails worse than raw thumbnails (E12).
- Class-weighted CE worse for the CNN (E13), while class-weighted HGB was better (E12): no general conclusion yet.

## Recommended next experiments
1. **Human review** of the 445 development candidates (≈22 min) → measure auto-flag precision (Wilson CI) on the evaluation subset and the missed-overlay rate from the 119 random low-score images; then decide whether to enable auto-exclusion.
2. **CNN**: longer training with LR schedule, 3 seeds, test-time dihedral averaging; compare T0 / T2 / T4 training sets on VAL-CLEAN with paired bootstrap (cleaning may matter more for a high-capacity model that can memorise swapped labels).
3. **Pretrained backbone** (needs team approval to add `torchvision` to the XPU profile): frozen MobileNetV3/ResNet embeddings + LR, then fine-tuning; same protocol.
4. Repeat the class-weighting comparison with cross-validation over development folds.
5. Decide the treatment of grey test images (2.8 % of test): features are gain-invariant, so models trained on clean data predict them like normal images.
6. Proper denoising benchmark using the average of multiple grey copies as reference.
