# Wave 6 pre-registration: written 2026-12-06 ~00:05 CET, BEFORE any Task B/C/D feature was computed

Population: the 2,104 strict development images (folds 1–4; fold 0 sealed). No test images. No external data.
All features are deterministic and label-free per image. No learned transform is fitted outside the probe's training split.

## Common real-data probe (identical for B, C and D)
- **Pairs:** 6 vs 7 and 0 vs 7, using images whose true label is in the pair.
- **Existing learned evidence B:** log 13b member OOF probabilities for the two pair classes (HP6, TPU ctl bag, LP bag, B bag, L bag), 10 features.
- **Probe:** standardised L2 logistic regression with C = 1, StratifiedGroupKFold(5) by family group, repeated over 5 split seeds. Scaling and logistic regression are fitted on the training split only. Pooled out-of-split probabilities.
- **Comparisons:** B vs B+X, where X is DMS (previous summaries), NEW, NOISE (Gaussian, same dimension as NEW) or task-specific controls.
- **Metrics:** ΔNLL = NLL(B) − NLL(B+X), AUROC and balanced accuracy, with a paired family-group bootstrap (1,000 draws, seed 0).
- **Limitation:** B are OOF predictions of models trained on the other outer folds, which include probe-training images. This is standard stacking leakage of second order, identical for every compared X.

## Task B: explicit arm connectivity (dynamic-programming ridge tracing in log-polar coordinates)

**Synthetic gates (all required):**
- **S1:** pitch {10,15,20,30,40}° × arms m ∈ {2,3} × handedness ±. Median |pitch error| of the best path ≤ 10° for every pitch, and detected arm count equals m in ≥ 60% of cases.
- **S2:** no-arm negatives (smooth disc, inclined q = .5, edge-on q = .25, de Vaucouleurs q = .7, bar+disc, ring+disc), 4 orientations each. Maximum connectivity excess ≤ 0.25 × the spiral median, for every family.
- **S3 (key test):** radial-band-scrambled spirals, where each 16-row log-polar band is randomly rolled in θ. Local DMS `cont_obl` must stay within ±25% of the intact value (median ratio), AND the connectivity excess must be ≤ 0.5 × intact (median ratio).
- **S4:** fragmented arms (about 40% of arm length removed in gaps). Connectivity excess ≥ 0.5 × intact (median ratio).
- **S5:** variable pitch (15° → 35° outward). Outer-half pitch > inner-half pitch in ≥ 80% of cases.
- **S6:** under blur σ .8, added noise σ 4 and a (3, −2) px centre offset, median pitch error ≤ 10° and median excess ratio to clean in [0.7, 1.3]. Rotation (4 angles): coefficient of variation of the excess ≤ 10%. Reflection: handedness flips in ≥ 90% of cases. Channel permutation: identical features.

**Real-data gate:** for 6v7 or 0v7, all of:
- ΔNLL(NEW) > 0;
- P[ΔNLL(NEW) > ΔNLL(NOISE)] ≥ 0.90;
- P[ΔNLL(NEW) > ΔNLL(DMS)] ≥ 0.80.

**Only if both pass:** a neural pilot with a training-only connectivity head. Arms: matched control, real targets, and shuffled targets (images permuted within batch). The seed-42 rule and the promotion rule are the team standard.

## Task C: persistent disturbance topology (multi-threshold component tree, peaks/saddles/disconnected components)

**Synthetic gates (all required):**
- **T1:** single smooth galaxies (disc, elliptical, 2-arm spiral) give n_nuclei == 1 in ≥ 90% of cases.
- **T2:** two-nucleus mergers (separation 20–50 px, flux ratio 1–3) give n_nuclei ≥ 2 in ≥ 90% of cases, with median separation error ≤ 3 px. Bridge strength must decrease with separation (Spearman ρ ≤ −0.8).
- **T3:** a compact foreground star at r 40–80 px is flagged as star-like and not counted as a nucleus in ≥ 80% of cases.
- **T4:** a faint curved tidal tail gives outer anisotropy ≥ 2 × the tail-free twin in ≥ 80% of cases.
- **T5:** under noise × 2, blur .8, centre offset 3 px and background +5, n_nuclei is unchanged in ≥ 90% of all T1/T2 cases.

**Real-data gate (0v7 primary; 6v7 reported):** all of:
- ΔNLL(TOPO) > 0;
- P[> NOISE] ≥ 0.90;
- P[> SCALAR-MORPH] ≥ 0.80 (HP Wave-12 features, `hp_w12_morph_stack.feats`);
- P[> TOPO-SHUFFLED] ≥ 0.80 (the same features computed after permuting pixels within 2-px annuli about the main peak: the radial profile is kept and the topology destroyed).

## Task D: native-resolution residual R = x − U(D(x)), D = 2× area downsample, U = bilinear upsample

**Real-data gate:** for 6v7 or 0v7, all of:
- ΔNLL(RESID) > 0;
- P[> NOISE] ≥ 0.90;
- P[> SHARP] ≥ 0.80, where the sharpness/noise control is background residual energy, whole-image Laplacian variance and log flux.

No synthetic gate (this is a diagnostic).

## Closing rule
A task that fails its gate is closed and reported. Thresholds and feature definitions are not changed after results are seen.

## Addendum, 2026-12-06 ~00:40 CET (written after the synthetic results; thresholds are unchanged)
- **v1 (`w6feats_v1.py`, `qualify_synth_bc_v1.json`).** B failed S1 (arm count 0.50), S2 (edge-on 1.62×, bar 0.98×) and S3 (excess ratio 0.53). C failed T1 (0.67), T4 (0.00) and T5 (0.84).
- **One revision (v2), synthetic data only, before any real data was touched.**
  - B: oblique-only shifts (|d| ≥ 2), a block-scrambled null, and wider path suppression.
  - C: nuclei must be blob-like (Hessian ratio); outer shape is measured on a 2σ σ2-smoothed mask.
- **v2 results (`qualify_synth_bc_v2.json`).**
  - B passes S1, S3, S5 and S6. It fails S2 (edge-on 2.58×, bar 1.78×) and S4 (fragmented 0.415).
  - C passes T2, T3 and T5. It fails T1 (0.83) and T4 (0.00).
- **Decision.** No further revisions; that would be gate-chasing. Tasks B and C are CLOSED as failed synthetic qualification. No real-data probe was run as a gate and no neural pilot will run. Task D (no synthetic gate) goes ahead to its real-data diagnostic.
