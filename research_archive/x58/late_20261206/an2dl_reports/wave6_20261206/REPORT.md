# Wave 6 — consolidated research report (live)

Last update: 2026-12-06 00:15 CET. Deadline: Dec 8, 23:59 CET. Final selection, notebooks, report and submission must start by Dec 8 ~06:00–12:00.

## 0. Status at a glance
| Item | State |
|---|---|
| Deployed submission | **13b** (strict OOF wF1 0.85196, 304 errors). Unchanged; S-next-12 is the backup and also unchanged |
| Promotable candidate | **None.** Nothing has met the promotion framework, so no Kaggle submission was made |
| DMS seed 42 (Dell) | done; seed-advance rule **FAIL** (2/4 folds) |
| DMS seed 43 (HP, GTX 1050 fp16) | folds 1–2 done, fold 3 running; ETA ~02:00 |
| DMS seed 44 (X58, GTX 1050 Ti fp16) | folds 1–3 done, fold 4 running; ETA ~01:05 |
| Kaggle ViT-L (`andrevale69/an2dl-vitl`) | RUNNING (checked 00:05) |
| Task B arm connectivity | **CLOSED: failed synthetic qualification** |
| Task C disturbance topology | **CLOSED: failed synthetic qualification** |
| Task D native residual | **CLOSED: failed real-data diagnostic** |
| Fold 0 / test images | sealed, never read |

## 1. Baselines
- **13b:** 0.35·(HP6 + TPU ctl bag)/2 + 0.65·(LP bag s42–44 + B + L)/3, strict folds 1–4 (n = 2,104).
- **Errors:** 0↔7 57, 6↔7 49. 186 images are misclassified by all five members; 144 by every model.

## 2. Pre-registration
- `PREREG.md` was written before any B/C/D feature was computed.
- Its addendum was written after the synthetic results. It records one v1→v2 feature revision, made on synthetic data only, with the thresholds unchanged.
- The closing rule was applied.

## 3. Task A: DMS replication (in progress)
- **Seed 42 (Dell XPU bf16):** standalone dms 0.84135 vs dmc 0.83405. Matched blend Δ is +0.00085 (P 0.757), with folds +.0018/+.0018/−.0002/−.0002 and 4 fixed / 2 broken. Against deployed 13b, Δ is +0.00185 (P 0.963). The rule FAILS.
- **Seeds 43/44:** results are pending. The full 3-seed DMS bag, replacing the whole LP bag, will be scored against both the matched dmc bag and 13b. This is labelled exploratory: the seed-42 gate failed, and the rules are not changed.

### AMP / scheduler warning ("lr_scheduler.step() before optimizer.step()")
- **Mechanism:** on CUDA fp16, `GradScaler.step` skips the optimizer update when it finds inf/nan gradients. `sched.step()` in `dms_train.py` runs every update regardless, so each skip advances the cosine/warmup schedule by one step with no parameter update. The warning fires whenever the very first update of a fold is skipped.
- **Measured from the scaler state in the resume checkpoints:**
  - X58 s44 fold 3 (after 8 epochs): scale 65536→128, so 9 skipped steps.
  - HP s43 fold 3 (after 1 epoch): 8 skipped steps.
  - In both, all halvings come at the start of training, while the scale searches downward. The growth tracker then rises steadily (349 clean steps, no further skips).
- **Size:** about 8–9 lost updates out of about 600 per fold (~1.5%), all inside the 1-epoch linear warmup, where the LR is near zero. The effective schedule is shifted by about 9 steps (~0.18 epoch).
- **Comparability:**
  - Within a seed, dms and dmc run on the same backend with the same scaler initialisation, so both arms lose a similar number of early updates. The skip pattern depends on the gradients, so the counts can differ by one or two steps. This is a negligible effect on the matched comparison.
  - Across backends, Dell XPU bf16 uses no scaler and loses no steps. Backend and precision are confounded with the seed: seed 42 is XPU bf16 while seeds 43/44 are CUDA fp16.
  - Active runs were **not** modified. For future CUDA runs: step the scheduler only when the scale did not decrease, or use bf16 where supported (Pascal has no bf16 tensor cores).


### Task A results: all three DMS seeds complete (02:00 CET; full output in `dms_score_all.txt`)
| | dms alone vs dmc | matched blend Δ (P) | folds | Δ vs 13b (P) | 0↔7, 6↔7 |
|---|---|---|---|---|---|
| s42 Dell XPU bf16 | .84135 vs .83405 (+.0073) | +.00085 (.76) | +,+,−,− | +.00185 (.96) | 57→56, 49→48 |
| s43 HP 1050 fp16 | .82728 vs .82272 (+.0046) | **+.00263 (1.00)** | 4/4 + | +.00023 (.59) | 57→58, 49→50 |
| s44 X58 1050Ti fp16 | .83322 vs .83909 (−.0059) | +.00107 (.80) | 3/4 + | +.00044 (.64) | 57→56, 49→50 |
| **3-seed DMS bag replacing whole LP bag** | | **−.00025 (.43)** vs dmc bag | +,−,−,+ | **+.00056 (.69)** | 57→56, 49→49 |

- Every seed is positive against its matched control in the blend. But the bag gains nothing against the dmc bag: seed averaging already removes what one DMS member contributes.
- Standalone, DMS improves 2 of 3 seeds. The sign changes with seed and backend, and seed 44's dmc control is unusually strong (.839).
- None of the 186 images missed by all five members is recovered.
- **Promotion: FAIL.** The bag Δ needs ≥ +.003 and reaches only +.00056 vs 13b. The seed-42 rule also failed. DMS is closed as "small, real-looking member-level effect, no ensemble value".

## 4. Task B: explicit arm connectivity (CLOSED)
- **Method:** a dynamic-programming ridge tracer in the k11 log-polar frame, where a log spiral is a straight line.
  - States are (column, shift per 4-row stage), with turn penalties; the excess is measured over a θ-scrambled null; up to 3 arms are traced with suppression.
  - Features: the excess and span of arms 1 and 2, pitch and pitch trend, handedness and its consistency, winding, arm count, and mass fraction.
- **Synthetic results:**

| Gate | v1 | v2 | Threshold |
|---|---|---|---|
| S1 pitch error 10–40° | 0.08/0.51/0.43/0.37/4.59° | same | ≤10° |
| S1 arm count = m | 0.50 | **0.90** | ≥0.60 |
| S2 negatives / spiral median | edge-on 1.62, bar 0.98 | **edge-on 2.58, bar 1.78** (disc .04, incl .24, deV .13, ring .10) | ≤0.25 |
| S3 band-scramble: local cont / connectivity | 0.97 / 0.53 | 0.97 / **0.054** | ±25% / ≤0.5 |
| S4 fragmented arms | 0.50 | **0.415** | ≥0.5 |
| S5 variable pitch detected | 1.00 | 1.00 | ≥0.8 |
| S6 robustness | pass | pass (offset 4.1°, rot CV 0.03, flip 1.0) | — |

- **What worked:** the key S3 result is informative. In v2 the tracer separates long-range connectivity from local coherence: scrambling radial bands leaves local DMS continuation unchanged (0.97) but removes 95% of the connectivity excess.
- **Why it is closed:** it also connects the elongated isophotes of edge-on discs and bars, so it is not specific to arms (S2). It is also too sensitive to arm gaps (S4).

## 5. Task C: persistent disturbance topology (CLOSED)
- **Method:** a 16-level log-spaced component tree on the σ1-smoothed native image, with peaks, saddles and prominence.
  - Nuclei must be persistent and, in v2, blob-like; star-like peaks are flagged.
  - Also measured: disconnected companions, a bridge (saddle/peak), and the faint outer envelope's anisotropy and lopsidedness.
- **Novelty:** none of these are HP Wave-12 scalars (CAS/Gini/ellipticity/colour/neighbours) or X58 Wave-4 Fourier/winding descriptors.
- **Synthetic results:**

| Gate | v1 | v2 | Threshold |
|---|---|---|---|
| T1 single → 1 nucleus | 0.67 | **0.83** (the 3-arm spiral splits) | ≥0.9 |
| T2 mergers: detect / sep error / bridge–sep ρ | 1.00 / 0.61 px / −0.93 | same | ≥.9 / ≤3 / ≤−.8 |
| T3 stars | 1.00 | 1.00 | ≥0.8 |
| T4 tidal tail anisotropy ≥2× | 0.00 | **0.00** | ≥0.8 |
| T5 stability | 0.84 | 0.94 | ≥0.9 |

- **Why it is closed:** the faint-tail detector shows no response at all, so it cannot measure the "tidal tail" half of the disturbed-galaxy signature. Bright spiral-arm knots still produce false nuclei.
- **What did work:** the merger, bridge and star components (T2/T3).

## 6. Task D: native-resolution residual (CLOSED)
- **Features:** R = x − bilinear(area-down2(x)). Measured: R energy normalised by the background residual, in the inner/mid/outer support; Hessian ridge strength of R; the tangential fraction; and the fragment count.
- **Control:** background residual std, Laplacian variance and log flux.

| Pair | ΔNLL RESID | ΔNLL NOISE | ΔNLL SHARP | P(R>noise) | P(R>sharp) | AUROC R only | AUROC B |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6v7 (n 535) | −0.0240 | −0.0090 | −0.0069 | 0.25 | 0.19 | 0.687 | 0.946 |
| 0v7 (n 457) | −0.0015 | −0.0065 | −0.0011 | 0.74 | 0.45 | 0.536 | 0.901 |

- **Reading:** the residual carries some standalone 6v7 signal (AUROC 0.69), but nothing on top of the 13b members. Native-resolution detail is already captured, or is unusable at this sample size.

## 7. Resources and temperature
- **Dell:** performance profile. Idle during this wave, at about 50 °C.
- **X58:** GPU at about 50 °C.
- **HP: CPU package reaches 94–96 °C under a single core-saturating Python thread** (feeding the GTX 1050 at ~3.9 GHz turbo). High/critical is 100 °C; the cores themselves read about 72 °C.
  - Changing the power profile (balanced, power-saver) did not reduce turbo under load: power-saver still showed 4.05 GHz and 94 °C. The profile was restored to performance.
  - Hardware/firmware throttling at 100 °C is intact, and nothing was disabled.
  - **Recommendation for the owner:** check the fan and dust and the thermal paste. Optionally cap turbo with `echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo`; this needs sudo, which agents do not have.

## 8. Recommendations
1. Keep 13b deployed. DMS is the only member-level improvement found today (+0.0073 standalone at seed 42). Seeds 43/44 decide whether it is a real effect or noise. Even a positive 3-seed bag would remain an exploratory, non-promoted candidate under the brief's rules, unless the team explicitly decides otherwise.
2. Do not spend more compute on B/C/D. A possible future line is a better S2-robust tracer: deproject inclination first, then trace.
3. Next decision point: ViT-L kernel output plus the DMS 3-seed bag, expected around 02:00.

## Files
- **This folder:** `PREREG.md`, `w6feats.py` (v2) and `w6feats_v1.py`, `qualify_synth_bc.py` with v1/v2 JSON, `qualify_real_d.py`/`.json`, `resid_dev.csv`, `SHA256SUMS`.
- **DMS:** X58 `~/an2dl_dms/` and `~/an2dl_reports/architecture_screen_20261205/backbone_trials/` (`RESULTS.md`, `dms/`).

## 9. Kaggle submissions of each model (user-authorised 2026-12-06 00:16: "Submit any prediction of each model at the end on kaggle with kaggle cli")
- **Method.** Each model's 4 strict-fold models predict all 14,736 test images.
  - The frozen `test_rgb_order.csv` (sha 6bf43dae…) is applied, with the same TTA as the model's OOF predictor.
  - The path is verified against the saved OOF probabilities (DMS: max abs diff 0.0).
  - The new model then replaces exactly the slot it was evaluated in. `combine_w6.py` rebuilds 13b to max abs err 0.0 first.
  - All of these are exploratory submissions of non-promoted candidates. 13b stays the team's selected final unless the team decides otherwise.

| file | slot swap in 13b | labels vs 13b | OOF vs 13b | public |
|---|---|---:|---|---|
| W6-DMS-s42_lp42 | LP s42 → DMS s42 | 78 | +.00185 | 0.8691 (13b 0.8698) |
| W6-LPaux-s42_lp42 | LP s42 → LP-aux s42 | 78 | −.00019 | 0.8693 |
| W6-SigLIP2-s42_ctl | TPU ctl bag → SigLIP2 s42 | 231 | −.00092 | 0.8700 |
| W6-ViTL14-D4-s42-44_ctl | TPU ctl bag → ViT-L/14 bag (12 fold models, D4) | 141 | +.00149 (matched −.00034) | 0.8700 |

### Kaggle ViT-L (`andrevale69/an2dl-vitl`, DINOv2 ViT-L/14, 2×T4, 4.4 h): evaluated with the identical ctl-slot scorer
- **Primary TTA: D4** = (C4 + mirror)/2. It was fixed before scoring, because training used D4 views.
- **Per seed, standalone vs Dell ctl:** +.0055, −.0001, +.0151. Matched blend: −.00097, +.00257, +.00331.
- **Bag:**
  - Standalone .82287 vs Dell ctl .82234.
  - Matched ctl slot **−.00034** (P .45; folds −.0023, −.0048, +.0057, −.0000).
  - Vs 13b **+.00149** (P .78; folds −.0022, −.0072, +.0094, +.0058).
  - Fixed/broken 11/8. It is correct alone on 46 of the 304 13b errors, 10 of which are among the 186 all-five-wrong.
- **C4 variant:** matched −.00081, vs 13b +.00102.
- **Gate FAIL** (seed rule 1/4 folds; bag below +.003).
- Files: X58 `~/an2dl_vitl/dl/vitl_20261206/` (raw), `~/an2dl_vitl/eval/` (D4/C4). Scores: Dell `~/an2dl_vitl_eval/score_vitl_{d4,c4}.txt`.
| W6-DMS-bag-s42-44_lpbag | LP bag s42–44 → DMS bag s42–44 (s43 inferred on Dell bf16; parity vs HP fp16 OOF: max 0.013, argmax 100%) | 161 | +.00056 (matched −.00025) | 0.8685 |
| W6-MaxViT-T-s42_ctl | TPU ctl bag → MaxViT-T s42 | 213 | −.00278 | 0.8676 |

13b (deployed, unchanged): public 0.8698. All six exploratory files failed their OOF gates. The public scores (0.8676–0.8700) are within about ±0.002 of 13b, which is public-split noise, so 13b stays the selected final. Do not select by leaderboard.
