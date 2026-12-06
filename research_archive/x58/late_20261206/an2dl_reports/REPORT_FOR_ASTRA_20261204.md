# AN2DL: overnight campaign 2026-12-03/04, complete report for Astra (20:45 CET, 2026-12-04)

## Summary
- **Verdict: Review candidate S-next-13b.** It has the best public score, **0.8698** (incumbent S-next-10c 0.8688). In S-next-13b the 0.35 HP6 share of the deployed blend is split in two: half the deployed HP6, half the new K21 `ctl` DINOv2 model. The other 0.65 is unchanged.
- **Out-of-fold (OOF) evidence is mixed.** The 50/50 slot passes the full promotion gate on the Dell run (+0.0039, P 0.97, all 3 seeds positive) but not on the Kaggle TPU run (+0.0021, P 0.84, one seed negative). Across the two machines, 5 of 6 seed runs are positive. Most likely this is variance reduction from more models in the HP6 slot, not a better recipe.
- **Replacing HP6 outright with `ctl` is seed noise.** On Dell the 3-seed bag gives +0.0037 but two of three seeds are negative; on TPU it gives +0.0027 (P 0.82).
- **Priority 1 (adaptive radial scale for compact galaxies) failed** on 3 seeds: −0.0021 in the blend, and the compact class-6 slice did not improve.
- **Other Priority 2 arms add nothing over `ctl`:** full fine-tune with layer-wise decay (`llrd`), and `llrd` + TrivialAugment (`llrdta`). The `llrdta` + label-smoothing arm finished only 2 folds.
- **Questions for Astra:**
  1. Promote the 50/50 slot, given the gate passes on one machine but not the other?
  2. Would bagging all 6 `ctl` seeds (3 Dell + 3 TPU) in the 50/50 slot be the principled final choice?
  3. Which two submissions to select for the private leaderboard?

## 1. Reference, protocol and gate
- **Deployed S-next-10c:** 0.35·HP6 s42 + 0.65·mean(log-polar ConvNeXt-T s42–44, ConvNeXt-B s42–43, ConvNeXt-L s42–44).
  - Public 0.8688. Strict OOF on folds 1–4 is **0.8498566**, replayed and verified (n = 2,104 images, 2,097 safety groups).
  - Fold 0 is sealed and was never used.
- **Variants scored:**
  - (a) the candidate X replaces the HP6 member;
  - (b) the HP6 slot becomes (HP6 + X)/2.
  - The other 0.65 of the blend stays fixed.
- **Statistics:** weighted F1. P is the share of positive draws in a paired, fold-stratified group bootstrap with 2,000 draws.
- **Gate:** at least +0.003 in the deployed blend, positive paired deltas for every seed, P ≥ 0.90, 3 seeds.

## 2. Priority 1: adaptive radial scale for compact galaxies (log-polar ConvNeXt-T). FAILED
- **Grid:** piecewise-linear in log r with anchors (0, 1.5 px), (u0, g) and (1, 128 px).
  - g = clip(r50, R_ref/2, 2·R_ref), where r50 is the image-only half-light radius. S = 2 was frozen before any results.
- **Arms:** `lpr` (adaptive) against `lpx` (matched fixed grid), both on Dell XPU bf16, strict folds 1–4, seeds 42–44.

| comparison (in blend) | ΔF1 | P | per fold | fixed/broken |
|---|---|---|---|---|
| s42 lpr vs lpx | +0.00142 | 0.80 | +.0019 +.0059 −.0021 −.0002 | 7/4 |
| s43 lpr vs lpx | +0.00082 | 0.76 | +.0000 +.0066 −.0014 −.0019 | 3/2 |
| s44 lpr vs lpx | −0.00214 | 0.10 | −.0039 +.0049 −.0038 −.0057 | 3/8 |
| bag lpr vs bag lpx | 0.85005→0.84795, **−0.00210** | 0.14 | −.0015 +.0079 −.0075 −.0074 | 5/10 |
| bag lpr vs deployed LP bag | 0.84986→0.84795, **−0.00191** | 0.18 | −.0054 +.0069 −.0017 −.0073 | 6/11 |

- **Standalone LP bags (weighted F1):** deployed 0.8382, lpx 0.8375, lpr 0.8304.
- **Compact class-6 slice (n = 53):**
  - blend errors went 22→23 against lpx and 23→23 against the deployed LP;
  - standalone errors were 24 vs 24;
  - large class-6 errors (n = 55) rose from 8 to 12 standalone.
- **Confusions:** tight↔loose (6↔7) went 51→49; disturbed↔loose (0↔7) went 56→58.
- **Status:** the final-fit script `final_lpr_20261204/s11lpr.py` is staged and was not run.

## 3. Priority 2: HP6 fine-tuning arms (K21 recipe)
- **Recipe:**
  - Model: DINOv2 ViT-B/14 at 224 px, CLS → LayerNorm → Dropout 0.1 → Linear.
  - Optimizer: AdamW, weight decay 0.01, batch 32, 20 epochs (2 warmup, then cosine), gradient clip 1.0.
  - Augmentation and inference: random C4 views in training, C4 TTA at inference.
- **Arms:**
  - `ctl`: last 6 blocks at lr 3e-5, head at 1e-3.
  - `llrd`: full fine-tune with layer-wise decay, block i at 3e-5·0.8^(11−i).
  - `llrdta`: `llrd` + TrivialAugment.
  - `llrdtals`: `llrdta` + label smoothing 0.1.
- **Runs:**
  - Kaggle TPU v5e-8 (bf16): all arms, seeds 42–44. The TPU outputs include test predictions from each fold model.
  - Dell Intel XPU (bf16): `ctl` seeds 42–44 and `llrd` seed 42 folds 1–2.
  - HP CUDA (FP32): `ctl` seed 42 fold 1, as a cross-machine check.

### 3.1 Results: change in the deployed blend (0.84986), strict folds 1–4, n = 2,104

| run | variant | 3-seed bag | P | per-seed (s42, s43, s44) | gate |
|---|---|---|---|---|---|
| ctl, Dell | (a) replace | +0.0037 (→0.85356) | 0.90 | +.0040, −.0029, −.0015 | FAIL |
| ctl, Dell | **(b) 50/50** | **+0.0039 (→0.85379)** | **0.97** | **+.0038, +.0017, +.0026** | **PASS** |
| ctl, TPU | (a) replace | +0.0027 (→0.85254) | 0.82 | +.0008, −.0021, −.0032 | FAIL |
| ctl, TPU | (b) 50/50 | +0.0021 (→0.85196) | 0.84 | +.0047, +.0021, −.0013 | FAIL |
| llrdta vs HP6, TPU | (a) / (b) | +0.0019 / +0.0023 | 0.73 / 0.85 | (a) −.0039, −.0060, −.0010 | FAIL |
| llrdta vs ctl, TPU matched | (a) / (b) | −0.0008 / +0.0002 | 0.41 / 0.57 | | no gain |
| llrd vs ctl, TPU s42 | (a) / (b) | −0.0005 / −0.0025 | 0.43 / 0.11 | | no gain |
| llrd vs ctl, Dell s42 folds 1–2 | (a) / (b) | −0.0078 / −0.0082 | 0.06 / 0.01 | | worse |

- **Per-fold deltas:**
  - Dell (b) bag: +.0024 +.0040 +.0023 +.0072, all four folds positive; 14 fixed / 6 broken.
  - TPU (b) bag: +.0023 +.0064 −.0015 +.0014.
- **Standalone weighted F1** (HP6 0.8161):
  - Dell ctl: 0.8176 / 0.8157 / 0.8079.
  - TPU ctl: 0.8166 / 0.8101 / 0.8152.
  - TPU llrdta: 0.8163 / 0.8208 / 0.8263.
- **Classes 0, 6 and 7, Dell ctl s42 (a):** class 0 precision 0.579→0.600 and recall 0.414→0.429; class 7 recall 0.775→0.784; class 6 precision 0.811→0.803.
- **Cross-machine check, `ctl` s42 fold 1 (HP vs Dell):**
  - The two runs predict the same label on 91.8% of images.
  - Standalone: HP 0.8007, Dell 0.8080, HP6 0.7855.
  - In the blend (a): +0.0029 on HP, +0.0077 on Dell.
- **Incomplete TPU arms:** `llrd` s43/s44 and `llrdtals` have only 2 folds each, because two TPU workers hit the time limit.
- **Context:** on 2026-12-03, swapping HP6 seed 43 or 44 into the HP6 slot moved the blend by −0.0008 and −0.0057, so single-seed swings of about ±0.004 are expected.

### 3.2 Interpretation
- `ctl` is roughly equal to HP6 standalone. Using it to replace HP6 only adds seed noise.
- Averaging `ctl` with HP6 (variant b) is the most stable effect: +0.002 to +0.004 OOF, positive in 5 of 6 seed runs, and +0.0010 public. This is consistent with variance reduction within the 0.35 slot.
- Full fine-tuning with layer-wise decay, TrivialAugment and label smoothing gave no evidence of improvement on these 2,104 strict images.

## 4. Kaggle submissions (2026-12-04)

| file | test-time formula | labels changed vs 10c | public |
|---|---|---|---|
| S-next-13 | .35·mean(TPU ctl, 12 fold models s42–44) + .65·rest | 402 | 0.8693 |
| **S-next-13b** | **.35·(HP6 + TPU ctl 12 fold models)/2 + .65·rest** | **211** | **0.8698 (best)** |

- **Previous best public scores:** 10c 0.8688, 12 0.8685, 10a 0.8683, 10b 0.8682.
- **Construction:** the deployed 0.65 part was rebuilt exactly from the member files (max abs error 0). Test channel order follows the frozen `test_rgb_order.csv` for `ctl`; the deployed HP6 used selective soft RGB marginalisation.
- **Still running:** Dell final fits of `ctl` s42–44 on the approved 2,979-image population (same as the deployed HP6 final), with test inference, due around midnight. They give two more candidates:
  - `ctl` replacing HP6, from the Dell final fits;
  - the 50/50 slot, from the same fits.
  - Both will be submitted from the X58 server.

## 5. Operations log (relevant to reproducibility)
- **Dell overheating:** at 13:35 another agent session switched the Dell power profile from power-saver to performance. All THERMAL_STOP failures that afternoon came from this: core temperatures of 90–101 °C within 1–3 epochs, even when idle otherwise. Restored to power-saver at 16:34; since then the peak is 87 °C, at about 70 s per epoch for 2,104-image folds.
- **Dell thermal rule:** at 17:20 the user set it to stop only at ≥115 °C, with pauses still from 90 °C. The processor's critical temperature is 110 °C, so its hardware protection acts first.
- **Dell training changes:** the training views are uploaded to the XPU once, and batch gathering and rotation happen on the device with 1 CPU thread. The training trajectory is identical to the previous code (epoch losses match).
- **HP:** stopped after the fold-1 cross-machine check, with the CPU at 99 °C because it was shared with the user's Telegram archiver.
- **Kaggle:**
  - The K21 TPU run started around 13:47 after about 19 h queued, and finished in about 2 h.
  - GPU quota resets 2026-12-05 00:00 UTC.
  - 18 submissions are left today.

## 6. Paths
- **Dell, `~/an2dl_overnight_20261203/`:**
  - Priority 1: `score/score_lpr3.py` → `score/score_lpr3_final.txt`.
  - Gate scorer: `score/score_k21gate.py` (env `K21_OUT`, `K21_ARM`, `K21_BASE`).
  - Scores: `score/k21dell3_score.txt` (Dell), `score/k21tpu_score.txt` (TPU).
  - TPU outputs: `score/kaggle/dl_k21/out/<arm>_s<seed>/fold{1-4}.csv` + `test_fold{1-4}.npy`.
  - Dell OOF: `k21dell/out/ctl_s{42,43,44}/`. Final fits: `k21dell/final/ctl_s*/test.csv` (in progress).
  - Combiner: `k21dell/combine_k21.py "42 43 44" {tpu|dell} {a|b}`. Submissions in `k21dell/submit/`.
- **X58:** submitted CSV at `/home/andre/an2dl_reports/submit/S-next-13b_k21ctl_tpu_b.csv` (md5 f6ed4418…, identical to the Dell copy).
