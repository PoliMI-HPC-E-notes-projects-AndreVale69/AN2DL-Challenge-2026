# Backbone trials in the 13b `ctl` slot — 2026-12-05

Two new backbones, each tested in place of the 17.5% `ctl` component of 13b. The blend formula was fixed before any results: `.35·(HP6 + X)/2 + .65·(LP s42–44 + B s42–43 + L s42–44)/3`. The run used seed 42 on strict folds 1–4 (2,104 images; fold 0 was never read). The comparison baseline is the Dell `ctl` run with the same seed, which has the same data split, rng draws, update budget, C4 views and C4 TTA.

| | SigLIP 2 B/16 (Dell XPU bf16) | MaxViT-T (HP GTX 1050 fp16) |
|---|---:|---:|
| Weighted F1 alone (Dell `ctl` s42: 0.81765) | 0.77637 | 0.76907 |
| **Matched slot Δ vs Dell `ctl`** (0.85365) | **−0.00261**, P 0.18 | **−0.00447**, P 0.06 |
| Per-fold Δ (folds 1–4) | −.0039 / +.0009 / −.0021 / −.0055 | −.0054 / −.0072 / +.0026 / −.0076 |
| Fixed / broken | 13 / 18 | 13 / 22 |
| Δ vs deployed 13b (0.85196) | −0.00092 | −0.00278 |
| Disturbed↔loose (0↔7), tight↔loose (6↔7) vs 13b | 57→57, 49→52 | 57→57, 49→54 |
| Correct alone on 13b's 304 errors (all five members wrong: 186) | 57 (21) | 58 (23) |
| Seed-advance rule (Δ>0 and ≥3/4 folds positive) | **FAIL** | **FAIL** |

The Dell `ctl` run itself is correct alone on 8 of the 186 images that all five members miss.

**Conclusion:** both new backbones reproduce the CLIP-B/32 pattern. Each is correct on roughly 20 of the galaxies that every current member misses. But each is 4–5 points weaker in weighted F1 alone, so at a 17.5% weight it breaks more predictions than it fixes. Neither was replicated on seeds 43–44, and no Kaggle quota or submission was used. 13b stays first and S-next-12 second.

## Follow-up: auxiliary loss for disturbed / tight / loose spirals on the log-polar ConvNeXt-T (Astra's proposal, 20:10)

`lpa` keeps the k11 log-polar recipe and adds `0.5 × CE3`. CE3 comes from a `Linear(768,3)` head on the pooled feature, uses only training images labelled 0, 6 or 7, and updates the encoder. Prediction uses only the ordinary 10-class head. The `lpc` control builds and evaluates the same auxiliary head but gives its loss weight 0, so it has the same initialization, batches, views and dropout draws. Training ran on Dell XPU bf16 with seed 42 on strict folds 1–4. Only LP slot 42 is swapped inside the deployed 13b formula. Fold-1 sanity check: `lpc` scores 0.805 against 0.800 for the earlier Dell `lpx`, and the two agree on 95.5% of argmax predictions.

| | `lpa` vs `lpc` (matched) | `lpa` vs 13b |
|---|---:|---:|
| Weighted F1 alone | 0.82575 vs 0.83293 (−0.0072) | deployed k11 s42: 0.84014 |
| Blend Δ | **−0.00116**, P 0.15 | −0.00019, P 0.47 |
| Per-fold Δ | −.0061 / +.0018 / −.0024 / +.0018 | −.0040 / +.0018 / −.0005 / +.0019 |
| Fixed / broken | 2 / 4 | 6 / 6 |
| Errors in classes 0/6/7, elsewhere | 193→196, 109→108 | 194→196, 110→108 |
| 0↔7, 6↔7 | 57→57, 50→51 | 57→57, 49→51 |
| Seed-advance rule | **FAIL** (2 of 4 folds positive) | |

The auxiliary objective made the member weaker on its own and did not reduce the confusions it targeted. Seeds 43–44 were not run. Files are in `lpaux/` (code, logs, OOF CSVs, scores). Operational notes: Dell was switched to the performance power profile at 20:15, and the software thermal governor was removed. The first `lpa` fold-1 process still carried the old governor, aborted on repeated readings above 90 °C, and was resumed from its epoch-6 checkpoint with the optimizer and RNG state restored.

## Follow-up 2: Dense Morphology Supervision (DMS, Deep Research H1), 21:00–23:00

**Targets** (`dms/dms_targets.py`) are label-free and computed in the exact k11 log-polar frame. There, a logarithmic spiral is a straight line whose slope is the pitch angle. The pipeline removes each row's median to drop the axisymmetric light, then runs a multiscale Hessian ridge detector. Each location gets a doubled-angle orientation, a ridge strength and a 6 px continuation (local resultant length). The targets are pooled to the 28×28 `stages[1]` grid.

**Gates:**
- **Synthetic tests (T1–T4): PASS.** Median pitch errors were 0.1–9.5° over pitches of 10–40°, with high pitches underestimated. Armless look-alikes scored at most 0.033× the spirals' arm evidence; this fixes the 0.99 smooth-disc coherence Astra found. Blur added 1.5° of error and a 3 px offset added 2.8°. Mirroring flipped handedness in 100% of cases.
- **Real-data conditional-NLL gate: FAIL, run anyway as a pre-labelled exploratory override.** Geometry alone reached AUROC 0.80 (6v7) and 0.81 (0v7), and 0.72 and 0.77 after regressing out brightness, size and shape. But added as stacked scalars on top of the 13b OOF probabilities it gave ΔNLL −0.005 and −0.008.

**Pilot design:** `dms` uses CE + 0.15·L_orient + 0.05·L_ridge + 0.05·L_cont through a training-only head Conv1×1(192→64)→GELU→Conv1×1(64→4). The `dmc` control evaluates the same head with weight 0. The recipe is otherwise k11 LP. Matched pairs ran on Dell XPU (seed 42), HP GTX 1050 (seed 43) and X58 GTX 1050 Ti (seed 44); seeds 43–44 were speculative.

**Seed 42 (Dell), LP slot 42 swapped inside 13b:**

| | `dms` vs `dmc` (matched) | `dms` vs 13b |
|---|---:|---:|
| Weighted F1 alone | **0.84135 vs 0.83405 (+0.0073)** | deployed k11 s42: 0.84014 |
| Blend Δ | +0.00085, P 0.76 | +0.00185, P 0.96 |
| Per-fold Δ | +.0018 / +.0018 / −.0002 / −.0002 | +.0058 / +.0017 / −.0002 / .0000 |
| Fixed / broken | 4 / 2 | 5 / 1 |
| 0↔7, 6↔7 | 57→56, 49→48 | 57→56, 49→48 |
| Macro F1 | 0.8375 → 0.8395 | 0.8369 → 0.8395 |
| Seed-advance rule | **FAIL (2/4 folds positive)** | |

This is the first intervention today that clearly improves a member on its own. It is net positive against both references, but it does not meet the predeclared rule, and one LP seed is only about 7% of the 13b blend. Seeds 43–44 continue as descriptive evidence only and cannot promote this candidate.

## Recipes (predeclared in the script docstrings)
- **SigLIP 2:** official `google/siglip2-base-patch16-224` (Apache-2.0, sha256 6129233…), loaded through a dependency-free PyTorch port (`siglip/siglip_vit.py`). Parity with the transformers 4.57.1 `SiglipVisionModel`: max abs difference 2.9e-6 on the pooled output and 0 on the tokens. Native preprocessing: bilinear 224, mean = std = 0.5. Training: last 6 of 12 blocks, `post_layernorm` and the MAP pooling head at 3e-5, new head at 1e-3, AdamW with weight decay .01, batch 32, 20 epochs, 2-epoch warmup plus cosine schedule.
- **MaxViT-T:** torchvision `IMAGENET1K_V1` weights, full fine-tune at 5e-5 for the backbone and 1e-3 for the head, AdamW with weight decay .05, effective batch 32 (2 × 16; batch 32 runs out of memory on 4 GB, and batch 16 peaks at 3.1 GB), ImageNet normalisation, bicubic 224, fp16 with GradScaler. About 150 s per epoch, roughly 52 min per fold. GPU peak 70 °C with no thermal pauses.

## Locations
- Dell `~/an2dl_siglip/` holds the code, the out/sig_s42 directory (including the trainable-weight `fold*.pt` files) and the scorer `score.sh ARM_ROOT ARM SEEDS`.
- HP `~/an2dl_maxvit/` holds the code, its own venv (torchvision 0.29.1 on top of the HP project's torch 2.14.1) and `out/mxv_s42` with the weights.
- This folder holds the code, the OOF CSVs and JSONs, and the scores. Model weights are not copied here.
