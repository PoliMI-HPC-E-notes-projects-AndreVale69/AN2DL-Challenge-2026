# AN2DL night 2026-12-04/05: corruption replay (Astra 6.2 plan) — final, 08:35 CET

## Status of the plan
- **Step 1, paired corruption replay: done for every 10c member.** On the test-like mixture the deployed 10c blend loses **−0.0019 wF1** (90% CI [−0.0063, +0.0020]), **below the 0.005 decision threshold**. Under Astra's rule no robustness retraining is warranted, and the deployed RGB handling stays as it is.
- **Step 2, tone-robust log-polar ConvNeXt-T arms: trained, and neither passes the promotion gate** (table below). The submissions are unchanged.
- **Submission:** S-next-13c (Dell full-data `ctl` finals in the 50/50 HP6 slot) scored public **0.8687**, below 13b's 0.8698. The final selection stays 13b first, S-next-12 second.

## Protocol
- **Images:** the 2,104 strict development images, folds 1–4, each scored by the fold model that never trained on it. Fold 0 was never read.
- **Variants:** each image is a deterministic, id-seeded copy of the same galaxy, so every variant stays in its fold and safety group:
  - clean;
  - perm: one random non-identity channel order;
  - gamma: log-uniform [0.5, 2];
  - blur: σ 0.75;
  - mixA: the team's `mixture_A`, with identical seeds;
  - mixT, a test-like mixture from the measured prevalences: permutation .32, tone .30, blur .24 (σ .7–.8), saturation .04.
- **Colour policies:**
  - ident: ordinary TTA;
  - soft: the deployed rule (HP6: posterior-weighted orders ≥ .01; ConvNeXt/LP: `soft_conf_tta`) with the frozen six-order posterior;
  - hard: undo the argmax order.
- **Fold models:**
  - ConvNeXt-L/B and LP were re-trained on Kaggle with their weights saved. They agree with the original OOF on 94–97% of argmaxes, with slightly higher weighted F1:
    - B: 0.8298 → 0.8327 (s42) and 0.8305 → 0.8340 (s43);
    - L: 0.8349 → 0.8386, 0.8284 → 0.8423, 0.8365 → 0.8381.
  - Each replay first reproduces the regenerated OOF on clean images: max abs error ≤ 7.6e-4 on Kaggle and 3e-8 on the HP.
- **Dell `ctl` re-run with weights saved:** bit-identical to the original OOF (s42 folds 1–4, max abs 0.0). s43/s44 are still running.

## Results so far: change in weighted F1 against the same member's clean score

| member (bag) | perm none → soft | gamma (soft) | blur (soft) | mixA (soft) | **mixT none → soft** |
|---|---|---|---|---|---|
| HP6 s42 | −0.0604 → +0.0002 | −0.0075 | +0.0006 | −0.0206 | −0.0248 → **−0.0059** |
| LP s42–44 | −0.0659 → −0.0004 | −0.0059 | +0.0008 | −0.0145 | −0.0206 → **−0.0027** |
| ConvNeXt-B s42–43 | −0.0471 → −0.0037 | −0.0036 | +0.0003 | −0.0075 | −0.0150 → **−0.0070** |

- **Channel order:**
  - The deployed soft correction recovers almost all of the permutation loss for HP6 and LP, and most of it for B.
  - K21's fixed-order (hard) correction is indistinguishable from soft averaging: HP6 mixT −0.0059 for both; perm −0.0008 hard vs +0.0002 soft.
- **What remains:** mostly tone (gamma), plus tone/blur interactions with permutation.
- **HP6 mixT decomposition:**
  - permuted images the detector misses contribute −0.0024;
  - images with any gamma contribute −0.0064 (the two overlap).
- **A better colour detector does not help.**
  - A gradient-boosted detector refit with tone/blur/saturation augmentation, out of fold, raised correct undo on permuted images from 0.87 to 0.93 on mixT, and from 0.77 to 0.88 on mixA.
  - Yet HP6 weighted F1 got slightly worse: mixT −0.0009 vs the deployed detector, P 0.25.
  - On the images that only the new detector catches, HP6 is already right 75% of the time either way. The detector fails exactly where colour carries little information.
  - Dropped. On test it would have changed 775 of 14,736 decisions.

## Blend level (deployed 10c; all members replayed; clean wF1 0.85004 vs reference OOF 0.84986)

| variant | none (ordinary TTA) | deployed (soft) | hard (K21 argmax undo) | broken / fixed (deployed) |
|---|---|---|---|---|
| perm | −0.0368 | **−0.0008** | −0.0008 | 6 / 4 |
| gamma | −0.0063 | −0.0059 | −0.0059 | 48 / 35 |
| blur | −0.0029 | −0.0020 | −0.0020 | 22 / 18 |
| mixA | −0.0317 | −0.0108 | −0.0114 | 46 / 23 |
| **mixT** | −0.0097 | **−0.0019** [−0.0063, +0.0020] | −0.0024 | 17 / 13 |

- ConvNeXt-L s42–44 standalone: perm −0.0389 → −0.0021 with soft; gamma −0.0078; mixT −0.0129 → −0.0045. Replay reproduced the regenerated OOF to ≤ 9.3e-4.
- **Colour order is solved by the deployed rule.** The residual is pure tone (gamma −0.0059 even in isolation). The test-like mixture carries tone in only 30% of images, so the realistic cost is about 0.002. Most of the broken images are classes 6 and 7, where every member flips together.
- Soft vs hard (Astra's K21 comparison): soft is equal or better on every variant (mixT −0.0019 vs −0.0024). Keep soft.

## Tone-robust log-polar ConvNeXt-T arms vs matched control (clean strict OOF, LP slot of the 10c blend)

| arm | standalone bag Δ | blend bag Δ | P(Δ>0) | per-seed blend Δ (42/43/44) | gate |
|---|---|---|---|---|---|
| lpaug (CE on corrupted) | +0.0043 | +0.0020 | 0.86 | −0.0001 / +0.0026 / +0.0012 | **fail** (Δ < .003, one seed negative, P < .90) |
| lpcons (CE + JS consistency) | +0.0035 | +0.0012 | 0.73 | +0.0016 / +0.0013 / −0.0014 | **fail** |

- The control is the regen-lp re-run, with the identical recipe minus the photometric augmentation. Standalone wF1: control .8332/.8274/.8327, lpaug .8296/.8328/.8350, lpcons .8290/.8236/.8292.
- lpaug is a mild positive trend but not promotable. Even its full mixT gain could recover at most the −0.0019 blend loss.
- **Their own corruption replay (deployed policy; repro ≤ 6.4e-4):**

| LP slot | standalone gamma | standalone mixT | blend clean | blend mixT Δ | **blend mixT absolute** |
|---|---|---|---|---|---|
| control LP | −0.0065 | −0.0033 | 0.8500 | −0.0019 | **0.8481** |
| lpaug | **+0.0001** | −0.0038 | 0.8521 | −0.0055 | 0.8466 |
| lpcons | −0.0037 | −0.0025 | 0.8513 | −0.0053 | 0.8460 |

  - The augmentation does make the member itself tone-invariant: lpaug's gamma loss drops from −0.0065 to +0.0001.
  - In the blend the gain disappears: on the test-like mixture both arms score *below* the deployed blend in absolute terms (0.8466 and 0.8460 vs 0.8481).
  - The clean gain does not survive corruption. This confirms the no-promotion decision.

## Delivery
- **Dell `ctl` fold weights:** all 12 (s42–44 × folds 1–4) are saved in `~/an2dl_overnight_20261203/k21dell/out_save/`. All 12 OOF CSVs are bit-identical to the originals (max abs 0.0).
- **Kaggle regen fold weights:** ConvNeXt-B (`dl_cnb`), ConvNeXt-L, LP and the tone arms are available as Kaggle kernel outputs. They are all validated against the original OOF.
- The 13b blend replay was not run. It would need a Dell XPU replay of 12 `ctl` models (many hours on power-saver). The 10c result plus K21's identical RGB rule make a different conclusion unlikely.

## Decision
Astra's plan is closed with no change. Final selection stays **13b first, S-next-12 second**. No submission was made after S-next-13c, because nothing passed its gate.

## Addendum 10:50 CET: masked-patch adaptation (MPA) pilot, Astra stages 1–4. NEGATIVE, stopped
- **Pool:** 14,736 test images minus the 7 verified dev→test same-field copies, leaving 14,729 (`~/an2dl_mpa_20261205/pool_ids.csv`, sha 16e3a2fa…). No labels or fold-0 images were read.
- **Adaptation (Dell XPU bf16):**
  - The frozen notebook recipe: teacher = official DINOv2 ViT-B/14; student blocks 10–11 trained.
  - 64 of 256 patches masked (2 central + 2 outer 4×4 tiles); cosine loss on the teacher's patch descriptors.
  - AdamW 1e-5, wd .01, clip 1, batch 32, 922 updates, 29 min.
  - Masked loss .717 → .236.
  - Probe retrieval of the correct image's hidden descriptor 1.9% → 4.1% (chance 1.6%): mostly learned smooth, image-agnostic predictions.
  - `adapted.pth` sha 3f751a86….
- **Classifier:** the K21 `ctl` script unchanged except the initial weights; seed 42, folds 1–4, Dell. The control is Dell `ctl` s42, a bit-identical re-run.
  - The adapted runs end with a higher training loss (.0062–.0077 vs .0025–.0060).

| comparison (n 2,104, folds 1–4) | Δ wF1 | P | per fold | fixed / broken | 0↔7, 6↔7 errors |
|---|---|---|---|---|---|
| standalone | 0.8176 → 0.8148 (−0.0028) | | | | 56→66, 58→60 |
| **13b slot (HP6 + X)/2** | 0.85365 → 0.85030 (**−0.0034**) | 0.05 | −.0033 −.0110 +.0069 −.0056 | 7 / 14 | 58→56, 49→49 |
| replace HP6 | 0.85382 → 0.84528 (−0.0085) | 0.01 | all four negative | 14 / 32 | 53→61, 51→55 |

- **Decision:** the stopping rule fixed before the run (positive overall and in ≥3 of 4 folds) fails, so seeds 43/44 were not run. Final selection unchanged: 13b, S-next-12.
- **Files:**
  - scorer: Dell `~/an2dl_overnight_20261203/score/score_mpa.py`;
  - outputs: Dell `~/an2dl_mpa_20261205/` (`adapt.log`, `adapted.json`, `out/mpa_s42/fold*.{csv,json,pt}`, `score.txt`).
