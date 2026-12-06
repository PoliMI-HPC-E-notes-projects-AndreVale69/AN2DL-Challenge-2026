# Report material: verified benchmarks (state of 6 December 2026)

Every number below comes from an executed notebook in this repository or from the team's Kaggle submission
history (`kaggle competitions submissions an2dl2627`, read on 6 Dec 2026). This file replaces the result
placeholders of [the older outline](opus_academic_report_outline.md); the template structure it describes
(§1 Dataset, §2 Pre-processing, §3 Experiments log with *Variant / Offline / Public LB* tables, appendix) still holds.

Protocol labels used in the tables (say which one in every caption, never mix them silently):

* **strict OOF**: out-of-fold weighted F1 on the 2,104 strict development images (folds 1–4, group-safe, fold 0 sealed);
  recomputed in `src/final/07_final_ensembles.ipynb`.
* **dev OOF (Nov 25–26)**: the earlier development protocol (2,985 clean images, older grouping), as recorded in the
  submission description at the time.
* **VAL-CLEAN**: the clean validation fold of notebooks `src/06`–`08` (first week).

## 1. Do our files match what Kaggle scored?

Yes. Both final files were traced from the upload to the repository:

| Final submission | Uploaded (UTC) | Original file on disk | sha256 | Same as `src/final/submissions/` and as rebuilt by notebook 07 |
|---|---|---|---|---|
| `S-next-12.csv` | 2026-12-02 04:24:18 | HP, written 04:24:06 UTC (12 s before the upload) | `7aab07ae…` | yes, byte-identical |
| `W6-ViTL14-D4-s42-44_ctl.csv` | 2026-12-06 01:55:42 | X58 `an2dl_submit_w6/`, written 01:55:40 UTC (2 s before) | `dd098ed9…` | yes, byte-identical |

Public leaderboard: **0.8685** (S-next-12) and **0.8700** (W6-ViTL14). The private score is not available yet
(it appears at the end of the challenge).

## 2. How reliable are the numbers?

**Strict OOF predicts the public leaderboard well for the big steps.** We have 10 submissions with a strict OOF
score, from a single HP6 at 0.825 public up to the finals (`src/final/08_report_benchmarks` §1, figure
`fig_oof_vs_public`). Across them:

* Pearson r = 0.993 (Spearman 0.89);
* the public score is always *higher*: +0.0149 on average, range +0.009 to +0.019.

The gap has known causes:

* the final fits use all 2,979 images, while each OOF fold model saw only about 1,580;
* the final members are seed-bagged.

So the OOF scores are a conservative estimate, not an optimistic one.

**It cannot rank the top candidates.** The five candidates with strict OOF ≥ 0.85 span only 0.850–0.854 OOF and
0.867–0.870 public. Their OOF and public rankings are unrelated (Spearman 0.10).

Two estimates show why (approximate, since we do not know the size of the public split):

* the public score of a single file has a standard error of about 0.004–0.005 (30–50% of 14,736 images, error rate about 13%);
* for the two finals, which differ on 329 labels, the paired standard error of the difference is about 0.002.

The public gap between them (0.0015) is about one standard error. The paired group bootstrap on OOF gives
the same answer: +0.0013, 95% CI [−0.0034, +0.0060], P(W6 better) = 0.70. **Expect the private leaderboard to
land around 0.86–0.87 for both, possibly in the opposite order.**

**The first week did not generalise.** The early validation used only clean images, but the test set contains
images with permuted colour channels (about 30%), so it was too optimistic. This is the motivation for the strict
protocol and the channel-order correction.

| Submission | Offline | Public | Gap |
|---|---|---|---|
| HGB on features (`src/06`) | VAL-CLEAN 0.620 | 0.5741 | −0.046 |
| CNN 3 seeds, 80 epochs (`src/08`) | VAL-CLEAN 0.745 | 0.6661 | −0.079 |

Notebook 08 already shows the issue: on all validation images (VAL-ALL) the single seeds score 0.55–0.58, close
to the public score.

**The results are reproducible beyond the submitted files**, as shown by notebooks `src/final/01`–`06`:

* re-running each submitted checkpoint with the delivered code reproduces its test probabilities;
* re-training each seed-42 member gives the same predictions on about 90–96% of test images, which is the same
  level of agreement as between two different seeds of that member;
* swapping in all re-trained members changes 1–1.2% of the final labels (agreement 0.990 for S-next-12 and
  0.988 for W6).

## 3. Tables to put in the report

### 3a. Development path (§3 Experiments log, chronological)

The public score is from Kaggle. The offline score is as recorded at submission time, with its protocol.

| Exp. | Variant | Offline | Public LB |
|---|---|---|---|
| E01 | Hand-crafted features + HistGradientBoosting (`src/05`–`06`) | VAL-CLEAN 0.620 | 0.5741 |
| E02 | Small CNN from scratch, 80-epoch cosine, D4 TTA, 3 seeds (`src/07`–`08`) | VAL-CLEAN 0.745 | 0.6661 |
| E03 | EfficientNetV2-S transfer, final stage fine-tuned, 3 seeds, D4 TTA | dev OOF 0.7185 | 0.7074 |
| E03 | Shared-C4 rotation-invariant CNN (584k params) | dev OOF 0.7367 | 0.7365 |
| E04 | DINOv2 ViT-B/14, last 2 blocks fine-tuned, C4 TTA | dev OOF 0.7856 | 0.7846 |
| E04 | DINOv2 ViT-B/14, last 6 blocks (**HP6**) | strict OOF 0.8161 | 0.8250 |
| E05 | DINOv3 ConvNeXt-T, last 2 stages | strict OOF 0.8111 | 0.8198 |
| E05 | HP6 + ConvNeXt-T (50/50) | strict OOF 0.8267 | 0.8372 |
| E06 | Selective channel-order correction extended to HP6 (S-next-6 → 6b) | OOF on permuted images +0.0185 | 0.8519 → 0.8552 |
| E06 | 0.35·HP6 + 0.65·ConvNeXt-T full fine-tune, 5 seeds (S-next-7) | strict OOF 0.8367 | 0.8559 |
| E07 | + ConvNeXt-B and -L families (S-next-9d) | strict OOF 0.8466 | 0.8646 |
| E07 | log-polar ConvNeXt-T replaces ConvNeXt-T (10c) | strict OOF 0.8499 | 0.8688 |
| E08 | **S-next-12**: + log-polar ConvNeXt-L | strict OOF **0.8521** | **0.8685** |
| E08 | **W6-ViTL14**: HP slot = mean(HP6, DINOv2 ViT-L bag) | strict OOF **0.8535** | **0.8700** |

### 3b. Final members (strict OOF weighted F1, `07_final_ensembles` §1)

| Member | Backbone / input | Seeds | Per seed | Seed bag |
|---|---|---|---|---|
| HP6 | DINOv2 ViT-B/14, last 6 blocks | 42 | 0.8161 | 0.8161 |
| LP | DINOv3 ConvNeXt-T, log-polar | 42–44 | 0.8401 / 0.8271 / 0.8310 | 0.8382 |
| B | DINOv3 ConvNeXt-B | 42–43 | 0.8298 / 0.8305 | 0.8339 |
| L | DINOv3 ConvNeXt-L | 42–44 | 0.8349 / 0.8284 / 0.8365 | 0.8408 |
| LPL | DINOv3 ConvNeXt-L, log-polar | 42–44 | 0.8303 / 0.8459 / 0.8355 | 0.8417 |
| ViT-L | DINOv2 ViT-L/14, last 12 blocks, D4 TTA | 42–44 | 0.8231 / 0.8156 / 0.8229 | 0.8229 |

Points to make in the text:

* Seeds of the same recipe differ by up to 0.016 (LPL: 0.8303 vs 0.8459), so a single-seed difference below about 0.01 means nothing.
* Bagging seeds adds +0.002 to +0.008 over the per-seed mean.

### 3c. Ensemble ablation, one change per row (`07` §2)

| Step | Strict OOF wF1 | Macro F1 | Errors / 2,104 | Public LB |
|---|---|---|---|---|
| HP6 alone | 0.8161 | 0.8034 | 381 | 0.8250 |
| 10c: 0.35·HP6 + 0.65·mean(LP, B, L) | 0.8499 | 0.8342 | 308 | 0.8688 |
| S-next-12: + LPL | 0.8521 | 0.8370 | 304 | 0.8685 |
| 13b: HP slot + second ViT-B bag | 0.8520 | 0.8369 | 304 | 0.8698 |
| W6-ViTL14: ViT-B bag → ViT-L bag | 0.8535 | 0.8363 | 301 | 0.8700 |

Paired group bootstrap (2,000 resamples of safety groups, `07` §3):

| Comparison | Δ | 95% CI | P(Δ > 0) |
|---|---|---|---|
| S-next-12 vs HP6 alone | +0.0360 | [+0.0257, +0.0464] | 1.00 |
| S-next-12 vs 10c | +0.0023 | [−0.0017, +0.0063] | 0.87 |
| W6-ViTL14 vs 13b | +0.0015 | [−0.0024, +0.0056] | 0.77 |
| W6-ViTL14 vs S-next-12 | +0.0013 | [−0.0034, +0.0060] | 0.70 |

Message: the ensemble is clearly better than any single model (+0.036). The last refinements are within noise.
None passed our pre-declared promotion rule (P ≥ 0.9 and Δ ≥ +0.003). This is why we chose two different final
files.

### 3d. Per-class weakness (S-next-12 OOF; good for the limitations paragraph)

| Class | F1 | Support |
|---|---|---|
| 0 Spaghetti (disturbed) | **0.487** | 133 |
| 7 Riccioli (loose spiral) | 0.759 | 324 |
| 6 Fusilli stretti (tight spiral) | 0.800 | 211 |
| 4 Penne (cigar) | 0.817 | 38 |
| 1, 2, 3, 5, 8, 9 | 0.86–0.95 | — |

Of the 304 errors of the 13b ensemble, 186 are misclassified by *every* member family. These are probably
ambiguous or mislabelled images, a floor that more ensembling cannot fix.

### 3e. Negative or neutral results worth one line each (public LB, from Kaggle)

| Idea | Result |
|---|---|
| Swap labels 2↔3 / 5↔6 on bright-sky test images (grey-copy hypothesis) | 0.8413 → 0.8383 / 0.8312 (worse) |
| Normalised geometric instead of arithmetic averaging | 0.8407 vs 0.8413 |
| Temperature + class-bias head edit fitted on OOF (S-next-14) | nested OOF +0.0015 (P 0.80); public 0.8694 vs 0.8698 |
| MaxViT-T, SigLIP2-B/16 in the HP slot | OOF −0.003 / −0.001; public 0.8676 / 0.8700 |
| Dense morphology supervision, auxiliary 0/6/7 loss on LP | OOF within ±0.002; public 0.8685–0.8693 |
| Strong CNN from scratch (E06f, 200 epochs) | public 0.7974, far below pretrained backbones |

## 4. Additional benchmarks (`src/final/08_report_benchmarks.ipynb`)

All are computed on the stored strict OOF predictions; nothing was retrained. **Two of them contradict what we
assumed, and the report should say so.**

**Slot weight (§3, `fig_weight_sweep`).**

| ViT-slot weight w | 0 | 0.2 | 0.35 (used) | 0.5 | 1 |
|---|---|---|---|---|---|
| S-next-12 OOF | 0.8543 | 0.8541 | 0.8521 | 0.8434 | 0.8161 |
| W6-ViTL14 OOF | 0.8485 | 0.8527 | 0.8535 | 0.8504 | 0.8283 |

* In S-next-12 the four ConvNeXt bags already carry the ensemble. On OOF, HP6 adds nothing measurable: the
  ConvNeXt bag alone scores 0.0021 *higher* than S-next-12 (S-next-12 − bag: 95% CI [−0.010, +0.006], P = 0.29).
* In W6 the ViT slot (HP6 + ViT-L) does help: +0.005 over w = 0.
* We should not re-tune w. Choosing w on 3 folds and scoring on the 4th gives *less* than the fixed 0.35
  (0.8494 vs 0.8521, and 0.8517 vs 0.8535), because the best w moves from fold to fold.
* Honest sentence for the report: w = 0.35 was fixed early by nested selection and kept, not re-tuned.

**Leave one member out (§4, `fig_leave_one_out`).** Change in OOF when one member is removed:

| Ensemble | Remove HP6 | Remove ViT-L | Remove LP | Remove B | Remove L | Remove LPL |
|---|---|---|---|---|---|---|
| S-next-12 | +0.0021 | — | −0.0041 | −0.0011 | +0.0010 | −0.0023 |
| W6-ViTL14 | −0.0030 | −0.0036 | −0.0072 | +0.0006 | −0.0014 | — |

The log-polar members (LP, LPL) are the most useful ones: they are the most *different* views.

**Seed bagging (§5, `fig_seed_bagging`).** Mean OOF over all bags of k seeds:

| Member | 1 seed | 2 seeds | 3 seeds |
|---|---|---|---|
| L | 0.8333 | 0.8411 | 0.8408 |
| LP | 0.8327 | 0.8384 | 0.8382 |
| LPL | 0.8372 | 0.8413 | 0.8417 |
| ViT-L | 0.8206 | 0.8245 | 0.8229 |

* The gain is reached at 2 seeds.
* Whole ensemble from only the seed-42 models: S-next-12 0.8506 (vs 0.8521), W6 0.8516 (vs 0.8535).

**Diversity (§6, `fig_error_overlap`, `fig_per_class_f1`, `fig_confusion_snext12`).**

* Error-set overlap (Jaccard) is 0.46–0.51 between the ViTs and the log-polar models, and 0.74 between B and L.
  That is the quantitative argument for the log-polar view.
* 172 of the 304 S-next-12 errors are wrong for all six members; 57 of them are class 0.
* Largest confusions:
  * 0 → 7: 24% of class 0;
  * 4 → 3: 13%;
  * 6 → 7: 13%;
  * 0 → 3: 12%.

**Calibration (§7, `fig_calibration`).**

* ECE of the members: HP6 0.107, ViT-L 0.089, ConvNeXt bags 0.055–0.070.
* ECE of the ensembles: S-next-12 0.035, W6 0.034.
* Probability averaging therefore also removes most of the over-confidence; no post-hoc calibration was used.

**Bootstrap summary (§8, `fig_bootstrap`).** The ConvNeXt bag vs HP6: +0.038 [+0.025, +0.051]. The other rows
are as in 3c.

**Channel-permuted test images (§9).** The 4,522 corrected images are *not* harder for the models:

| Test images | HP6 vs ConvNeXt agreement | S-next-12 vs W6 agreement | Mean confidence |
|---|---|---|---|
| Corrected images | 0.892 | 0.978 | 0.887 |
| Other test images | 0.884 | 0.977 | 0.872 |

The predicted class shares on the test set are within about 1.5 points of the clean training prior; class 7 is
slightly over-predicted (0.16 vs 0.148).

## 5. Figures (`docs/report/figures/`, vector PDF + PNG preview; pick 2–3 for 3 pages)

| File | Width | Use |
|---|---|---|
| `fig_data_examples` | full | §2 pre-processing: clean / grey copy / overlay / blank / permuted test image before and after correction |
| `fig_development_path` | full | §3 opening: public score of all 50 submissions, labelled milestones |
| `fig_oof_vs_public` | column | §3 closing: offline vs public agreement and the constant gap |
| `fig_weight_sweep`, `fig_leave_one_out`, `fig_seed_bagging` | column / full / column | final ensemble experiment |
| `fig_per_class_f1`, `fig_confusion_snext12`, `fig_error_overlap`, `fig_calibration`, `fig_bootstrap` | full / column | limitations; appendix "Additional material" |

Suggested for the 3 pages: `fig_data_examples`, `fig_development_path` and `fig_oof_vs_public`. Put the rest in
the appendix.

## 6. Figures worth the space (earlier notes)

1. Pre-processing (§2): one row with a clean image, its grey copy, an overlay, and a channel-permuted test image
   before and after correction. All of them are in `src/final/00_data_preparation`.
2. Strict OOF vs public LB scatter (the 9 points of §2): it shows both the strong agreement and the constant gap,
   and replaces a paragraph of text.
3. Optional: per-class F1 of HP6, the ConvNeXt bag and the ensemble, to show complementarity.

## 7. Still needed from the team

* the Overleaf template source (structure and page limit are fixed);
* member names, IDs, e-mails and contributions ([TEAM_CONTRIBUTIONS.md](TEAM_CONTRIBUTIONS.md));
* exact AI-tool versions per member ([AI_EXTERNAL_TOOLS.md](AI_EXTERNAL_TOOLS.md)).
