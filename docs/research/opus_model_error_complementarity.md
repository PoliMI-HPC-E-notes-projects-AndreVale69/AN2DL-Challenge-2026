# Model error and complementarity analysis (development OOF only)

Date: 2026-11-25. Script: `tests/t13_error_complementarity.py`. Tables: `complementarity/*.csv`, `complementarity/summary.json`.

**Scope and safeguards:**
- Only complete, fixed-schedule, out-of-fold development predictions for the 2,382 conservative-clean images of folds 1–4. Every member's IDs, labels and folds were checked against manifest v1.
- No fold 0, no test predictions, no leaderboard.
- Nothing is fitted: no weights, thresholds or specialists.
- The only combination shown, **EQ3** = equal-probability mean of HP3, DELL and X58, is *pre-specified* and used to describe rescue/harm, not to select anything.
- All numbers are descriptive and share the development data used to build these models.

**Members:**

| Member | Description | Source |
|---|---|---|
| HP3 | DINOv2-B, last block + CLS, C4, seeds 42/43/44 mean | `received_wave3_final_20261125` (arrived 19:27) |
| HP1 | the same, seed 42 | |
| HP2B | two-block variant, seed 42 | promoted after fold-4 screening, so its OOF includes its screening fold |
| DELL | EfficientNetV2-S, 3 seeds, D4 | |
| X58 | Shared C4 CNN, seed 42 | fold 3 arrived 19:21, so **complete four-fold X58 OOF is now available** (folds 1–3 from wave-2 bundles, fold 4 from the wave-1 bundle; identical configuration: multiview, 80 epochs, 128 px, seed 42) |
| PHYS | 36-feature logistic | |

## 1. Overall

| Member | Weighted F1 | Macro F1 (10) | Accuracy | Fold 1 / 2 / 3 / 4 |
|---|---|---|---|---|
| HP3 | 0.7742 | 0.7612 | 0.7792 | 0.756 / 0.773 / 0.783 / 0.785 |
| HP1 | 0.7728 | 0.7584 | 0.7783 | 0.755 / 0.779 / 0.774 / 0.782 |
| HP2B | 0.7856 | 0.7705 | 0.7888 | 0.773 / 0.788 / 0.779 / **0.800** |
| DELL | 0.7185 | 0.6971 | 0.7242 | 0.689 / 0.717 / 0.726 / 0.739 |
| **X58 (complete OOF, new)** | **0.7367** | 0.7068 | 0.7469 | 0.698 / 0.761 / 0.745 / 0.737 |
| PHYS | 0.5913 | 0.5659 | 0.5999 | 0.587 / 0.601 / 0.589 / 0.586 |
| EQ3 (pre-specified) | 0.7914 | 0.7734 | 0.7997 | 0.766 / 0.795 / 0.793 / 0.810 |

- X58's complete OOF (0.737) is close to its fold-4 value (0.737), so the fold-4 number was not unusually favourable *for X58*. The earlier fold-4 three-family claim (0.808) is still optimistic relative to EQ3's four-fold 0.791 (see the F02 caveat in REVIEW.md).
- HP2B is the best single member, but it was promoted on a fold-4 screen. Its 4-fold OOF is partly selection-contaminated.

## 2. Per-class F1

| Class | n | HP3 | DELL | X58 | PHYS | EQ3 |
|---|---|---|---|---|---|---|
| 0 disturbed | 145 | **0.345** | 0.274 | 0.230 | 0.230 | 0.333 |
| 1 merging | 248 | 0.807 | 0.770 | 0.775 | 0.608 | 0.833 |
| 2 round smooth | 355 | 0.879 | 0.856 | 0.879 | 0.717 | 0.898 |
| 3 in-between smooth | 270 | 0.864 | 0.794 | 0.867 | 0.652 | 0.879 |
| 4 cigar | 43 | 0.786 | 0.643 | 0.640 | 0.418 | 0.779 |
| 5 barred spiral | 274 | 0.788 | 0.679 | 0.743 | 0.495 | 0.798 |
| 6 unbarred tight | 247 | 0.696 | 0.651 | 0.698 | 0.523 | 0.744 |
| 7 unbarred loose | 356 | **0.621** | 0.569 | 0.616 | 0.477 | 0.667 |
| 8 edge-on no bulge | 190 | 0.908 | 0.863 | 0.801 | 0.777 | 0.891 |
| 9 edge-on bulge | 254 | 0.920 | 0.872 | 0.819 | 0.762 | 0.913 |

Paired group-bootstrap per-class differences (1,000 reps, unadjusted for 30 comparisons; `per_class_contrasts.csv`):
- **DELL − HP3:** negative for every class. The 95% CI excludes 0 for classes 3, 4, 5, 6, 7, 8, 9; largest for barred spiral (−0.109 [−0.153, −0.069]) and cigar (−0.143).
- **X58 − HP3:** about 0 on smooth (2, 3) and spiral-tightness classes (6, 7). Clearly negative on **edge-on 8 (−0.107 [−0.153, −0.065]) and 9 (−0.101 [−0.136, −0.067])**, cigar (−0.146) and disturbed (−0.115).
- **DELL − X58:** DELL better on edge-on 8/9 (+0.06 / +0.05, CIs exclude 0). X58 better on in-between smooth (+0.073), barred spiral (+0.064) and unbarred loose (+0.047).

**Pattern** (descriptive; causes are hypotheses):
- The from-scratch, rotation-invariant X58 at 128 px with noise-normalised asinh input **matches the transformer on smooth and spiral-arm classes but loses edge-on bulge/no-bulge and cigar distinctions**. These depend on thin, high-aspect structures and a compact central bulge. Hypothesis: 2× downsampling and the asinh stretch reduce that detail.
- The ImageNet CNN (DELL) is weaker than DINOv2 on almost every class, most on barred spirals: the bar is a subtle linear feature in the disc centre. It is complementary to X58 on edge-on classes.
- A blanket "convolutional vs transformer" statement is **not** supported: the CNN-family differences depend on input resolution, pretraining and invariance at least as much as on architecture.

## 3. Confusion structure (HP3 counts; rows = label, columns = prediction)

```
      0    1    2    3   4    5    6    7    8    9
0    41   12   11   17   2   10    3   43    2    4
1     4  199   11    5   0    5    1   19    1    3
2     7    7  317    5   0    3   11    4    0    1
3     6    5    7  241   4    0    1    6    0    0
4     2    0    0    3  33    0    0    0    3    2
5     5    3    3    3   0  215   13   27    4    1
6     2    0   11    8   0    7  168   49    2    0
7    25   18    6    5   1   26   39  229    4    3
8     1    0    0    0   0    1    0    2  177    9
9     0    1    0    1   1    5    0    3    7  236
```

X58's matrix (`confusion_X58.csv`) differs mainly in **8→9 = 32** (HP3: 9) and 9→8 = 17, plus cigar→edge-on/bulge.

## 4. The requested difficult distinctions

Symmetric confusion rate = (C[a,b] + C[b,a]) / (n_a + n_b) (`difficult_pairs.csv`). "All 3" = images confused within the pair by HP3, DELL and X58 simultaneously.

| Pair | n | HP3 | DELL | X58 | PHYS | EQ3 | All 3 | Any |
|---|---|---|---|---|---|---|---|---|
| 0/1 disturbed vs merging | 393 | 0.041 | 0.061 | 0.051 | 0.031 | 0.038 | 1 | 44 |
| 2/3 round vs in-between smooth | 625 | 0.019 | 0.032 | 0.013 | 0.061 | 0.010 | 5 | 26 |
| 5/6 barred vs unbarred tight | 521 | 0.038 | 0.054 | 0.054 | 0.154 | 0.033 | 6 | 55 |
| **6/7 tight vs loose spiral** | 603 | **0.146** | 0.148 | 0.123 | 0.139 | 0.121 | **30** | 148 |
| 5/7 barred vs unbarred loose | 630 | 0.084 | 0.149 | 0.098 | 0.143 | 0.073 | 13 | 155 |
| 8/9 edge-on without vs with bulge | 444 | 0.036 | 0.070 | **0.110** | 0.095 | 0.047 | 7 | 69 |

Observations:
- **Tight vs loose spiral (6/7) is the hardest separable pair for every family (12–15%)**, with 30 images confused by all three. The class boundary is a continuous property (arm winding), so label ambiguity is plausible. No architecture fixes it, and EQ3 only reduces it to 12%.
- **Barred vs unbarred loose (5/7):** DELL fails most (15%). Transformers detect the bar better.
- **Round vs in-between smooth (2/3)** is *easy* on clean data (1–3%). It is the grey-copy swap pair, which matters for label hygiene, not for clean-data classification.
- **Disturbed vs merging (0/1)** is not the main class-0 problem. The real problem is below.

**Class 0 (disturbed) is the dominant failure mode.**
- HP3 recall is 41/145 = 0.28.
- Class-0 images are predicted as unbarred loose (7) in 43–50 cases per family, and as smooth (2/3) in 28–32 cases.
- Conversely, 25 of HP3's unbarred-loose images are predicted as disturbed.
- Disturbed is a heterogeneous "everything irregular" class, and all models collapse it into the nearest regular morphology.

## 5. Error correlation, rescue and harm

| Pair | Disagreement | Error φ | Both wrong | Same wrong label | A wrong, B right | B wrong, A right |
|---|---|---|---|---|---|---|
| HP3–DELL | 0.229 | 0.505 | 368 | 270 | 158 | 289 |
| HP3–X58 | 0.242 | **0.444** | 324 | 228 | 202 | 279 |
| DELL–X58 | 0.260 | 0.455 | 377 | 264 | 280 | 226 |
| HP3–HP2B | 0.114 | 0.739 | 409 | 349 | 117 | 94 |
| HP3–PHYS | 0.392 | **0.315** | 363 | 182 | 163 | 590 |

- Errors among the three deep families are moderately correlated (φ ≈ 0.44–0.51). HP3 and X58 are the most complementary deep pair; HP1 and HP2B are near-duplicates (φ 0.74).
- Per image: 0 of 3 families wrong for 1,401 images, 1 of 3 for 440, 2 of 3 for 277, and all 3 for 264 (164 of these with the *same* wrong label). The "any family right" oracle accuracy is 0.889, against 0.800 for EQ3, so the remaining complementarity is limited.
- **EQ3 vs HP3:** 140 rescued, 91 harmed. Gains concentrate in unbarred loose (+43/−21), unbarred tight (+21/−12), merging (+19/−11) and smooth (+28/−6). EQ3 **harms** disturbed (+7/−13) and cigar (+3/−6), the classes where DELL and X58 are weakest.
- **Physical features** are the most decorrelated member (φ 0.315 with HP3). They are right on 163 of 526 HP3 errors and on 40 of the 264 images all three deep families get wrong, but they are too weak alone (0.591). Their value is as a diverse, cheap member. Whether they still help after adaptation is inconclusive (Wave 3/4 results).

## 6. High-confidence mistakes and a label-quality signal

| Member | Wrong with confidence ≥ 0.9 | Share of its errors | Most frequent |
|---|---|---|---|
| HP3 | 77 | 15% | 0→3, 7→6, 6→7, 0→2, 0→7 |
| DELL | 127 | 19% | 7→5, 0→7, 7→6, 6→7, 0→2 |
| X58 | 17 | 3% | — (label smoothing 0.1 caps confidence near 0.9, so this threshold is not comparable) |
| EQ3 | 16 | 3% | 0→2, 0→3 |

**Consensus confident disagreements:** HP3 and DELL ≥ 0.9, X58 ≥ 0.8, all predicting the same label that differs from the supplied one. There are **12** (`consensus_confident_disagreements_with_label.csv`), concentrated in disturbed → smooth (6) and loose spiral → merging/other (4).

- One of them is **train_00854** (label 0, predicted 2 by all three families). This is exactly the genuine conflicting duplicate of train_00713 (label 2), whose grey copy carries the 2→3 swap. Three independently trained families corroborate the inconsistency found by the duplicate analysis.
- These 12 are **candidates** for label noise or genuine ambiguity, not proof. **Do not relabel them** (hand-labelling caution). Use them for a robustness check: e.g. report clean-OOF F1 with and without these 12 images, or test a loss robust to label noise.

## 7. Failure modes worth future experiments

Hypotheses, ranked by expected value:
1. **Class 0 (disturbed) collapse** into 7/2/3: the largest per-class deficit (F1 ≈ 0.23–0.35). Candidate approaches:
   - a loss or decision rule that respects weighted F1 (class 0 is only 6% of support, so weighted F1 gains are small);
   - features targeting asymmetry and irregularity, since physical features include asymmetry;
   - accepting irreducible ambiguity.
2. **Tight vs loose spiral boundary (6/7)**: shared by all families, so representation changes are unlikely to help. Ordinal-aware or soft-label training (e.g. distillation soft targets, see `KNOWLEDGE_DISTILLATION_DESIGN.md`) is the principled direction.
3. **X58 edge-on bulge and cigar weakness**: a controlled resolution test at 128 vs 192 px with the same architecture (the X58 code supports `--size 192`) would test the downsampling hypothesis. Distillation from HP could also transfer this distinction.
4. **DELL barred-spiral weakness**: the motivation for keeping DINOv2 dominant in any ensemble.

Not recommended from this analysis: class-dependent ensemble weights or specialists fitted on these same OOF predictions. The per-class differences above are exactly what such fitting would overfit.
