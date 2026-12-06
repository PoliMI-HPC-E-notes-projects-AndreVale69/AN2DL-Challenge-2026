# Statistical clarification and corrections

Date: 2026-11-25. New test: `tests/t08_statistical_clarification.py` (output `artifacts/t08_output.json`). It uses only the existing development OOF probabilities: no new predictions, no fold 0, no test data.

## 1. What T05c actually showed, and what it did not

### 1.1 Two different procedures

| | Meta-level CV over existing OOF (what T05c did) | Fully nested cross-fitting (not done) |
|---|---|---|
| Base models | Fixed. For each development fold *j*, the existing OOF predictions come from a base model trained on the other three folds. | Re-trained inside each outer fold *k*. For every inner fold *j ≠ k*, a base model is trained on folds ∉ {j, k}. |
| Meta-selection for outer fold *k* | Choose ensemble weights on the OOF predictions of folds *j ≠ k*. | Choose ensemble weights on inner OOF predictions produced **without any access to fold *k***. |
| Evaluation | Selected weights applied to the existing OOF predictions of fold *k*. | Same, but the base models for fold *k* never touched fold *k* at any level. |
| Cost | Seconds (CPU). | 4 outer × 3 inner base fits per member, plus a full fit per outer fold: about 12–16× the base training cost per architecture. |

### 1.2 Remaining indirect dependency

In the meta-level procedure, the OOF prediction for an image in fold *j* comes from a model trained on folds {1, 2, 3, 4} \ {j}. That training set **contains the outer fold *k***. The fold-*k* labels therefore shaped the base models whose predictions were used to choose the weights later evaluated on fold *k*. The selection step is not independent of the evaluation labels.

- **The dependency is indirect and probably weak.** The base models were trained, not selected, on fold *k*, and the weight space is low-dimensional.
- **It is real and was not quantified.** Quantifying it requires the nested cross-fitting above.
- **It is separate from upstream selection.** Every choice made *before* the weight grid also used all four folds' OOF results: architecture, HP block count, inference policy (`hp2` chosen among `hp1`–`hp5`), Dell arm `010i`, seed set and the candidate list itself. None of that is covered by the meta-level CV.

### 1.3 How large is meta-level selection optimism when more choices are included? (T08a)

T05c used the 22 arms in `ensemble_candidates.csv`, where the HP member was already fixed to `hp2`. T08 widens the family to the choices the team actually made from OOF results: HP inference policy (`hp1`–`hp5`) × Dell weight {0, …, 0.5} × physical weight {0, 0.1, 0.2}, giving 75 arms.

| Quantity | Weighted F1 |
|---|---|
| Best arm in hindsight (`hp5`, Dell 0.2, physical 0.2) | 0.7828 |
| Meta-level LOFO estimate (pick on 3 folds, score 4th) | **0.7756** |
| Optimism (hindsight − LOFO) | **0.0072** |
| HP70/Dell30 (`hp2`) in hindsight | 0.7809 |
| HP `hp2` alone | 0.7728 |

LOFO picks differ in every fold (`hp2`/Dell 0.3, `hp3`/0.3/0.2, `hp4`/0.3/0.2, `hp5`/0.4/0). The top five arms in hindsight lie within 0.0004 of each other.

Interpretation:
1. **Corrected claim:** "LOFO weight selection showed zero optimism" holds **only** for the narrow 22-arm grid with the HP policy already fixed. In that grid, the HP70/Dell30 choice was stable (the same arm in 4/4 folds). Once the HP policy choice and physical weight are included, meta-level optimism is about **0.007** weighted F1, which is comparable to the claimed ensemble gain (+0.008).
2. Even the more honest LOFO estimate (0.7756) stays above HP alone (0.7728) by +0.003. Adding about 30% Dell weight still looks beneficial, but **the gain is small and its magnitude is not established**.
3. All these numbers condition on the fixed base models (§1.2). The fully nested gain could be smaller.

### 1.4 "Positive in every fold"

The four per-fold deltas (+0.0008, +0.0101, +0.0166, +0.0045) come from the same fitted models and the same weight choice. They are **not independent replications**. Treated as a sign test, 4/4 positive gives one-sided p = 1/16 = 0.0625. That is suggestive, not decisive. REVIEW.md's phrase "consistent small gain" should read "a small gain, positive in all four folds, that does not reach conventional significance and is subject to the selection effects in §1.2–1.3".

## 2. The grey-image "≈ 0.005" statement

### 2.1 What the number was

REVIEW.md §4 said a corrected-grey policy "would move overall weighted F1 by only about 0.0275 × 0.139 ≈ +0.004", and summarised this as "≤ ±0.005". This was a **heuristic point estimate**, not a bound and not a measured sensitivity:

- **0.0275** is the grey fraction in a 2,000-image descriptive test sample (55/2,000). Its approximate 95% Wilson interval is 2.1%–3.6%.
- **0.139** is the weighted-F1 gain of one Wave-3 corruption arm (all corrected vs group-balanced clean, image-only frozen-prefix model). It was measured on a **178-image real-grey diagnostic subset of fold 4** whose labels are themselves hypotheses (the corrected labels) and which covers only four classes. Its CI is [0.057, 0.234].
- Multiplying the two assumes weighted F1 is additive over subsets. It is not: changing predictions on a subset also changes per-class precision and recall elsewhere.

### 2.2 Mathematical bound

Write weighted F1 as F₁ʷ = Σ_c (n_c/N)·2TP_c/(n_c + p_c), where p_c is the number of predictions of class c. Changing one prediction (true class t, from class a to class b) changes TP_t by at most 1 and changes p_a and p_b by 1 each. Bounding each affected term:
- a TP change moves its term by ≤ 2/N;
- a ±1 change of p_c moves a term by ≤ (1/N)·n_c/(n_c + p_c − 1) ≲ 1/N.

So |ΔF₁ʷ| ≤ about 4/N per changed prediction, and **|ΔF₁ʷ| ≤ about 4ε** when a fraction ε of test predictions changes. With ε = 0.0275 that gives about 0.11. This is a valid but very loose worst-case bound. It does not support "≤ 0.005".

### 2.3 Empirical sensitivity (T08b)

On the HP70/Dell30 development OOF, I took random subsets of images from classes {2, 3, 5, 6} (the only classes with grey copies) of size f·N. I then compared weighted F1 when the subset's predictions follow the supplied labels versus the swapped convention (2↔3, 5↔6). 200 subsets per f.

| Grey fraction f | Images | ΔF₁ʷ (agree − swapped), mean [min, max] |
|---|---|---|
| 0.021 | 50 | 0.0207 [0.0205, 0.0209] |
| 0.0275 | 66 | 0.0273 [0.0271, 0.0276] |
| 0.036 | 86 | 0.0355 [0.0353, 0.0359] |

So **ΔF₁ʷ ≈ f**: in practice the effect behaves like accuracy on the affected subset, far below the 4ε worst case.

### 2.4 Corrected statement

> If grey test images follow one label convention (original vs swapped) and the model predicts the other, weighted F1 can move by about the grey fraction of the scored subset. That is ≈ 0.027 (plausible range 0.021–0.036) between the two extreme policies, by empirical sensitivity on development predictions. The often-quoted ≈ 0.004 is a heuristic expected value that assumes the specific diagnostic gain of one fold-4 experiment transfers to the test set. It is neither a bound nor a measurement. Which convention the test labels follow is unknown and must not be probed with the leaderboard.

This does not change the recommendation to keep the 2,985-image clean policy. It does mean the grey question is worth up to about 0.03, not "at most 0.005". It is also worth asking the instructors (Kaggle Discussion tab) whether corrupted test observations are labelled by the true morphology.

## 3. Corrections to REVIEW.md and findings.json

The original text is preserved. An errata section was appended to `REVIEW.md`, and `findings.json` gained an `errata` key.

| Location | Original claim | Correction |
|---|---|---|
| REVIEW.md F01 "Likely root cause (hypothesis): DoG σ 1.5 … noise" | noise in the verifier | **Refuted.** All 76 misses were retrieval failures (top-10 truncation in a linear-intensity space). The verifier accepts all of them (DUPLICATE_DETECTION_REVIEW §2). |
| REVIEW.md F01 count 76 | 76 missed pairs | 80 with exhaustive retrieval (76 at the T02 threshold plus 4). |
| REVIEW.md F05 "most are probably false-positive links" | | 3 of the 6 conflicting groups are genuine duplicates with conflicting labels (125, 279, 875); 3 are false positives (466, 787, 1059). |
| REVIEW.md §4 Supported, T05c | "zero selection optimism", "consistent" | Zero optimism only within the 22-arm grid. A 75-arm family including the HP-policy choice shows 0.007 meta-level optimism. Meta-level CV is not nested cross-fitting. 4/4 positive folds is not significant (p = 0.0625). |
| REVIEW.md §4 clean-policy bullet | "≈ +0.004", "small expected effect either way" | Heuristic only. The empirical convention swing is ≈ 0.027 (0.021–0.036) weighted F1. |
| REVIEW.md §1 "Highest-value next action" | "nested selection (T05c) shows that choice is not an artefact" | "Meta-level LOFO within the predeclared grid supports it. A wider-family check shows the gain is about the size of the selection optimism. Prefer HP70/Dell30 as a reasonable, low-risk choice, not as a demonstrated improvement." |
| REVIEW.md §4 Historical gap: "bounded effect ≤ about 0.03" (grey) | stated as a bound | Empirical sensitivity ≈ f (≈ 0.027), not a proven bound. The proven worst case is about 4f. |
