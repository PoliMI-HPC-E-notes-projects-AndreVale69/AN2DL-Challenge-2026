# Duplicate-detection follow-up review

Date: 2026-11-25. Scope: training images only, read from the existing read-only cache `outputs/cache/train_u8.npy`. That cache follows the row order of `train.csv`, which I checked equals the manifest order. No test images were read. The original split, manifest and dataset were not modified. CPU only, `nice -n 19`, 2 threads.

New tests: `tests/t06_duplicate_diagnosis.py` and `tests/t07_robust_duplicates.py`.
Proposed manifest: **`proposed_duplicate_pairs_v2.csv`** (SHA-256 `ca308b4d2e79abc4f0f65ec83e85575917d43efa124029b40e6c9ccad8d74413`).
Supporting tables are in `artifacts/`: `t06_*`, `t07_*`, `proposed_groups_v2.csv` and `proposed_duplicate_pairs_v2_candidates.csv`.

## 1. Summary

| Question | Answer (evidence) |
|---|---|
| Why were the 76 pairs missed? | **Candidate retrieval, not verification.** The partner of every missed grey was never among the top-10 coarse candidates (best rank 10–270, median 39.5). The original band-pass verifier would have accepted **all 76** (scores 0.709–0.918 > 0.6). |
| Did thresholds, retrieval or the representation cause it? | The **top-k = 10 truncation** combined with a **linear-intensity, non-sky-subtracted** 64×64 representation. In that space a grey copy has similarity 0.905–0.976 to its source, while many *other* smooth galaxies score higher. The 0.6 verification threshold was not the cause. |
| Do more reliable pairs remain undiscovered? | Exhaustive retrieval finds **80** new clean↔grey links: the 76 plus 4 more. All follow the 2↔3 / 5↔6 swap, 62 cross folds, and there are **0** new clean↔clean links. After adding them, **every grey image has a non-grey partner** (v1: 80 greys without one). |
| Are the six conflicting clean groups genuine? | **Half of them.** Groups 125 (2/0), 279 (7/9) and 875 (2/6) are **genuine duplicates with conflicting labels** (mean absolute pixel difference ≈3.3 grey levels). Groups 466, 787 and 1059 are **false-positive links** between *different* edge-on galaxies. The three label-consistent multi-clean groups (337, 692, 1488) are also false positives. |
| Other false positives? | **71 v1 groups (230 images) consist solely of alien-overlay images**, mostly with different labels. The shared overlay template, not the galaxy, drives the band-pass correlation. |
| Can a robust detector be cheap? | Yes. Exhaustive D4 retrieval in a sky-subtracted asinh space, then the original band-pass verifier, takes **53 s on 2 CPU threads** for all 9.36 M pairs, against about 65 s for the original pipeline. |

## 2. Reproduction of the original detector (T06)

I re-implemented `src/01_dataset_reading.ipynb` cells 29 and 31 verbatim: 64×64 blurred grey thumbnails, Pearson correlation maximised over D4, top-10 candidates, DoG(σ 1.5, 6) full-resolution D4 correlation, links > 0.6, connected components. **The resulting groups are identical to the manifest `group` column up to relabelling** (`reproduced_original_grouping_exactly: true`, 65 s). Every diagnosis below therefore refers to the actual pipeline that produced split v1.

Missed-pair statistics (76 pairs, `artifacts/t06_missed_pair_diagnosis.csv`):

| Quantity | min | median | max |
|---|---|---|---|
| Coarse (stage-1) similarity grey↔source | 0.905 | 0.946 | 0.976 |
| Best rank of the partner (either direction) | 10 | 39.5 | 270 |
| Original band-pass score (stage 2) | 0.709 | 0.851 | 0.918 |
| DoG(3, 8) score | 0.513 | 0.731 | 0.847 |
| Grey sky level (grey value) | 60 | 75 | 89 |
| Clean sky level | 30 | 33 | 40 |
| Saturated pixel fraction (grey copy) | 1.7% | 6.0% | 17.2% |

For comparison, the 721 detected (accepted) pairs have band-pass scores ≥ 0.606 (median 0.870), and their partners rank at most 148th. The verification stage is therefore not the bottleneck: retrieval succeeded on some pairs only by luck of rank.

**Mechanism.** Pearson correlation removes a global gain and offset, but grey copies are not a pure affine transform of their source. The bright core is clipped (up to 17% saturated pixels) and the higher sky (≈75 vs ≈33) lifts the faint outskirts relative to the core. On a linear intensity scale, the correlation is then dominated by the clipped central profile. That profile is shared by many smooth galaxies in classes 2/3/5/6, so the true partner is out-ranked. **This corrects my earlier hypothesis** (REVIEW.md F01) that noise in the DoG verifier caused the misses; the data refute it.

## 3. Robust procedure (T07)

1. **Representation:** grey = mean(RGB); subtract the border-ring median (sky); divide by the border standard deviation (noise); `asinh`; 32×32 area average. The asinh stretch compresses the clipped core and expands the outskirts, and sky/noise scaling removes the grey sky lift.
2. **Exhaustive retrieval:** cosine similarity of centred thumbnails, maximised over D4, for **all** pairs (dense 4,328×4,328 matmul ×8, 15.6 s). No top-k truncation.
3. **Verification:** the *original* DoG(1.5, 6) D4 score on every pair with stage-1 similarity ≥ 0.90 (27,849 pairs, 32.8 s).
4. **Decision rule:**
   - `confirmed_duplicate`: stage-1 ≥ 0.95 **and** band > 0.6.
   - `manual_review`: either score high but not both.
   - `overlay_template_suspect`: any non-grey pair where an overlay-flagged image (corrupted or uncertain) is involved. These must be judged on overlay-masked pixels, which this procedure does not do.
5. **Independent check:** least-squares affine photometric fit `y = a·x + b` at the best D4 transform, excluding clipped pixels. Median R² of confirmed pairs is 0.943 (1st percentile 0.810).

Separation evidence (T02/T07):
- Known duplicates have stage-1 similarity ≥ 0.971 (1st percentile 0.978).
- The 99.99th percentile of 9.36 M cross-group pairs is 0.940.
- All 80 new links have similarity ≥ 0.98 and band ≥ 0.709.
- Every new link follows the deterministic swap pattern, which an unrelated galaxy pair would satisfy only by coincidence.

### Results

| Status | Pair type | In v1 group | New | Count |
|---|---|---|---|---|
| confirmed_duplicate | clean↔grey | yes | – | 917 |
| confirmed_duplicate | clean↔grey | no | **yes** | **80** |
| confirmed_duplicate | grey↔grey | yes | – | 343 |
| confirmed_duplicate | non-grey↔non-grey (no overlay) | yes | – | 3 |
| overlay_template_suspect | non-grey↔non-grey | yes | – | 136 |
| manual_review | non-grey↔non-grey | 1 yes / 1 no | – | 2 |

Label relation among the 1,343 confirmed pairs: 996 follow the 2↔3/5↔6 swap, 343 have equal labels (grey↔grey copies of one source), and 4 are other conflicts. The other conflicts are the three clean↔clean duplicates plus one clean↔grey pair (the 0↔3 case already noted in research-log entry E02).

Of the v1 within-group pairs (1,664, counting all pairs inside each component), 1,322 are directly confirmed. The remainder are either component-chained pairs without a direct link or overlay-template / weak edge-on links (`artifacts/t07_v1_within_group_pairs_status.csv`).

### Proposed grouping v2 (not applied)

`artifacts/proposed_groups_v2.csv` = connected components of (v1 groups ∪ 80 new links).
- **50 groups would span folds** (112 images, of which 50 are conservative-clean images). Every one of them involves a grey copy, so the clean-only experiments remain leakage-free.
- Any future experiment using grey images (corrected-grey training, VAL-ALL, grey specialists) must use v2-style grouping or drop the 80 affected greys.

## 4. Conflicting clean groups (visual and quantitative)

`artifacts/t07_clean_clean_group_verdicts.csv`; contact sheet `artifacts/t07_clean_clean_groups_sheet.png` (rows 1–3 genuine, rows 4–9 false-positive).

| Group | Labels | Band | Stage-1 | Mean abs. pixel diff | Verdict |
|---|---|---|---|---|---|
| 125 | 2 / 0 | 0.999 | 0.9997 | 3.3 | genuine duplicate, label conflict |
| 279 | 7 / 9 | 0.998 | 0.9997 | 3.4 | genuine duplicate, label conflict |
| 875 | 2 / 6 | 0.997 | 0.9995 | 3.3 | genuine duplicate, label conflict |
| 337, 466, 692, 787, 1059 | 8/9 edge-on | 0.52–0.65 | < 0.90 | 13–21 | false-positive chain (different galaxies) |
| 1488 | 8 / 8 | 0.653 | 0.947 | 19.0 | false-positive (manual_review) |

Consequences:
- The conservative clean training set contains **three duplicated images carrying two different labels each**. That is six images, 0.2% of 2,985.
- Because each copy stays within one fold, this is label noise, not leakage.
- Options: drop both copies, or keep both. Relabelling would be hand labelling and should be avoided.
- The expected F1 effect is negligible, but the facts belong in the report's data-quality section.

The false-positive edge-on chains are conservative for splitting: they only force different galaxies into the same fold. They are harmless for leakage but slightly distort fold stratification.

## 5. Recommendations

1. **Keep split v1 for all existing and current experiments.** None of the clean-only conclusions changes.
2. Record in the report:
   - the retrieval-stage limitation;
   - the 80 extra clean↔grey links;
   - the 71 overlay-only false groups (they inflate the "731 groups with conflicting labels" statistic in E02);
   - the three genuine conflicting clean duplicates.
3. If a split v2 is ever needed, build it with the procedure above. Version it with new hashes and never overwrite v1. Add regression tests:
   - `cross_group_pairs_above_known_p01 == 0` (T02);
   - every grey has a non-grey partner;
   - no group consists only of overlay images.
4. To resolve the overlay-template suspects, repeat the band-pass score on pixels outside the fitted overlay mask (pose is available in the manifest `scale/angle/row/col`; template in `outputs/cache/overlay_template_v1.npz`).

## 6. Limitations

- Retrieval is D4-invariant but not invariant to shifts > ~4 px, rescaling or crops, so duplicates differing by such transforms could still be missed. No evidence of such transforms exists in the clean↔grey pairs: identity was best in all 734/734 pairs (E03).
- Images occluded by overlays are not matched to their clean twins (§5.4).
- The 0.95 / 0.6 decision thresholds were set from the known-pair distribution on this same dataset. They have not been calibrated against an independent ground truth.
