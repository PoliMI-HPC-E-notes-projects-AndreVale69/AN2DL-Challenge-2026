# Dataset version 2 — proposal (NOT adopted)

Date: 2026-11-25. Status: **proposal only.** Split v1 (`bad273c3…`) and manifest v1 (`99caedaf…`) are unchanged and remain authoritative for every current and running experiment. No model was trained on anything here.

Generator: `tests/t10_dataset_v2_proposal.py` (train images only, from the read-only `outputs/cache/train_u8.npy`; CPU, about 3 min).
Inputs: manifest v1 and the exhaustive scan of T07 (`proposed_duplicate_pairs_v2.csv`).
Outputs, in `dataset_v2_proposal/`:

| File | Content | SHA-256 |
|---|---|---|
| `v1_direct_edges_classified.csv` | every v1 link with its classification | `0234a376…2ef4` |
| `grey_pairs_v2.csv` | one row per grey image: partners, cleanliness, label relation, folds | `23ea2d3e…43ae` |
| `proposed_groups_and_folds_v2.csv` | per image: `dup_cluster_v2`, `split_group_v2`, dev-only exclusion flag, dataset-wide fold proposal | `33bb67b7…448d` |
| `multi_clean_groups_reconciliation.csv` | the 9 groups with more than one clean member | `bb43a651…01e7e` |
| `summary.json` | all counts quoted below | — |

## 1. Improved duplicate grouping

**Method.**
1. The v1 *direct* edge list was regenerated with the notebook-01 detector. T06 had already shown that its connected components equal the manifest `group` column, and the script asserts this again.
2. Each of the 1,470 v1 edges was classified against the exhaustive T07 scan (stage-1 asinh-32 D4 similarity ≥ 0.95 **and** original DoG band > 0.6 = confirmed).
3. The 80 new confirmed links were added.

| v1 direct edges | Count |
|---|---|
| confirmed duplicates | 1,249 |
| overlay-template false positives (two non-grey images, at least one overlay-flagged, not confirmed) | 208 |
| weak clean↔clean false positives (the visually checked edge-on chains, stage-1 < 0.95) | 13 |
| unconfirmed but kept | **0** |

Every v1 edge is therefore either confirmed or a demonstrated false positive. I define two groupings:
- `dup_cluster_v2`: components of confirmed duplicate pairs (1,343 pairs). Use for label reasoning and paired-consistency work.
- `split_group_v2`: components of (v1 edges minus false positives) plus new confirmed links. Use for fold assignment.

Because no unconfirmed edge remains, the two are **identical**: 724 multi-member groups.

## 2. Overlay-template false positives removed

- 208 v1 edges connect overlay-flagged images through the shared alien template, not through a shared galaxy.
- They formed 71 overlay-only groups (230 images), 68 of them with conflicting labels.
- In v2 these images become singletons unless a confirmed galaxy-level link exists.
- This has no effect on the conservative-clean set, which excludes overlay-flagged images anyway. It only corrects the duplicate statistics and the stratification of overlay images across folds.
- Caveat: an overlay image could still be a genuine duplicate of another image whose galaxy is hidden behind the overlay. That needs a masked comparison (DUPLICATE_DETECTION_REVIEW §5.4), which was not done.

## 3. Reconciled counts

### 3.1 The "731 groups with conflicting labels" (research log E02)

| v1 multi-member groups (751) | groups | with label conflict |
|---|---|---|
| contain a grey copy | 672 | 658 (grey↔source swap) |
| overlay-only (false positive) | 71 | 68 |
| non-grey, no overlay (multi-clean) | 8 | 5 |
| **total** | **751** | **731** |

The ninth multi-clean group (125) also contains a grey copy, so it is counted in the first row.

### 3.2 The nine groups with more than one conservative-clean member

This supersedes the inconsistent wording of REVIEW.md F05, its errata, and the first version of DUPLICATE_DETECTION_REVIEW §1. In those, "six conflicting groups" was sometimes taken to mean "six false-positive groups".

| Group | Labels | Genuine duplicate? | Label conflict? |
|---|---|---|---|
| 125 | 2 / 0 (+ grey copy labelled 3) | **yes** | **yes** |
| 279 | 7 / 9 | **yes** | **yes** |
| 875 | 2 / 6 | **yes** | **yes** |
| 466 | 8 / 9 | no (different edge-on galaxies) | yes |
| 787 | 9 / 9 / 8 | no | yes |
| 1059 | 8 / 9 / 8 / 8 | no | yes |
| 337 | 9 / 9 | no | no |
| 692 | 9 / 9 / 9 / 9 / 9 | no | no |
| 1488 | 8 / 8 | no | no |
| **Total 9** | | **3 genuine** | **6 conflicting = 3 genuine + 3 false-positive** |

In short: of 9 multi-clean groups, 3 are genuine duplicates and all 3 have conflicting labels. The remaining 6 are false positives, 3 with conflicting and 3 with consistent labels.

### 3.3 Genuine conflicting clean labels

| Images | Labels | Evidence | Note |
|---|---|---|---|
| train_00713 / train_00854 | 2 / 0 | band 0.999, stage-1 0.9997, mean abs. pixel difference 3.3 | Grey copy train_00127 is labelled 3, i.e. the 2→3 swap of label **2**. That is circumstantial evidence that 0 is the inconsistent label. This is the "one 0→3 pair" of E02. |
| train_00284 / train_01821 | 7 / 9 | 0.998 / 0.9997 / 3.4 | no grey copy |
| train_00944 / train_02152 | 2 / 6 | 0.997 / 0.9995 / 3.3 | no grey copy |

**Proposal:** flag these six images as `label_conflict_duplicate`. For future experiments, either exclude both members (development-only decision, 6 of 2,985 images) or keep both. Do **not** relabel by hand. For 00854 the swap evidence is automated, but it is still a hypothesis.

## 4. Corrected clean↔grey relationships (`grey_pairs_v2.csv`)

Does every grey image have a genuinely clean partner, or just a non-grey one?

| Quantity | Count |
|---|---|
| grey images | 996 |
| with ≥ 1 confirmed **non-grey** partner | **996** |
| with ≥ 1 **conservative-clean** partner (not grey, not blank, overlay decision = clean) | **993** |
| with only an overlay-flagged partner | **3** — train_02430→00895, train_02674→00606, train_03943→02688 |
| with two clean partners | 1 (train_00127 → the genuine duplicate pair 00713/00854) |

The three exceptions are cases where **both** the grey copy and its source have overlay decision `uncertain` (NCC 0.73–0.81, similar within each pair). That is consistent with a copy inheriting its source's template score, so it is not an overlay detection failure. The earlier statement "every grey image has a non-grey partner" is correct. "Every grey has a *clean* partner" would be wrong for these three.

Label relation of grey vs non-grey partner(s):
- swap 2↔3 / 5↔6 for **995**;
- "other" for 1 (train_00127, because one of its two partners carries the conflicting label 0).

All **721/721** accepted Wave-2 corrections have the same source in v2, so the existing correction manifest is consistent with this analysis.

Cross-fold greys (grey and source in different v1 folds): **62**.
- 9 greys in development folds have their source in fold 0.
- 15 greys in fold 0 have their source in a development fold.
- 38 cross between development folds.

## 5. Future duplicate-aware validation split

The two parts below are deliberately separate.

### 5.A Development-only decisions (usable now; no fold-0 information)

- Keep v1 folds for **all** images.
- Any development experiment that uses grey images (corrected-grey training, grey specialists, VAL-ALL-style diagnostics) **excludes the 62 cross-fold greys** (`dev_only_exclude_grey = True`). This uses only the fold membership of their sources. When a source lies in fold 0, the decision needs only the fact "not in this development fold", never fold-0 labels or outcomes.
- Optionally exclude the 6 `label_conflict_duplicate` clean images.
- Clean-only experiments are unaffected: no clean image moves and no clean↔clean link crosses folds.

### 5.B Dataset-wide proposal (future only; requires team approval and new hashes)

- `fold_v2_dataset_wide`: every image keeps its v1 fold, except greys, which **follow the fold of their conservative-clean source**.
  - **62** images change fold. All of them are grey.
  - **0 clean images change fold.** The 2,985-image clean selection and all existing clean OOF results stay valid under v2.
  - After the change, **0** `split_group_v2` groups span folds.
- 9 greys would move *into* fold 0 and 15 *out of* fold 0. This changes the composition of fold 0 only for grey images, which no clean evaluation uses. It still counts as a change to the historical outer set and must be documented as such.
- Not proposed: re-randomising folds, or re-stratifying with `StratifiedGroupKFold` on v2 groups. Either would move clean images, invalidate every existing OOF comparison, and blur the already-used fold 0 with development data.
- Adoption steps, if ever approved:
  1. Write `split_v2.csv` and `data_manifest_v2.csv` next to v1, never in place of it.
  2. Record their SHA-256 values.
  3. Add regression checks: no group spans folds; every grey's fold equals its source's fold; clean folds are identical to v1; no group consists only of overlay images.

## 6. What this proposal does not decide

- It does not change the conservative-clean policy (still 2,985 images).
- It does not say whether test grey labels follow the original or the swapped convention (STATISTICAL_CLARIFICATION §2).
- It does not resolve masked duplicates behind overlays.
- Thresholds (0.95 / 0.6) were set from this dataset's own known-pair distribution. They are not calibrated against an independent ground truth, but the separation is wide: confirmed pairs ≥ 0.971 against a cross-group 99.99th percentile of 0.940.
