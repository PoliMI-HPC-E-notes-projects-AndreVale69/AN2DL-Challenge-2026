# Report outline (3-page main body, official template)

The official template (`ACADEMIC_REQUIREMENTS_VERIFICATION.md`) **fixes the structure**:
- §1 Dataset Description: ≤ 5 lines.
- §2 Pre-processing: optional; shared steps.
- §3 Experiments Log: a setup table, then E01, E02, … in **chronological order**. Each experiment gets a short description and a fixed `results` table with columns Variant | Offline | Public LB, and "--" when not computed.

The template also requires:
- **do not explain standard methods**; describe what changed and why;
- include only experiments that shaped the final solution (motivated failures welcome);
- mandatory appendix **Team Contributions** and **Use of AI and External Tools** (exact tool names and versions).

The main body must end by page 3, enforced by a compile-time `\PackageError`. References and appendix are free. Remove `\showrules` and all `\guide{}` text.

The requested themes (dataset investigation, methodology, results, limitations) are therefore mapped onto this structure:

| Requested theme | Where it goes in the template |
|---|---|
| Dataset investigation and conservative selection | §2 Pre-processing (shared by all experiments) |
| Methodology | inside each E-subsection: what changed and why, no textbook explanations |
| Results | the `results` tables + one comparison paragraph at the end of §3 |
| Limitations | final paragraph of §3 ("which changes helped, whether offline and leaderboard agreed, limitations") |

**Placeholders:** `[TBD]` = result pending (ongoing HP/X58/Dell work or the final selection). **Do not fill these with projected values.**

## Page budget (≈ 3 × 48 lines)

| Part | Budget |
|---|---|
| Title block (fixed) | ≈ 0.25 page |
| §1 Dataset | 5 lines |
| §2 Pre-processing | ≈ 0.6 page incl. Figure 1 |
| §3 setup table | ≈ 0.25 page |
| E01–E08 | ≈ 1.6 page (≈ 10 lines each incl. table) |
| Comparison + limitations | ≈ 0.3 page |

## §1 Dataset Description (≤ 5 lines)

4,328 labelled 256×256 RGB training images and 14,736 test images in 10 morphology classes (pasta names). Classes are imbalanced (cigar 1.9% vs round smooth 17.2% of training labels). Metric: test-support weighted F1. Training data contain systematic corruptions (§2). No validation split is given.

## §2 Pre-processing (data investigation)

One paragraph each, all supported by our artifacts:
1. **Grey copies and label swaps:**
   - 996 grey images (23%) are photometric copies (gain ≈ 2, added noise, clipping) of other training images;
   - they occur only in classes 2/3/5/6, with deterministically swapped labels (2↔3, 5↔6);
   - only 2.75% of a 2,000-image test sample is grey;
   - evidence: duplicate graph and per-pair affine fits.
2. **Alien overlays:** 332 images carry an opaque template overlay covering 13–36% of the frame, often the galaxy centre. Detected by masked NCC; thresholds set on development folds. None were found in the test sample. One blank image.
3. **Duplicate-aware validation:** connected components of near-duplicate links feed a group-stratified 5-fold split. Fold 0 is the historical outer fold; folds 1–4 are development.
   - Limitation: the original top-10 retrieval missed 80 clean↔grey links (62 cross-fold). Clean-only experiments are unaffected.
   - 71 groups were overlay-template false positives.
   - 3 genuine clean duplicates carry conflicting labels.
4. **Conservative training set:** 2,985 clean images (excluding grey, overlay, uncertain and blank). Corrected grey labels remain hypotheses.

**Figure 1** (single row, ≈ 4 cm): clean image | its grey copy (swapped label) | overlay example | blank. With a 3-line caption giving counts. Optionally an inset bar of retention per class (class 3 49% vs class 7 93%).

## §3 Experiments Log

**Setup table** (template rows):

| Item | Setting |
|---|---|
| Data split | duplicate-group-stratified 5 folds; development OOF on folds 1–4 (2,382 clean images); fold 0 historical outer |
| Metric | weighted F1 (primary), 10-label macro F1; paired group bootstrap for comparisons |
| Repetitions | fixed final epoch (no checkpoint selection) from E04 on; 3 seeds where stated |
| Training defaults | AdamW; warm-up + cosine; label smoothing only where stated |
| Compute | Dell Intel Arc XPU (BF16), HP GTX 1050, X58 GTX 1050 Ti; per-fit times in the appendix |

The **Offline** column must name its protocol in each table caption:
- OOF = pooled 4-fold development OOF;
- F0 = historical fold-0 outer, evaluated after earlier reuse.

Never place OOF and F0 numbers in the same comparison without saying so.

| Exp. | Title (≈ 10 lines each) | Rows (Variant / Offline / Public LB) |
|---|---|---|
| **E01** | Classical baseline: 36 interpretable morphology features + gradient boosting | HGB balanced, F0 0.620 / **0.5741** |
| **E02** | Small CNN from scratch: long cosine schedule, D4 augmentation and TTA, 3 seeds; first evidence of an offline–leaderboard gap | CNN 3-seed, F0 0.745 / **0.6661** |
| **E03** | General-purpose pretrained features (frozen): why switch to pretraining; EfficientNetV2-S vs DINOv2 | EffNet frozen OOF 0.605 / --; DINOv2-B frozen C4 OOF 0.714 / -- |
| **E04** | Partial fine-tuning of EfficientNetV2-S (last stage) + D4 TTA + 3 seeds; fixed epoch 12 | last stage OOF 0.687 / --; + D4 0.714 / --; 3 seeds 0.7185 / **0.7074** |
| **E05** | DINOv2 last-block adaptation, fixed epoch 20, C4 inference; seeds | 1 block seed 42 0.773 / --; 3 seeds 0.774 / --; two blocks 0.786 [TBD: verify, screening-fold caveat] / -- |
| **E06** | Explicit rotation invariance: Shared C4 CNN from scratch (+ group C4 if finished) | Shared C4 OOF 0.737 / --; [TBD group C4] |
| **E07** | Data-quality ablations: corrected greys (inconclusive), clean–grey consistency (Wave 5) | corrected greys Δ +0.015 [−0.012, 0.040] / --; [TBD Wave 5] |
| **E08** | Heterogeneous ensemble and final submission | HP70/Dell30 OOF 0.781 (exploratory) / --; [TBD final candidate] / [TBD] |

Optional only if space remains: E09 knowledge distillation (design ready, not run).

**Closing paragraph** (template request), covering what helped:
- pretraining with partial adaptation;
- D4/C4 aggregation;
- the transformer backbone;
- heterogeneous averaging.

Did offline and LB agree? The fixed-epoch OOF predicted the Dell LB within 0.011, while the historical F0 estimate missed by 0.079. **These are different protocols** (DELL_SUBMISSION_V1_ASSESSMENT.md), so present the comparison as observational.

Limitations to state:
- incomplete original duplicate grouping;
- fold-0 reuse;
- exploratory ensemble-weight selection (meta-level optimism ≈ 0.007 over a 75-arm family);
- corrected labels unverified;
- different validation protocols;
- small dataset;
- class 0 and the 6/7 boundary are the main error sources.

**Negative results worth one line each:**
- rotation/regularisation training arms did not pass gates;
- corrected greys did not improve clean F1;
- sky-normalised thumbnails underperformed raw thumbnails;
- extra seeds gave small, uncertain gains;
- equal mixtures of adapted HP variants were weaker.

**Table/figure budget:**
- Figure 1 (§2);
- E-tables (mandatory format);
- optionally one compact per-class F1 strip (HP / DELL / X58) in **E08**, showing complementarity (X58 weak on edge-on, DELL on barred).

Confusion matrices go to the appendix "Additional Material". Teachers may ignore that section, so no conclusion may depend on it.

## Appendix (not page-limited)

- **Team Contributions** (mandatory): one line per member, consistent with who ran what. Each member must be able to explain the items listed under their name.
- **Use of AI and External Tools** (mandatory): exact names and versions with uses. Collect from all members and machines:
  - Claude Opus 5.5 (Claude Code) for independent audit, tests and documentation;
  - ChatGPT and Codex as recorded in `RESEARCH_LOG_DELL.md` (confirm versions);
  - any assistant used on the HP and X58;
  - Overleaf.
- **Additional Material** (optional): confusion matrices, per-class tables, compute table, duplicate statistics, reproducibility hashes.

## References to cite (non-standard components only)

- EfficientNetV2 (Tan & Le, 2021);
- DINOv2 (Oquab et al., 2023);
- group-equivariant CNNs (Cohen & Welling, 2016) for the C4 model;
- knowledge distillation (Hinton et al., 2015) only if E09 is included;
- masked NCC (Padfield, 2012) for overlay detection.

Do not cite the original external dataset as a data source; none was used.
