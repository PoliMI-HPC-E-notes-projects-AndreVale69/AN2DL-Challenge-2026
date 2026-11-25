# Wave 5 clean–grey consistency learning — independent review

Date: 2026-11-25 (≈19:20–20:00 CET). Reviewed versions: SHA-256 values in `artifacts/wave5_reviewed_sha256.txt`.

| File | SHA-256 |
|---|---|
| `dell_wave5_train.py` | `8eecfb27…` |
| `dell_wave5_pairs.py` | `a0ae2851…` |
| `dell_wave5_cache.py` | `35a2cc06…` |
| `dell_wave5_pipeline.py` | `bfa1fcef…` |
| `dell_wave5_pair_pixel_audit.py` | `35cc75b7…` |
| `dell_wave5_objective_tests.py` | `1d57212a…` |

Nothing in the Wave 5 implementation or its outputs was modified. The cache job running at review time was not touched.

Method:
- line-by-line source review;
- 14 acceptance checks executed against the **real** source, including the unmodified `train()` loop run on CPU with only the backbone, caches and device calls stubbed (`equivalence_wave5/`);
- 9 source-level mutants applied in memory (all detected).

Details: `equivalence/WAVE5_TEST_REPORT.md`.

## 1. Verdict

**No implementation bugs found.** The objectives, gradient flow, pair sampling, group weighting, loss scaling and leakage guards behave as specified. All items in §3 are design or statistical concerns, not defects.

## 2. Verified properties

| Requirement | Implementation | Evidence |
|---|---|---|
| Embedding objective `1 − cos(z_clean, z_grey)` | `1-F.cosine_similarity(zc.detach().float(), zg.float(), dim=1)` on the 1280-d pooled pre-classifier feature | identical → 0, orthogonal → 1, opposite → 2, scale-invariant; finite loss and gradient at norm 1e-12 and at the zero vector (PyTorch eps) |
| Prediction objective `KL(sg(p_clean) ‖ p_grey)` | `F.kl_div(log_softmax(student_grey), softmax(teacher_clean), reduction='none').sum(1)`, teacher under `no_grad` from `zc.detach()` | equals Σ p_c (log p_c − log p_g) to 1e-5; differs from the reverse KL; KL(p‖p) = 0; non-negative |
| Probabilities vs log-probabilities | input = log-probabilities (student), target = probabilities (teacher), as `F.kl_div` requires | as above |
| Gradient detachment | no gradient reaches `z_clean` from any auxiliary (supervised, embedding, prediction, augmentation, combined); head gradients from the KL equal those of a student-only formula, so the teacher sends no head gradient | check `teacher_detached_student_gradients`; mutants M2, M3 detected |
| Dropout | clean CE keeps head dropout; teacher and student auxiliary logits use the same head **without** dropout (`h[3](h[1](h[0](·)))` = eval-mode head), so the auxiliary branch does not consume dropout RNG and clean dropout masks stay matched across arms | check `supervised_and_deterministic_head`; mutant M8 detected |
| Numerical stability | float32 for auxiliary terms under BF16 autocast; finite losses and gradients for activations scaled by 10⁴ | check `large_logits_finite` |
| Corrected-grey control | `CE(deterministic_logits(z_grey), clean-source label)`; source label = hypothesis | check passes; the label is the clean image's label from the batch |
| Batch reduction and scaling | per-pair losses summed, divided by expected paired groups per update (G/steps); `loss = CE_mean + λ·norm` | per epoch, normalised aux = per-pair mean (rtol 1e-3); weighted = λ·normalised; total = CE + weighted; mutants M5, M6 detected |
| Duplicate-group weighting | one grey copy per source group per permutation cycle; multi-copy groups cycle copies | every training source group contributes exactly once per epoch; multi-copy groups use different copies across epochs; mutant M7 detected |
| Pair–clean alignment | a grey is used only when its own clean source is in the same mini-batch | checked for every optimised grey; mutant M4 (row off by one) detected |
| Clean exposure and update budget | identical clean batch sequence and optimiser-update count in the clean, embedding and prediction arms (same generator; auxiliary consumes no RNG) | check `clean_exposure_matched` |
| Augmentation control | second view = cached r90 view of the same clean images at the paired positions; no grey used | check `augmentation_control` |
| Frozen backbone and BN | `m.eval()` during training; frozen-parameter and BN-buffer hashes asserted unchanged; trainable state must change | in source (`train`, `qualify`), and executed in the harness |
| Cached-prefix correctness | grey and synthetic caches use actual transformed 224 inputs through the frozen prefix (8 D4 views), hash-addressed; replay check against direct prefix; clean D4 cache re-verified | source review (`dell_wave5_cache.py`) |
| Training/inference consistency | evaluation = eval-mode head, D4 probability mean over cached views, as in Waves 3–4 | source review |
| Metric contract | `stats()` uses explicit 10 labels for weighted and macro F1 (absent class = 0) | check `explicit_ten_class_macro`; mutant M9 detected |

### Leakage controls

| Requirement | Status |
|---|---|
| Both pair members in the permitted training partition | pairs restricted to `fold ≠ eval fold`, with clean source ∈ training subset; guard `partition()` plus explicit group-disjointness `require`; harness: **no evaluation clean image and no evaluation-fold pair was ever optimised** |
| Cross-fold grey links excluded (v1 protocol) | `pairs_v1.csv`: all `clean_fold == grey_fold`; 62 cross-fold relations excluded |
| Fold 0 not used | 209 fold-0-related relations quarantined; no fold-0 rows exported; caches built from folds 1–4 only |
| Uncertain sources excluded | requires a conservative-clean source; the 3 uncertain-source greys and the 14 greys with overlay decision `uncertain` excluded |
| Overlay and blank images excluded | yes (eligibility and clean selection) |
| Ambiguous clean labels | genuine conflicting duplicate groups 125/279/875 excluded from pairs; their clean images keep their supplied labels in clean CE, consistent with every earlier baseline |
| Evaluation pairs never optimised | evaluation-fold pairs are used only in `evaluate()` after training |
| Corrected labels as hypotheses | named `corrected_label` / "hypothesized"; protocol states they are not ground truth; grey diagnostics excluded from promotion |

## 3. Design and statistical concerns (not bugs)

1. **Promotion-gate false-positive rate (most important).**
   - Seven consistency arms (three λ for each of two objectives, plus augmentation) are screened on fold 4 against one clean control. An arm is promoted at Δ weighted F1 ≥ 0.005 with non-decreasing macro F1.
   - Earlier fold-4 paired deltas had 95% CIs of about ±0.024, i.e. SD ≈ 0.012. A null arm therefore passes the weighted criterion with probability ≈ P(Z > 0.42) ≈ 0.34, and both criteria with roughly 0.2–0.3.
   - With seven correlated arms, the chance that at least one null arm is promoted is substantial.
   - Rotation then **reuses fold 4**, so the promoted arm's 4-fold OOF includes its selection fold.
   - Recommendation: report the confirmation estimate on **folds 1–3 only** (excluding the screening fold) next to the 4-fold OOF, and present any gain below about 0.01 as inconclusive.
2. **Self-teacher from step 0.** The teacher is the current model, so early teacher targets are near-random and the KL pulls grey predictions toward noise. A ramp-up (0 for the first 1–2 epochs, then linear) is common practice. Not required for correctness, but possibly a reason a constant λ = 1 underperforms.
3. **Embedding geometry.** Cosine is computed on the raw pooled feature `z`, while the classifier sees `LayerNorm(z)`. Cosine ignores scale but not the mean offset that LayerNorm removes. Consistency on `LayerNorm(z)` would target the classifier's input geometry. Either choice is defensible; it should be stated.
4. **Asymmetric stop-gradient.** Only the grey branch moves toward the clean branch. This is intended (clean as anchor) and is the right choice when grey labels are suspect, but it is a design choice the report should name.
5. **Corrected-grey control without dropout.** Grey CE uses the dropout-free head while clean CE uses dropout. The control is therefore not exactly "add relabelled greys as ordinary training samples": greys receive no dropout regularisation. This is fine for matched RNG, but it should be stated in the report.
6. **Combined arm scaling.** `embedding + prediction` are summed with a single λ = 0.3, although cosine distance ∈ [0, 2] and KL is unbounded. Their relative weight depends on training dynamics; log both.
7. **Pair density.** About 3.6 paired greys per 16-image update (fold-4 subset harness: 101 pairs over 28 updates). Per-update auxiliary variance is high, and the normalisation by the *expected* count (not the realised one) is deliberate.
8. **Extra compute.** Tail forward/backward on about +23% images per update in paired arms; the augmentation control matches the count, not the FLOPs. Runtime is logged.
9. **Provenance coupling to the review directory.** `dell_wave5_pairs.py` hashes 14 files in `tmp/claude-independent-review/`, including mutable Markdown documents.
   - `ACADEMIC_CHECKLIST.md` was later updated at the team's request, so its current SHA no longer equals the one recorded in `pair_manifest_report.json` (`e4f630e3…`).
   - No Wave 5 step re-verifies these hashes, so nothing breaks.
   - Recommendation: copy the CSV/JSON evidence files used for pair construction into `outputs/runs/dell/wave5/` and hash those, instead of review documents.
   - I will not modify the 13 other hashed files.

## 4. Acceptance status

| Area | Status |
|---|---|
| Objectives, KL direction, detachment | **pass** |
| Numerical stability, near-zero norms, temperature (T = 1, none implemented) | **pass** |
| Pair sampling, duplicate-group weighting, alignment | **pass** |
| Loss normalisation and λ weighting | **pass** |
| Clean exposure / update budget matched | **pass** |
| Leakage (fold 0, cross-fold, evaluation pairs, uncertain/overlay/blank, ambiguous labels) | **pass** |
| Explicit 10-class metric contract | **pass** |
| Statistical promotion design | **concern** (§3.1) |
