# Wave 5 test report and metric contract

Date: 2026-11-25. The original 26-test suite and `golden/` are **unchanged**. Wave 5 gates on "Ran 26 tests" and on the golden hashes, so the new tests live in a separate directory, `../equivalence_wave5/`.

## 1. New test suite (`../equivalence_wave5/`)

| File | Role |
|---|---|
| `harness.py` | Loads the **real** `dell_wave5_train.py` source (optionally with in-memory mutations) and runs its unmodified `train()` on CPU. Only these parts are replaced by stand-ins: backbone tail (trainable 1280×1280 linear plus frozen parameters and a BN buffer), prefix caches (deterministic 1280-d features by row), device calls and final `evaluate()`. Uses the real `pairs_v1.csv` and manifest read-only; writes only to a temporary directory it deletes. |
| `checks.py` | 14 independent acceptance checks (functions of the module under test). |
| `test_wave5.py` | `unittest` wrapper. |
| `mutate_wave5.py` | Applies 9 mutations in memory; output in `WAVE5_MUTATION_RESULTS.json`. |

Run from the main repository root (CPU, about 65 s):

```bash
OMP_NUM_THREADS=2 nice -n 19 uv run --locked --no-sync python -m unittest discover -s tmp/claude-independent-review/equivalence_wave5 -p 'test_*.py' -v
```

### Coverage of the requested behaviours

| Requested | Check |
|---|---|
| Cosine consistency, identical / orthogonal representations | `cosine_identical_orthogonal_opposite` (0 / 1 / 2, scale invariance) |
| Near-zero representation norms | `cosine_near_zero_norm` (1e-12 and exact zero: finite loss and gradient) |
| KL with identical distributions | `kl_identical_nonnegative_direction` (KL(p‖p) = 0, KL ≥ 0, forward ≠ reverse) |
| Teacher-target detachment | `teacher_detached_student_gradients` (no gradient to `z_clean` for all 5 kinds; head gradients equal the student-only formula) |
| Finite student gradients | same check plus `large_logits_finite` (activations ×10⁴) |
| Temperature scaling | `temperature_is_one`: no temperature implemented, KL equals the T = 1 formula. The check fails if a temperature appears, forcing T²-scaling tests to be added |
| Pair sampling | `pair_alignment_and_group_weighting` (each optimised grey's clean source is in the same batch) |
| Duplicate-group weighting | same check (exactly one copy per training source group per epoch; multi-copy groups cycle) |
| Cross-fold pair rejection | `pairs_file_scope` (all pairs same-fold, folds 1–4, eligible, unique greys, no conflict groups) and `no_evaluation_or_crossfold_exposure` |
| Evaluation-image rejection | `no_evaluation_or_crossfold_exposure` (no evaluation clean image, evaluation pair or evaluation group optimised, in the real training loop) |
| Explicit ten-class macro F1 | `explicit_ten_class_macro` (absent classes count as F1 = 0 over 10 labels) |
| Supervised vs consistency weighting | `normalisation_and_weighting` (weighted = λ·normalised; normalised = per-pair mean; total = CE + weighted) |
| Additional | `clean_exposure_matched` (identical clean batch sequence and update count across arms), `augmentation_control`, `supervised_and_deterministic_head` |

### Results

- Real implementation: **14/14 pass**.
- Mutation testing, **9/9 mutants detected**:

| Mutant | Detected by |
|---|---|
| M1 KL direction reversed | KL direction, gradient checks |
| M2 embedding target not detached | detachment check |
| M3 teacher computed with gradient | head-gradient equality |
| M4 grey row off by one | evaluation-exposure **and** alignment checks |
| M5 λ ignored in the loss | weighting check |
| M6 per-pair normalisation removed | normalisation check |
| M7 copies not cycled | group-weighting check |
| M8 student uses dropout head | head-gradient equality |
| M9 macro F1 without explicit 10 labels | metric-contract check |

Original suite after these additions: unchanged; `golden/` not regenerated.

## 2. Metric contract (proposal)

| Name | Definition | Use |
|---|---|---|
| `weighted_f1` | `f1_score(y, ŷ, labels=range(10), average='weighted', zero_division=0)` | **Primary**, matches Kaggle. Absent classes have weight 0, so the result is identical with or without `labels`. |
| `macro_f1_10` | `f1_score(y, ŷ, labels=range(10), average='macro', zero_division=0)`: absent class contributes F1 = 0 and the denominator is always 10 | **Canonical secondary metric** for all new work. Already used by `dell_wave3_ensemble.score`, `dell_wave2_finetune.score`, X58 `metrics` and `dell_wave5_train.stats`. |
| `macro_f1_observed` | `f1_score(y, ŷ, average='macro')`: mean over labels present in y ∪ ŷ | **Historical only**: `final_inference.py` development/outer reports. Retain it to reproduce those artifacts bit-for-bit; label it explicitly when shown. |

Rules:
1. New code reports `weighted_f1` and `macro_f1_10`, and names them so.
2. When reproducing an earlier artifact, use that artifact's convention and record which one.
3. On any set where all ten classes appear in y ∪ ŷ (every real development fold so far), the two macro definitions coincide. The divergence (0.0952 vs 0.1057 on the synthetic fixture) only matters for small or degenerate subsets, e.g. per-fold slices of rare classes or learning-curve subsets.
4. The consolidated package exposes both functions and the equivalence suite keeps a test for each.
