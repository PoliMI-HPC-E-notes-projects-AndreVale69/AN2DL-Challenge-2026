# Refactoring equivalence suite

Purpose: let a future consolidated package (`src/an2dl/`, see `../REPOSITORY_CONSOLIDATION_PLAN.md`) prove that it reproduces the numerical behaviour of the existing research code **before** any research file is retired. Everything runs on CPU only, reads only development (fold-4) training images, existing development artifacts and synthetic data, and needs no extra dependency (stdlib `unittest`).

## Files

| File | Role |
|---|---|
| `impl_research.py` | Reference adapter exposing the research implementations behind a stable API. Functions are extracted from the research source with `ast` and executed, so the reference *is* the research code (file hashes in `golden/MANIFEST.json → research_sources`). |
| `build_golden.py` | Generates `golden/` from `impl_research` (≈30 s). Run again **only** if the research reference itself must change; never to make a failing package pass. |
| `golden/` | Fixtures (`*.npz`, `*.csv`, `metrics.json`) and `MANIFEST.json` (fixture SHA-256, research-source SHA-256, library versions, cross-checks). |
| `test_equivalence.py` | 26 tests. Choose the implementation with `AN2DL_IMPL` (default `impl_research`). `AN2DL_FAST=1` skips the two pretrained-CNN tests. |
| `impl_mutant.py` | Deliberately broken adapter used once to show the tests catch subtle regressions. Not part of any package. |

## Run

From the main repository root:

```bash
OMP_NUM_THREADS=2 nice -n 19 uv run --locked --no-sync python -m unittest discover -s tmp/claude-independent-review/equivalence -p 'test_*.py' -v
```

```bash
AN2DL_IMPL=impl_package OMP_NUM_THREADS=2 nice -n 19 uv run --locked --no-sync python -m unittest discover -s tmp/claude-independent-review/equivalence -p 'test_*.py'
```

## Coverage and tolerances

| Priority area | Test | Reference | Tolerance |
|---|---|---|---|
| Image preprocessing | EfficientNet 224 / mean-std 0.5 (research `arr` and production `load_image`), DINOv2 224 ImageNet (HP `load_image` and final adapter `image`), X58 noise-norm + asinh(/3) + 2×2 box | 8 clean fold-4 images | 1e-6 abs |
| C4/D4 transformations | Dell `view` and X58 `dihedral` exact outputs, D4 closure, C4 subgroup, orbit-average invariance; recorded index map between conventions | synthetic tensor | exact / 1e-6 |
| Architecture outputs | X58 SmallCNN, Shared C4 (584,170 params), C4CNN logits from a stored state dict and input (independent of init order); EfficientNet prefix/tail decomposition | stored weights / pretrained hash | 1e-5; 1e-4 for prefix |
| Checkpoint reconstruction | hash-pinned X58-010 fold-4 epoch-80 checkpoint vs recorded `ordinary.csv`; Dell W2-003 + W3-010i ×2 three-seed D4 vs recorded `seed_mean_oof.csv` | recorded GPU/XPU outputs | 1e-5 (golden), 2e-4 (recorded) |
| Learning-rate schedules | Dell epoch-wise warm-up × cosine floor 0.1 (final and research), HP step-wise warm-up + cosine (research and adapter), X58 `lr_at`, and actual `LambdaLR` stepping semantics | extracted expressions | 1e-12 |
| Weighted and macro F1 | dev OOF of HP, Dell, HP70/Dell30; synthetic case with a class absent from labels **and** predictions | research `score` | 12 decimals |
| Calibration | NLL, Brier, ECE-15, mean confidence (`dell_wave4_integrate.metrics`) | HP OOF | 10 decimals |
| Group bootstrap | `dell_wave3_ensemble.evaluate`, 200 reps, seed 42, paired deltas and percentile CI | dev OOF | 1e-12 |
| Probability aggregation | HP single / prob / logit modes on real fold-4 C4 logits; weighted fusion 0.7/0.3 | recorded OOF | 1e-7 / 1e-15 |
| Submission formatting | byte-identical CSV from the `final_inference` writer; validator acceptance and rejection of reordered / missing / label-10 / float labels | official template ids, synthetic probs | bytes |

## Results recorded on 2026-11-25

- `impl_research`: **26/26 pass** (28 s).
- `impl_mutant` (ImageNet normalisation instead of mean/std 0.5, flip on the wrong axis, cosine denominator 12 instead of 11, macro F1 without `labels=arange(10)`): **4/4 mutations detected**.
- Research cross-checks (`golden/MANIFEST.json`):
  - production and research loaders are bit-identical;
  - `tail(prefix(x)) == m(x)` exactly;
  - CPU checkpoint replays match recorded accelerator outputs to ≤ 5.4e-7;
  - HP C4 probability aggregation reproduces the HP OOF to 3e-8;
  - weighted fusion reproduces `hp_dell_70` to 1e-16.

## Known divergence that the package must decide explicitly

When a class is absent from both labels and predictions, `dell_wave3_ensemble.score` (macro over `labels=arange(10)`, counting the absent class as F1 0) and `final_inference.py` (macro over observed labels only) disagree: 0.0952 vs 0.1057 on the synthetic fixture. On real 10-class development data both agree. Pick one convention in the package and keep the corresponding test.

## Writing `impl_package.py`

Implement the same function names and signatures as `impl_research.py`, delegating to the package. Do not edit `golden/` to make tests pass. A deliberate numerical change needs a team decision, a rebuilt golden set and a note in the research log.
