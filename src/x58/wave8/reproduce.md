# Reproduce X58 Wave 8

Development only: strict folds 1–4 (Wave 4 strict manifest, 2,104 images, 2,097 safety groups). Fold 0 is never loaded. No test images, no final fitting, no Kaggle.

## Environment

- **Machine:** X58. GTX 1050 Ti 4 GB, Xeon X5675, 11 GiB RAM.
- **Python:** `PY=$HOME/AN2DL-Challenge-2026/.venv/bin/python`. This is the same pinned environment Wave 5–7 used: Python 3.12.14, torch 2.14.1+cu126.
- **Inputs, read-only:**
  - `outputs/runs/x58/wave4/strict_manifest.csv` and `wave4/cache/clean128.npy` (N0 cache, hash-checked).
  - `wave5_overnight_robustness_20261126/raw_strict.npy` (raw 256 px uint8, hash-checked).
  - Wave 6 HP6 strict seed-42 OOF (`wave6_morphology_recovery_20261127/cross_machine/external/six_block_fold*`, verified by `hp_input`).
  - `~/an2dl_imgform/train_modes.csv` (acquisition mode labels, reporting only).

## Order (all from this directory)

```bash
$PY src/test_gcnn.py                       # architecture qualification -> qualification/equivariance.json
$PY src/normdiag.py                        # Stage A diagnostics + N* selection -> metrics/normdiag/
$PY src/fit.py shared_c4 N0 4              # A (the chain below waits for it)
bash run.sh                                # repro check, benchmarks, C, B, D, screen analysis, confirmation, optional E
$PY src/analyze.py screen                  # re-derivable at any time from saved CSVs
$PY src/analyze.py confirm C               # (example) confirmation + pooled heterogeneous evaluation
$PY src/tables.py                          # reports/tables.md, reports/compute.json
bash package.sh                            # SHA256SUMS
```

## Behaviour of the scripts

- **`fit.py`** resumes from `last.pt` at the last completed epoch. It refuses to resume if the configuration or source hashes drifted. Snapshots are kept at epochs 20/40/60/80.
- **`bench.py`** skips conditions that already exist. Rendered inputs are cached in `cache/` and excluded from `SHA256SUMS`, because they are regenerable.
- **N1 calibration models** (`cache/kmodel_fold{f}.pkl`) are calibrated on the training folds of fold *f* only. They are regenerated deterministically (HGB `random_state=0`).

## Determinism caveat

CUDA kernels are not forced to be deterministic, matching all earlier waves. A same-recipe rerun of the archived Wave 4 fold-4 baseline differed by −0.0116 weighted F1, with argmax agreement 0.92 (`metrics/reproduction_check.json`). Bit-exact training reproduction is therefore **not** expected. Inference from a saved checkpoint is deterministic: repeated inference max |Δ| = 0.
