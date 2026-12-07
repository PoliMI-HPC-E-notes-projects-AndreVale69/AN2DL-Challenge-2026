# Kaggle D2_full arm kernels and offline scorers (2026-11-30 / 12-03)

Code-only archive of `outputs/runs/hp/kaggle_d2arms_20261130/` (outputs are git-ignored; bundles, weights and OOF CSVs stay local).
`kernelN/run.py` are the private Kaggle kernels (`andrevale69/an2dl-d2arms-kN`); strict folds 1-4 only, fold 0 absent.
k2-k15 are T4x2 OOF-only kernels with the test path blocked by an audit hook. From k16 on, some kernels read the unlabelled test images:
k16/k16b/k18 for instructor-approved pseudo-labelling with our own models (validated fold-honestly), k21 for per-fold test predictions only (never training on test).
k20/k20p/k21 target TPU v5e-8 (torch_xla, `xmp.spawn`, one independent job per core); k20/k20p never left the queue and were deleted.
Scorers (`score_*.py`, `nested_weight.py`, `mix_weights.py`, `astra_cpu.py`, `ceiling_067.py`, `prior_shift.py`) read merged OOF CSVs from
`kaggle_out/out` / `dl_kN/` next to them, are predeclared before the corresponding results, and gate every candidate against deployed 10c
(bag d >= .003, paired seeds, fold-stratified group bootstrap P >= .9). `colab/run.py` is the Colab variant of the arm runner.
Results and verdicts are in `src/RESEARCH_LOG_HP.md`.
