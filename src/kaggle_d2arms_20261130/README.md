# Kaggle T4x2 D2_full arm kernels and offline scorers (2026-11-30 / 12-01)

Code-only archive of `outputs/runs/hp/kaggle_d2arms_20261130/` (outputs are git-ignored; bundles, weights and OOF CSVs stay local).
`kernelN/run.py` are the private Kaggle kernels (`andrevale69/an2dl-d2arms-kN`); strict folds 1-4 only, fold 0 absent, test path blocked by an audit hook.
Scorers (`score_t4.py`, `score_div.py`, `nested_weight.py`, `mix_weights.py`, `astra_cpu.py`, `score_k10.py`, `ceiling_067.py`, `score_lp.py`) read merged OOF CSVs from `kaggle_out/out` next to them. Results and verdicts are in `src/RESEARCH_LOG_HP.md`.
