# HP late campaign archive — 2026-12-06

This is a preservation snapshot, not a refactor or a promotion of experimental models. Source files are copied from their original machine directories; existing tracked code is unchanged. The folder names preserve origin and experiment boundaries.

- `an2dl_replay`, `an2dl_k21hp`, `an2dl_maxvit`, `an2dl_dms`, `an2dl_w7`: replay, K21, MaxViT, morphology and later training/OOF scripts.
- `weight_edit_20261204`, `blur_probe_20261205`: calibration, weight-space and blur investigations; see `src/RESEARCH_LOG_HP.md`.
- `ensemble_recovery`, `research_reviews`: original combiner, partial freeze manifest and research review documents.
- `submissions/S-next-12.csv`: public score 0.8685 (informative, formal gate FAIL). Its SHA-256 matches the historical log and the independently replayed twelve-component blend. `replay_s_next12.py` reproduces the exact bytes with the original component probability CSVs (not included here); the replay was tested on HP.

## Scope and reproducibility

- Archive includes selected source, run scripts, experiment protocols, compact reports and result metadata. Historical copies may overlap tracked source or other machines; preserve them until deduplication on the integration branch.
- Runtime paths, machine-specific configurations and external artifacts remain as originally used. Dataset, model weights, feature caches, virtual environments, credentials, raw training logs and bulk intermediate arrays are deliberately outside Git. Original checksum files may refer to artifacts not copied here.
- See `VALIDATION.json` for static checks and `SHA256SUMS` for archived file integrity. Static checks do not imply end-to-end retraining or validation of a method.
- No changes to the existing statistical acceptance gate, sealed folds, or final-model selection are implied.
