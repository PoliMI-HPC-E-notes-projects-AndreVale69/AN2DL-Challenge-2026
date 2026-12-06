# DELL late campaign archive — 2026-12-06

This is a preservation snapshot, not a refactor or a promotion of experimental models. Source files are copied from their original machine directories; existing tracked code is unchanged. The folder names preserve origin and experiment boundaries.

- `wave11_final_fits`: RGB policy, final CNB/CNL/LP/LPL and adaptive-radius LPR fit/combination scripts and configs.
- `an2dl_overnight_20261203`, `an2dl_d4`, `an2dl_mpa_20261205`: overnight gates, K21/LLRD, D4 and masked patch adaptation.
- `an2dl_dms`, `an2dl_lpaux`, `an2dl_siglip`, `an2dl_imgform`, `an2dl_w7`, `an2dl_vitl_eval`: late probes and scoring/replay scripts.
- `historical`: original astronomy research brief (historical hypotheses, not current verified rules).

## Scope and reproducibility

- Archive includes selected source, run scripts, experiment protocols, compact reports and result metadata. Historical copies may overlap tracked source or other machines; preserve them until deduplication on the integration branch.
- Runtime paths, machine-specific configurations and external artifacts remain as originally used. Dataset, model weights, feature caches, virtual environments, credentials, raw training logs and bulk intermediate arrays are deliberately outside Git. Original checksum files may refer to artifacts not copied here.
- See `VALIDATION.json` for static checks and `SHA256SUMS` for archived file integrity. Static checks do not imply end-to-end retraining or validation of a method.
- No changes to the existing statistical acceptance gate, sealed folds, or final-model selection are implied.
