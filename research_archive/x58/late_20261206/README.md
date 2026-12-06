# X58 late campaign archive — 2026-12-06

This is a preservation snapshot, not a refactor or a promotion of experimental models. Source files are copied from their original machine directories; existing tracked code is unchanged. The folder names preserve origin and experiment boundaries.

- `an2dl_regen`, `an2dl_vitl`: regeneration/replay and Kaggle ViT-L source and metadata.
- `an2dl_dms`, `an2dl_imgform`, `an2dl_wave6`, `an2dl_w7`, `masked_patch_adaptation`: morphology experiments and original smoke notebook.
- `an2dl_reports`: Wave 6/7 preregistrations, reports, scores, architecture screening and selected diagnostics. Wave 6 report preserves the distinction between public score and formal promotion.
- `submissions`: six Wave 6 predictions with aligned probability CSVs and original provenance; 13b/13c reference predictions. All eight label CSVs have 14,736 unique ordered IDs and valid labels; all six probability files sum to one and reproduce their respective labels by argmax. ViT-L and SigLIP2 both report 0.8700 publicly; ViT-L is exploratory (OOF +0.00149 vs 13b, P=.78, matched -0.00034, gate FAIL). The archived report retains 13b as formally selected (0.8698).

## Scope and reproducibility

- Archive includes selected source, run scripts, experiment protocols, compact reports and result metadata. Historical copies may overlap tracked source or other machines; preserve them until deduplication on the integration branch.
- Runtime paths, machine-specific configurations and external artifacts remain as originally used. Dataset, model weights, feature caches, virtual environments, credentials, raw training logs and bulk intermediate arrays are deliberately outside Git. Original checksum files may refer to artifacts not copied here.
- See `VALIDATION.json` for static checks and `SHA256SUMS` for archived file integrity. Static checks do not imply end-to-end retraining or validation of a method.
- No changes to the existing statistical acceptance gate, sealed folds, or final-model selection are implied.
