# Final delivery notebooks

These notebooks show the pipeline behind our two final Kaggle submissions:

| Submission | Recipe | Strict OOF weighted F1 | Public LB |
|---|---|---|---|
| `S-next-12.csv` | 0.35·HP6 + 0.65·mean(LP, B, L, LPL) | 0.8521 | 0.8685 |
| `W6-ViTL14-D4-s42-44_ctl.csv` | 0.35·mean(HP6, ViT-L bag) + 0.65·mean(LP, B, L) | 0.8535 | 0.8700 |

Both CSV files are in `submissions/`, and `07_final_ensembles.ipynb` rebuilds them byte for byte.

| Notebook | Content | Executed on |
|---|---|---|
| `00_data_preparation` | clean population (2,979 / 4,328), strict 4-fold development split, channel-order detector and test scan | X58 (CPU) |
| `01_member_hp6_dinov2_vitb` | DINOv2 ViT-B/14, last 6 blocks fine-tuned (HP6) | HP (GTX 1050) |
| `02_member_vitl14_kaggle` | DINOv2 ViT-L/14, last 12 blocks, 3 seeds × 4 folds | Kaggle (2×T4) |
| `03_member_convnext_t_logpolar` | DINOv3 ConvNeXt-T on log-polar input (LP) | X58 (GTX 1050 Ti) |
| `04_member_convnext_b` | DINOv3 ConvNeXt-B (B) | Dell (Intel Arc XPU) |
| `05_member_convnext_l` | DINOv3 ConvNeXt-L (L) | Dell (Intel Arc XPU) |
| `06_member_convnext_l_logpolar` | DINOv3 ConvNeXt-L on log-polar input (LPL) | Dell (Intel Arc XPU) |
| `07_final_ensembles` | member and ensemble OOF scores, bootstrap comparisons, rebuild of both submissions, agreement with the retrained members | X58 (CPU) |
| `08_report_benchmarks` | analyses and figures of the report: OOF vs public LB, weight sweep, leave-one-out, seed bagging, per-class F1, error overlap, calibration, bootstrap; writes `docs/report/figures/` | X58 (CPU) |

## What each member notebook does

1. Recomputes the strict out-of-fold (OOF) scores from the stored per-fold predictions: per fold, per seed and for the seed bag. Retraining all 4 folds × all seeds would take about 30 GPU-hours.
2. Runs the **final fit** of the member for seed 42 on all 2,979 approved images, with the exact recipe that was submitted.
3. Predicts a fixed random subset of 2,048 test images with the retrained model, including the selective channel-order correction and TTA. It then compares the result with (a) the submitted checkpoint re-run by the same code, and (b) the submitted seed bag.

The ViT-L notebook is a Kaggle kernel: it trains the fold models and predicts the full test set.

## Reproducing

The environment is the root uv project (see the repository README); run the notebooks with `uv run --locked --no-sync jupyter ...`. Paths come from environment variables with defaults relative to the repository, so nothing machine-specific is hard-coded:

| Variable | Default | Content |
|---|---|---|
| `AN2DL_DATA` | `data/` | competition data (`train.csv`, `sample_submission.csv`, `train/`, `test/`) |
| `AN2DL_INPUTS` | `src/final/inputs/` | small shared inputs (committed) |
| `AN2DL_WEIGHTS` | `outputs/weights/` | public pretrained weights (see below) |
| `AN2DL_OOF` | `outputs/oof/` | stored per-fold OOF predictions, `<arm>_s<seed>/fold<k>.csv` |
| `AN2DL_REF` | `outputs/ref/` | submitted checkpoints and probabilities (optional reproduction check) |
| `AN2DL_ENS` | `outputs/ens/` | member test/OOF probabilities used by the ensembles |
| `AN2DL_WORK` | `outputs/final/<member>/` | where a run writes its checkpoint and predictions |
| `AN2DL_SMOKE=1` | off | quick end-to-end test (64 images, 2 epochs) |

Pretrained weights (general-purpose, public; sha256 in `outputs/weights/SHA256SUMS`):

* `convnext_{tiny,base,large}.dinov3_lvd1689m.model.safetensors` (timm DINOv3 ConvNeXt);
* `dinov2_vitb14_pretrain.pth` plus a clone of `facebookresearch/dinov2` (model code) for HP6, and the ViT-L/14 equivalent for notebook 02.

Large artefacts (weights, checkpoints, OOF and test probabilities) are not in git. They are kept on the team machines and in the team's private archive.

## Editing

The notebooks are generated from the percent-format sources in `_build/` (`python src/final/_build/build.py [--force] [names]`). The builder never overwrites a notebook that already contains outputs unless `--force` is given.
