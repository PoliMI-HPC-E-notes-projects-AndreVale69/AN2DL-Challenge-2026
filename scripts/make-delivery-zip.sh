#!/usr/bin/env bash
# Build the notebook ZIP attached to the final email (CHALLENGE.md, "Report").
#
# The ZIP is the academic submission, not the research archive: it holds the notebooks that demonstrate what the
# three-page report describes (docs/report/main.tex), in the order of the report:
#   1_data/               Dataset Description and Pre-processing: the data, the corruptions, the removal list
#   2_early_experiments/  E01-E03: baselines without pretraining, rotation-invariant CNN, partial DINOv2 fine-tuning
#   3_final/              E03-E06 and the two submissions: the members, the ensembles, the report benchmarks
#   inputs/               the small manifests the final notebooks read (removal ledger, splits, detector)
#   helpers/              the modules the data and early notebooks import
# The rest of the research (incremental baseline, other machine waves) stays in the repository.
#
# Only fully executed notebooks without error outputs are packed. To fit the e-mail limit, embedded PNG outputs
# larger than 400 kB (image galleries) are re-encoded as JPEG at the same resolution, in the ZIP copy only; text,
# tables and numbers are untouched.
#
# Usage: scripts/make-delivery-zip.sh   ->  outputs/delivery/AN2DL2627_AlDenteLayers_notebooks.zip (git-ignored)
# Needs python3 and ImageMagick (magick).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME=AN2DL2627_AlDenteLayers_notebooks
OUT="$ROOT/outputs/delivery"
DIR="$OUT/$NAME"
EXP=src/experiments/exploration
LIMIT_MB=24

rm -rf "$DIR" "$OUT/$NAME.zip"
mkdir -p "$DIR"/{1_data,2_early_experiments,3_final,inputs,helpers}
cd "$ROOT"

# source -> name in the ZIP (the README maps every notebook back to its repository path)
copy() { cp "$1" "$DIR/$2"; }
copy $EXP/01_dataset_reading.ipynb                                  1_data/01_dataset_reading.ipynb
copy $EXP/02_corruption_analysis.ipynb                              1_data/02_corruption_analysis.ipynb
copy $EXP/03_corruption_detection.ipynb                             1_data/03_corruption_detection.ipynb
copy $EXP/06_classical_baseline.ipynb                               2_early_experiments/E01a_gradient_boosting_on_features.ipynb
copy $EXP/08_cnn_long_training.ipynb                                2_early_experiments/E01b_cnn_from_scratch.ipynb
copy $EXP/10_x58_wave2.ipynb                                        2_early_experiments/E02_shared_c4_cnn.ipynb
copy research_archive/hp/code/hp_04_foundation_model_wave4.ipynb    2_early_experiments/E03_dinov2_finetuning_depth.ipynb
cp src/final/0[0-8]_*.ipynb "$DIR/3_final/"
cp src/final/inputs/* "$DIR/inputs/"
cp $EXP/{spaghetti_utils,galaxy_features}.py "$DIR/helpers/"
cp pyproject.toml uv.lock "$DIR/"

python3 - "$DIR" <<'EOF'
import base64, json, pathlib, subprocess, sys
bad = []
for p in sorted(pathlib.Path(sys.argv[1]).rglob("*.ipynb")):
    nb = json.loads(p.read_text())
    cells = [c for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    if any(c.get("execution_count") is None for c in cells) or any(
            o.get("output_type") == "error" for c in cells for o in c.get("outputs", [])):
        bad.append(str(p))
    for c in cells:
        for o in c.get("outputs", []):
            data = o.get("data", {})
            png = data.get("image/png")
            if png is None:
                continue
            raw = base64.b64decode("".join(png) if isinstance(png, list) else png)
            if len(raw) < 400_000:
                continue
            jpg = subprocess.run(["magick", "png:-", "-background", "white", "-flatten", "-quality", "88", "jpg:-"],
                                 input=raw, capture_output=True, check=True).stdout
            del data["image/png"]
            data["image/jpeg"] = base64.b64encode(jpg).decode()
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
if bad:
    sys.exit("not fully executed or with errors:\n  " + "\n  ".join(bad))
EOF

cat > "$DIR/README.md" <<'EOF'
# AN2DL 2026/27 challenge: Al Dente Layers, executed notebooks

These notebooks demonstrate what our report describes, in the order of the report. Every notebook is fully
executed: scores, tables and figures are visible in the output cells.

Final submissions:
- `W6-ViTL14-D4-s42-44_ctl` (best, public F1 0.8700) = $0.35 \cdot$ mean(HP6, ViT-L) $+\, 0.65 \cdot$ mean(LP, B, L)
- `S-next-12` (public F1 0.8685) = $0.35 \cdot$ HP6 $+\, 0.65 \cdot$ mean(LP, B, L, LPL)

## From report section to notebook

| Report | Notebook | What it shows |
|---|---|---|
| 1 Dataset | `1_data/01_dataset_reading` | the 10 classes and their imbalance, image statistics; the corrupted images are first found here |
| 2 Pre-processing | `1_data/02_corruption_analysis` | the two corruptions: grey photometric copies, and one pasted cartoon overlay in 4 rotations and several scales |
| 2 Pre-processing | `1_data/03_corruption_detection` | the overlay detector (template matching + classical cues, two thresholds) and the removal list: 332 overlay, 982 grey, 28 borderline |
| 2 Pre-processing | `3_final/00_data_preparation` | the final clean population (2,979 of 4,328), the strict split (folds 1-4, 2,104 images), the channel-order detector and the test scan (4,522 permuted images) |
| E01 | `2_early_experiments/E01a_gradient_boosting_on_features` | gradient boosting on 36 hand-made scalar features (0.620 on the clean validation fold; all 172 features score lower) |
| E01 | `2_early_experiments/E01b_cnn_from_scratch` | 4-block CNN from scratch, 80 epochs, 3 seeds, D4 TTA (0.736 $\pm$ 0.013 single, 0.745 ensemble) |
| E02 | `2_early_experiments/E02_shared_c4_cnn` | CNN with filters shared over the four $90^\circ$ rotations (Shared-C4), fixed-schedule confirmation |
| E03 | `2_early_experiments/E03_dinov2_finetuning_depth` | DINOv2 ViT-B/14: fine-tuning the last 2 vs 4 blocks, out-of-fold, bootstrap and calibration (the 6-block HP6 follows in `3_final/01`) |
| E03 | `3_final/01_member_hp6_dinov2_vitb` | HP6: DINOv2 ViT-B/14, last 6 of 12 blocks |
| E04 | `3_final/03`-`06` | the ConvNeXt members: LP (ConvNeXt-T, log-polar), B, L, LPL (ConvNeXt-L, log-polar) |
| E06 | `3_final/02_member_vitl14_kaggle` | ViT-L: DINOv2 ViT-L/14, last 12 of 24 blocks, 3 seeds of 4 fold models (Kaggle, 2 T4 GPUs) |
| E05-E06 | `3_final/07_final_ensembles` | member and ensemble out-of-fold scores, bootstrap, and the rebuild of both submitted CSV files |
| all tables, Additional Material | `3_final/08_report_benchmarks` | every report figure; offline vs public score of all 50 submissions (including the E03 EfficientNetV2-S row), weight sweep, leave-one-out, seed bagging, calibration |

Each member notebook (`3_final/01`, `03`-`06`) recomputes the strict out-of-fold scores, re-runs the final fit of the
member (seed 42) on all 2,979 clean images with the submitted recipe, and compares the re-trained model with the
submitted one on a fixed subset of test images.

## Inputs and external artefacts

`inputs/` holds every small manifest the final notebooks read:

| File | Content |
|---|---|
| `membership_ledger.csv` | every training image with its category and whether it is kept (the removal list of `03`) |
| `final_train.csv` | the 2,979 clean training images and labels |
| `strict_development.csv` | the strict split: fold and safety group of the 2,104 development images |
| `rgb_order_model.json` | the channel-order detector (logistic regression coefficients) |
| `kaggle_submissions.csv` | all team submissions with their public scores (used by `08`) |

**Provenance.** These manifests are not written by the delivered notebooks: they were produced during development,
before the final models were trained, and then frozen. They contain decisions, not results, and none of them uses test
labels or leaderboard feedback.
- The removal categories (grey copies, alien overlays, uncertain and blank images) are computed in `1_data/02` and `03`.
  The near-duplicate families, the safety groups and the strict split come from our duplicate-audit scripts
  (`research_archive/hp/code/hp_wave5_audit.py` and `hp_independent_v3_hp6.py` in the repository), which also remove the 6
  images whose families carry conflicting labels.
- The channel-order detector was fitted by `research_archive/dell/code/wave12_targeted_refinement/submit_selective.py`;
  `3_final/00` fits it again from the raw images and shows that it flags the same test images.
- `3_final/00` checks every manifest against the raw `train.csv`: same ids and labels, 2,979 kept images, folds 1-4 only,
  and no safety group shared between folds.
- `kaggle_submissions.csv` was exported with `kaggle competitions submissions an2dl2627 --csv` on 6 Dec 2026.

Not included, and how to obtain them:
- **Competition data** (`train.csv`, `sample_submission.csv`, `train/`, `test/`): the Kaggle competition `an2dl2627`,
  which may not be redistributed. The notebooks read it from `AN2DL_DATA` (default `data/`).
- **Pretrained weights**, all public and general-purpose: DINOv2 ViT-B/14 and ViT-L/14 (`facebookresearch/dinov2`
  via `torch.hub`, Apache-2.0) and DINOv3 ConvNeXt-T/B/L (`timm/convnext_{tiny,base,large}.dinov3_lvd1689m` on
  Hugging Face, DINOv3 License). Read from `AN2DL_WEIGHTS`.
- **Trained checkpoints, out-of-fold and test probabilities** (several GB): regenerated by the member notebooks
  (`3_final/01`-`06`), which write them to `AN2DL_WORK`; `07` and `08` read the stored copies from `AN2DL_OOF` and
  `AN2DL_ENS`. Available from the team on request.
- **Environment**: Python 3.12 and PyTorch 2.14.1, pinned in `pyproject.toml` and `uv.lock`
  (`uv sync --locked`, then `uv run --locked --no-sync jupyter lab`).

`helpers/` holds the modules imported by `1_data` and `2_early_experiments` (`spaghetti_utils.py`: paths and
reading; `galaxy_features.py`: the 172 features).
The early-experiment notebooks are the executed records of runs made on the team machines with the training
scripts of our repository; the paths printed in their outputs refer to those machines.

Large image galleries in the outputs are stored as JPEG instead of PNG to keep the archive small.
EOF

cd "$OUT" && zip -q -r -9 "$NAME.zip" "$NAME"
SIZE=$(du -m "$NAME.zip" | cut -f1)
echo "$OUT/$NAME.zip: $(find "$NAME" -name '*.ipynb' | wc -l) notebooks, ${SIZE} MB"
[[ $SIZE -le $LIMIT_MB ]] || { echo "larger than ${LIMIT_MB} MB" >&2; exit 1; }
