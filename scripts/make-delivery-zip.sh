#!/usr/bin/env bash
# Build the notebook ZIP attached to the final email (CHALLENGE.md, "Report").
#
# The ZIP shows the whole process, from the first look at the data to the two submitted ensembles:
#   1_exploration/          src/experiments/exploration     (data, corruption analysis and removal, first models)
#   2_incremental_baseline/ src/experiments/incremental_baseline (CNN from scratch to fine-tuning, step by step)
#   3_final/                src/final                       (the members and ensembles that were submitted)
# Only executed notebooks go in: the course asks for fully executed notebooks with visible outputs. The two
# incremental-baseline notebooks that were never run to the end (L07c, L07f) are left out and listed in the index.
# The notebooks are copied as they are; the professor reads them, nothing has to run from the ZIP.
#
# Usage: scripts/make-delivery-zip.sh   ->  outputs/delivery/AN2DL2627_AlDenteLayers_notebooks.zip (git-ignored)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME=AN2DL2627_AlDenteLayers_notebooks
OUT="$ROOT/outputs/delivery"
DIR="$OUT/$NAME"
NOT_EXECUTED=(L07c_input_size.ipynb L07f_pooling_with_batch_norm.ipynb)

rm -rf "$DIR" "$OUT/$NAME.zip"
mkdir -p "$DIR/1_exploration" "$DIR/2_incremental_baseline" "$DIR/3_final"

cd "$ROOT"
# 1. Exploration: notebooks 01-12 and the helper modules they import.
cp src/experiments/exploration/*.ipynb src/experiments/exploration/*.py "$DIR/1_exploration/"
# 2. Incremental baseline: executed notebooks, the written report, its figures and the frozen protocol.
for nb in src/experiments/incremental_baseline/*.ipynb; do
    skip=0
    for x in "${NOT_EXECUTED[@]}"; do [[ "$(basename "$nb")" == "$x" ]] && skip=1; done
    [[ $skip == 1 ]] || cp "$nb" "$DIR/2_incremental_baseline/"
done
cp -r src/experiments/incremental_baseline/{REPORT.md,figures,protocol} "$DIR/2_incremental_baseline/"
# 3. Final: the delivery notebooks 00-08.
cp src/final/0[0-8]_*.ipynb "$DIR/3_final/"

# Refuse to ship a notebook with an unexecuted code cell or an error output.
python3 - "$DIR" <<'EOF'
import json, pathlib, sys
bad = []
for p in sorted(pathlib.Path(sys.argv[1]).rglob("*.ipynb")):
    cells = [c for c in json.loads(p.read_text())["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    if any(c.get("execution_count") is None for c in cells) or any(
            o.get("output_type") == "error" for c in cells for o in c.get("outputs", [])):
        bad.append(str(p))
if bad:
    sys.exit("not fully executed or with errors:\n  " + "\n  ".join(bad))
EOF

cat > "$DIR/README.md" <<'EOF'
# AN2DL 2026/27 challenge: Al Dente Layers, executed notebooks

The whole process, from the first look at the data to the two submitted ensembles. Every notebook is fully
executed; scores, tables and figures are visible in the output cells. Read the folders in order.

Final submissions:
- `W6-ViTL14-D4-s42-44_ctl` (best, public F1 0.8700) = 0.35 · mean(HP6, ViT-L) + 0.65 · mean(LP, B, L)
- `S-next-12` (public F1 0.8685) = 0.35 · HP6 + 0.65 · mean(LP, B, L, LPL)

## 1_exploration: understanding and cleaning the data, first models

| Notebook | Content |
|---|---|
| `01_dataset_reading` | the data, classes and imbalance; the corrupted images are found here |
| `02_corruption_analysis` | the two corruptions: grey copies (gain, noise, clipping) and the pasted cartoon ("alien") overlay |
| `03_corruption_detection` | the overlay detector (template matching + classical cues) and the removal list: 332 overlay, 982 grey, 28 borderline images |
| `04_data_preprocessing` | restoration and preprocessing of the clean images |
| `05_feature_engineering` | hand-made morphology features |
| `06_classical_baseline` | classical classifiers on those features |
| `07_cnn_baseline`, `08_cnn_long_training` | a small CNN trained from scratch, then for longer |
| `09`–`12_x58_wave*` | custom CNNs and geometry-aware models on the X58 machine |

`spaghetti_utils.py`, `galaxy_features.py` and `review_app.py` are the helpers these notebooks import.

## 2_incremental_baseline: from a CNN trained from scratch to fine-tuning, one change at a time

`L01` (look at the data) → `L02` naive baseline → `L03` honest validation → `L04` cleaning → `L05`/`L05b`
augmentation → `L06` test-time augmentation → `L07`, `L07b`, `L07d`, `L07e` a better CNN and its hyper-parameters by
cross-validation → `L09` transfer learning → `L10` fine-tuning. `REPORT.md` is the written account of every step,
with the figures in `figures/`; `protocol/` holds the frozen split used by all steps.
Not included: `L07c` (input size, interrupted) and `L07f` (pooling, planned but not run), which are not executed.

## 3_final: the submitted models

| Notebook | Content |
|---|---|
| `00_data_preparation` | applies the removal list of `03` (2,979 of 4,328 images kept), the strict 4-fold split, channel-order detector |
| `01_member_hp6_dinov2_vitb` | HP6: DINOv2 ViT-B/14, last 6 of 12 blocks fine-tuned |
| `02_member_vitl14_kaggle` | ViT-L: DINOv2 ViT-L/14, last 12 of 24 blocks, 3 seeds × 4 folds (Kaggle, 2 × T4) |
| `03_member_convnext_t_logpolar` | LP: DINOv3 ConvNeXt-T on the log-polar view |
| `04_member_convnext_b` | B: DINOv3 ConvNeXt-B |
| `05_member_convnext_l` | L: DINOv3 ConvNeXt-L |
| `06_member_convnext_l_logpolar` | LPL: DINOv3 ConvNeXt-L on the log-polar view |
| `07_final_ensembles` | member and ensemble out-of-fold scores and rebuild of both submitted CSV files |
| `08_report_benchmarks` | analyses and figures used in the report |

Each member notebook recomputes the strict out-of-fold scores, re-runs the final fit of the member (seed 42) on all
2,979 approved images with the submitted recipe, and compares it with the submitted model on a fixed test subset.
EOF

cd "$OUT" && zip -q -r -9 "$NAME.zip" "$NAME"
echo "$OUT/$NAME.zip: $(find "$NAME" -name '*.ipynb' | wc -l) notebooks, $(du -h "$NAME.zip" | cut -f1)"
