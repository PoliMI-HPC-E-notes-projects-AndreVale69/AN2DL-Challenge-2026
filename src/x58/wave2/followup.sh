#!/usr/bin/env bash
set -euo pipefail
cd /home/andre/AN2DL-X58
export UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv
export PATH=/home/andre/.local/bin:$PATH PYTHONUNBUFFERED=1
base=outputs/runs/x58/wave2
while systemctl --user is-active --quiet an2dl-x58-wave2-core.service; do sleep 30; done
for a in shared matched baseline; do
    test -s "$base/oof/$a/metadata.json" || { echo "Core incomplete; refusing follow-up"; exit 1; }
done
# One smaller-model screen; use the same 16-image microbatch as original Shared C4.
run_small() {
    uv run --locked --no-sync python src/x58/wave2/fit_release.py --id "small_shared_fold4_seed$1" --arch small_shared --seed "$1" --micro 16 --fold 4 --manifest outputs/manifests/data_manifest_v1.csv --split outputs/splits/split_v1.csv
}
echo "$(date -Is) SMALL SHARED SCREEN"
run_small 42
# Predeclare conservative accuracy-cost gate for selecting the seed-replication candidate.
candidate=$(python3 - <<'PY'
import json
from pathlib import Path
p=Path('outputs/runs/x58/wave2')
a=json.loads((p/'fold4/X58-010_shared_c4_128_seed42/metadata.json').read_text())
b=json.loads((p/'fixed/small_shared_fold4_seed42/metadata.json').read_text())
fa=a['policies']['ordinary']['metrics']['weighted_f1']; fb=b['policies']['ordinary']['metrics']['weighted_f1']
gate=dict(original_f1=fa,smaller_f1=fb,original_elapsed_s=a['training_elapsed_s'],smaller_elapsed_s=b['training_elapsed_s'],rule='smaller within 0.005 F1 and at least 20% faster on fold 4',selected='small_shared' if fb>=fa-.005 and b['training_elapsed_s']<=.8*a['training_elapsed_s'] else 'shared')
(p/'seed_candidate_gate.json').write_text(json.dumps(gate,indent=2)); print(gate['selected'])
PY
)
echo "$(date -Is) SEED CANDIDATE $candidate"
for seed in 43 44; do
    if [[ "$candidate" == small_shared ]]; then run_small "$seed"
    else
        id="shared_fold4_seed$seed"; mkdir -p "$base/raw/$id"
        uv run --locked --no-sync python src/x58/wave2/train_fixed.py --id "$id" --arch multiview --size 128 --seed "$seed" --inner 4 --micro 16 --epochs 80 2>&1 | tee "$base/raw/$id/train.log"
    fi
done
uv run --locked --no-sync python src/x58/wave2/seed_summary.py "$candidate"
echo "$(date -Is) FOLLOWUP COMPLETE"
