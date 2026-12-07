#!/usr/bin/env bash
set -euo pipefail
cd /home/andre/AN2DL-X58
export UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv
export PYTHONUNBUFFERED=1
export PATH=/home/andre/.local/bin:$PATH
base=outputs/runs/x58
while systemctl --user is-active --quiet an2dl-x58-001.service; do sleep 10; done
if [[ ! -s "$base/X58-001_smallcnn128_seed42/results.json" ]]; then echo 'Baseline did not complete; stopping queue'; exit 1; fi
# Explicitly ordered seed-42, fold-4 wave. Each candidate is resource-gated;
# no fold 0, test inference, or submission. Stop on a training failure.
run() {
  local id=$1 arch=$2 size=$3 probe="$base/$1/probe.json" batch
  echo "$(date -Is) PROBE $id"
  if ! uv run --locked --no-sync python src/x58/architectures/probe.py "$arch" "$size" "$probe"; then echo "SKIP $id: resource/throughput gate"; uv run --locked --no-sync python src/x58/architectures/summarize.py; return 0; fi
  batch=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$probe")
  echo "$(date -Is) START $id microbatch=$batch"
  uv run --locked --no-sync python src/x58/architectures/run_variant.py --id "$id" --arch "$arch" --size "$size" --micro "$batch" --epochs 80 2>&1 | tee "$base/$id/train.log"
  uv run --locked --no-sync python src/x58/architectures/summarize.py
}
uv run --locked --no-sync python src/x58/architectures/summarize.py
run X58-002_smallcnn192_seed42 baseline 192
run X58-003_smallcnn256_seed42 baseline 256
run X58-004_widecnn128_seed42 wide 128
run X58-005_residual128_seed42 residual 128
run X58-010_shared_c4_128_seed42 multiview 128
run X58-011_c4_matched_cnn128_seed42 c4_matched 128
run X58-012_group_c4_128_seed42 c4 128
echo "$(date -Is) WAVE COMPLETE"
