#!/usr/bin/env bash
set -euo pipefail
cd /home/andre/AN2DL-X58
export UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv
export PATH=/home/andre/.local/bin:$PATH PYTHONUNBUFFERED=1
base=outputs/runs/x58/wave2
run() {
  local name=$1 arch=$2 micro=$3 fold=$4 seed=42 id
  id="${name}_fold${fold}_seed${seed}"
  echo "$(date -Is) START $id"
  mkdir -p "$base/raw/$id"
  uv run --locked --no-sync python src/x58/wave2/train_fixed.py --id "$id" --arch "$arch" --size 128 --seed "$seed" --inner "$fold" --micro "$micro" --epochs 80 2>&1 | tee "$base/raw/$id/train.log"
  echo "$(date -Is) FIXED EXPORT COMPLETE $id"
}
for name in shared matched baseline; do
  case "$name" in shared) arch=multiview; micro=16;; matched) arch=c4_matched; micro=64;; baseline) arch=baseline; micro=64;; esac
  for fold in 1 2 3; do run "$name" "$arch" "$micro" "$fold"; done
  uv run --locked --no-sync python src/x58/wave2/aggregate.py "$name"
  bash src/x58/wave2/bundle.sh "$name"
  echo "$(date -Is) OOF READY FOR DELL $name"
done
echo "$(date -Is) CORE CONFIRMATION COMPLETE"
