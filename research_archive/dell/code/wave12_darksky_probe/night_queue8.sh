#!/usr/bin/env bash
# 2026-11-30: DINOv3 ConvNeXt-Small arm (cns), seeds 42-44 each, strict folds 1-4. No final fit.
set -u
R=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026
H=$R/outputs/runs/dell/darksky_probe_20261129
cd "$R"
while pgrep -f night_queue7.sh >/dev/null; do sleep 60; done
export WAVE10_ROOT=$R PYTHONPATH=$HOME/.cache/uv/archive-v0/WJsZ0bTkPvUUDbtD:$HOME/.cache/uv/archive-v0/sxSefcG03il0Xsg_:$HOME/.cache/uv/archive-v0/Qs8EG1m1Qs0cwUja
for v in cns; do for s in 42 43 44; do
  echo "$(date -Is) start $v s$s" >> "$H/queue.log"
  SEED_OVERRIDE=$s uv run --locked --no-sync python -u "$H/variants.py" $v >> "$H/${v}_s$s.log" 2>&1
  echo "$(date -Is) end $v s$s rc=$?" >> "$H/queue.log"
done; done
echo "$(date -Is) queue8 done" >> "$H/queue.log"
