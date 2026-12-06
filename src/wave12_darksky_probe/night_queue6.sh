#!/usr/bin/env bash
# Powered re-test: ls10 and rot at seeds 43, 44 (3-seed arms vs 3-seed baseline s42-44). No final fit.
set -u
R=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026
H=$R/outputs/runs/dell/darksky_probe_20261129
cd "$R"
export WAVE10_ROOT=$R PYTHONPATH=$HOME/.cache/uv/archive-v0/WJsZ0bTkPvUUDbtD:$HOME/.cache/uv/archive-v0/sxSefcG03il0Xsg_:$HOME/.cache/uv/archive-v0/Qs8EG1m1Qs0cwUja
for v in ls10 rot; do for s in 43 44; do
  echo "$(date -Is) start $v s$s" >> "$H/queue.log"
  SEED_OVERRIDE=$s uv run --locked --no-sync python -u "$H/variants.py" $v >> "$H/${v}_s$s.log" 2>&1
  echo "$(date -Is) end $v s$s rc=$?" >> "$H/queue.log"
done; done
echo "$(date -Is) queue6 done" >> "$H/queue.log"
