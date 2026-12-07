#!/usr/bin/env bash
# Extra unmodified D2_full seeds 45, 46 (baseline noise distribution + seed-bag OOF). No final fit.
set -u
R=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026
H=$R/outputs/runs/dell/darksky_probe_20261129
cd "$R"
export WAVE10_ROOT=$R PYTHONPATH=$HOME/.cache/uv/archive-v0/WJsZ0bTkPvUUDbtD:$HOME/.cache/uv/archive-v0/sxSefcG03il0Xsg_:$HOME/.cache/uv/archive-v0/Qs8EG1m1Qs0cwUja
for s in 45 46; do
  echo "$(date -Is) start base s$s" >> "$H/queue.log"
  SEED_OVERRIDE=$s uv run --locked --no-sync python -u "$H/variants.py" base >> "$H/base_s$s.log" 2>&1
  echo "$(date -Is) end base s$s rc=$?" >> "$H/queue.log"
done
echo "$(date -Is) queue5 done" >> "$H/queue.log"
