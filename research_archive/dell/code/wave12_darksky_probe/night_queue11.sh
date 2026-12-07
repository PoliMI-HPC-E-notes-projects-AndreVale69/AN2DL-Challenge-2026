#!/usr/bin/env bash
# 2026-11-30 20:15 queue11: ConvNeXt-B (cnb). Kaggle T4 3 seeds: bag blend +.0099, P 1.00, NLL better every seed,
# but s43 per-seed -.0019. Dell replicates on its own D2_full base seeds 45,46 then 42-44.
# Sequential, shared accelerator lock as before.
set -u
R=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026
H=$R/outputs/runs/dell/darksky_probe_20261129
cd "$R"
echo "$(date -Is) queue11 start" >> "$H/queue.log"
export WAVE10_ROOT=$R PYTHONPATH=$HOME/.cache/uv/archive-v0/WJsZ0bTkPvUUDbtD:$HOME/.cache/uv/archive-v0/sxSefcG03il0Xsg_:$HOME/.cache/uv/archive-v0/Qs8EG1m1Qs0cwUja
for job in cnb:45 cnb:46 cnb:42 cnb:43 cnb:44; do
  v=${job%%:*}; s=${job##*:}
  [ -e "$H/SKIP11_$v" ] && { echo "$(date -Is) skip $v s$s (queue11)" >> "$H/queue.log"; continue; }
  echo "$(date -Is) start $v s$s" >> "$H/queue.log"
  SEED_OVERRIDE=$s uv run --locked --no-sync python -u "$H/variants.py" $v >> "$H/${v}_s$s.log" 2>&1
  echo "$(date -Is) end $v s$s rc=$?" >> "$H/queue.log"
done
echo "$(date -Is) queue11 done" >> "$H/queue.log"
