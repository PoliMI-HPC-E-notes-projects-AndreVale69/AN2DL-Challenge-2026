#!/usr/bin/env bash
# 2026-12-01: more final seeds, B s44 then L s45 (fit+infer each). STOP4 file in this dir stops between steps.
set -u
HY=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
W=$HY/outputs/runs/dell/wave11_foundation_optimization_20261128
cd "$HY"; export WAVE10_ROOT=$HY PYTHONPATH=$HOME/.cache/uv/archive-v0/WJsZ0bTkPvUUDbtD:$HOME/.cache/uv/archive-v0/sxSefcG03il0Xsg_:$HOME/.cache/uv/archive-v0/Qs8EG1m1Qs0cwUja
for job in "final_cnb_20261130 s8cnb.py 44" "final_cnl_20261130 s8cnl.py 45"; do
  set -- $job; O=$W/$1
  for c in fit infer; do
    [ -e $W/STOP4 ] && { echo "$(date -Is) STOP" >> $W/queue4.log; exit 0; }
    echo "$(date -Is) $1 $c s$3" >> $W/queue4.log
    uv run --locked --no-sync python -u $O/$2 $c $3 >> $O/${c}_s$3.log 2>&1 || { echo "$(date -Is) FAIL $1 $c s$3" >> $W/queue4.log; exit 1; }
  done
done
echo "$(date -Is) queue done" >> $W/queue4.log
