#!/usr/bin/env bash
# 2026-12-01: log-polar Tiny final fits (s10lp.py) seeds 42,43,44 after queue4 stops (STOP4 set by hand after cnb s44 fit; cnb s44 inference and L s45 deferred).
set -u
HY=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
W=$HY/outputs/runs/dell/wave11_foundation_optimization_20261128; O=$W/final_lp_20261201
while ! grep -qE "STOP|queue done|FAIL" $W/queue4.log; do sleep 30; done
cd "$HY"; export WAVE10_ROOT=$HY PYTHONPATH=$HOME/.cache/uv/archive-v0/WJsZ0bTkPvUUDbtD:$HOME/.cache/uv/archive-v0/sxSefcG03il0Xsg_:$HOME/.cache/uv/archive-v0/Qs8EG1m1Qs0cwUja
for s in 42 43 44; do
  for c in fit infer; do
    [ -e $O/STOP ] && { echo "$(date -Is) STOP" >> $O/queue.log; exit 0; }
    echo "$(date -Is) $c s$s" >> $O/queue.log
    uv run --locked --no-sync python -u $O/s10lp.py $c $s >> $O/${c}_s$s.log 2>&1 || { echo "$(date -Is) FAIL $c s$s" >> $O/queue.log; exit 1; }
  done
done
echo "$(date -Is) queue done" >> $O/queue.log
