#!/usr/bin/env bash
# S-next-8 ConvNeXt-L final fits (after the cnb s42 queue stops): fit+infer per seed (42, 43), so partial bags are usable early. Resumable.
set -u
HY=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
O=$HY/outputs/runs/dell/wave11_foundation_optimization_20261128/final_cnl_20261130
D=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/dell/darksky_probe_20261129
while ! grep -qE "STOP|queue done|FAIL" $HY/outputs/runs/dell/wave11_foundation_optimization_20261128/final_cnb_20261130/queue.log; do sleep 30; done
cd "$HY"; export WAVE10_ROOT=$HY PYTHONPATH=$HOME/.cache/uv/archive-v0/WJsZ0bTkPvUUDbtD:$HOME/.cache/uv/archive-v0/sxSefcG03il0Xsg_:$HOME/.cache/uv/archive-v0/Qs8EG1m1Qs0cwUja
for s in 42 43; do
  for c in fit infer; do
    [ -e $O/STOP ] && { echo "$(date -Is) STOP" >> $O/queue.log; exit 0; }
    echo "$(date -Is) $c s$s" >> $O/queue.log
    uv run --locked --no-sync python -u $O/s8cnl.py $c $s >> $O/${c}_s$s.log 2>&1 || { echo "$(date -Is) FAIL $c s$s" >> $O/queue.log; exit 1; }
  done
done
echo "$(date -Is) queue done" >> $O/queue.log
