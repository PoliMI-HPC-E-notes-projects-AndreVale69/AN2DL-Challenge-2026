#!/usr/bin/env bash
# Dell night queue 2026-11-29: wait for the dark-sky probe, then label-handling variants, then score.
set -u
R=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026
H=$R/outputs/runs/dell/darksky_probe_20261129
cd "$R"
export WAVE10_ROOT=$R PYTHONPATH=$HOME/.cache/uv/archive-v0/WJsZ0bTkPvUUDbtD:$HOME/.cache/uv/archive-v0/sxSefcG03il0Xsg_:$HOME/.cache/uv/archive-v0/Qs8EG1m1Qs0cwUja
until [ -e "$H/results.json" ]; do sleep 20; done
for v in ${VARIANTS:-ls10 cwsqrt}; do
  echo "$(date -Is) start $v" >> "$H/queue.log"
  uv run --locked --no-sync python -u "$H/variants.py" "$v" >> "$H/$v.log" 2>&1
  echo "$(date -Is) end $v rc=$?" >> "$H/queue.log"
  uv run --locked --no-sync python "$H/score.py" >> "$H/queue.log" 2>&1
done
echo "$(date -Is) queue done" >> "$H/queue.log"
