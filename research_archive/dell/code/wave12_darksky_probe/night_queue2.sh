#!/usr/bin/env bash
# Stage 2 (after night_confirm.sh): continuous-rotation augmentation `rot`, scored with the same gate;
# confirmed at seed 43 if it passes. Sequential with the other stages (shared accelerator lock).
set -u
R=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026
H=$R/outputs/runs/dell/darksky_probe_20261129
cd "$R"
export WAVE10_ROOT=$R PYTHONPATH=$HOME/.cache/uv/archive-v0/WJsZ0bTkPvUUDbtD:$HOME/.cache/uv/archive-v0/sxSefcG03il0Xsg_:$HOME/.cache/uv/archive-v0/Qs8EG1m1Qs0cwUja
until grep -q "confirm done" "$H/queue.log" 2>/dev/null; do sleep 30; done
for v in ${VARIANTS2:-rot}; do
  echo "$(date -Is) start $v" >> "$H/queue.log"
  uv run --locked --no-sync python -u "$H/variants.py" "$v" >> "$H/$v.log" 2>&1
  echo "$(date -Is) end $v rc=$?" >> "$H/queue.log"
done
uv run --locked --no-sync python "$H/score.py" >> "$H/queue.log" 2>&1
for v in ${VARIANTS2:-rot}; do
  ok=$(python3 -c "import json;print(json.load(open('$H/variants_results.json')).get('D2_full_$v',{}).get('verdict'))")
  if [ "$ok" = PASS ]; then
    echo "$(date -Is) confirm start $v s43" >> "$H/queue.log"
    SEED_OVERRIDE=43 uv run --locked --no-sync python -u "$H/variants.py" "$v" >> "$H/${v}_s43.log" 2>&1
    BASE=$R/outputs/runs/dell/wave11_foundation_optimization_20261128/next_refinement_20261129/jobs/full224_seed43 \
      JOBS=confirm TAG=confirm uv run --locked --no-sync python "$H/score.py" >> "$H/queue.log" 2>&1
  fi
done
echo "$(date -Is) queue2 done" >> "$H/queue.log"
