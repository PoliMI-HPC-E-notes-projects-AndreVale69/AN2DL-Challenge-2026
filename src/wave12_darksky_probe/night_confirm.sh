#!/usr/bin/env bash
# After night_queue.sh: every seed-42 variant that PASSED is re-run at seed 43 and scored against the
# existing D2_full seed-43 run (next_refinement full224_seed43) with the same gate. Nothing is promoted
# automatically; no final fit, no test inference.
set -u
R=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026
H=$R/outputs/runs/dell/darksky_probe_20261129
cd "$R"
export WAVE10_ROOT=$R PYTHONPATH=$HOME/.cache/uv/archive-v0/WJsZ0bTkPvUUDbtD:$HOME/.cache/uv/archive-v0/sxSefcG03il0Xsg_:$HOME/.cache/uv/archive-v0/Qs8EG1m1Qs0cwUja
until grep -q "queue done" "$H/queue.log" 2>/dev/null; do sleep 30; done
PASS=$(python3 -c "import json;d=json.load(open('$H/variants_results.json'));print(' '.join(k.replace('D2_full_','') for k,v in d.items() if v['verdict']=='PASS'))")
echo "$(date -Is) confirm candidates: [${PASS}]" >> "$H/queue.log"
for v in $PASS; do
  echo "$(date -Is) confirm start $v s43" >> "$H/queue.log"
  SEED_OVERRIDE=43 uv run --locked --no-sync python -u "$H/variants.py" "$v" >> "$H/${v}_s43.log" 2>&1
  echo "$(date -Is) confirm end $v rc=$?" >> "$H/queue.log"
done
[ -n "$PASS" ] && BASE=$R/outputs/runs/dell/wave11_foundation_optimization_20261128/next_refinement_20261129/jobs/full224_seed43 \
  JOBS=confirm TAG=confirm uv run --locked --no-sync python "$H/score.py" >> "$H/queue.log" 2>&1
echo "$(date -Is) confirm done" >> "$H/queue.log"
