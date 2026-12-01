#!/usr/bin/env bash
# 2026-11-30 master queue (replaces queue7/8 after res256 s42): priority order from Astra 6.2 + logbook.
# res256 s43,s44 -> cns s42-44 -> wd01 s42-44 -> ep24 s42-44 -> res320 s42-44 (last; drop if res256 fails).
set -u
R=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026
H=$R/outputs/runs/dell/darksky_probe_20261129
cd "$R"
while kill -0 1224196 2>/dev/null; do sleep 30; done   # running res256 s42 (orphaned from queue7)
echo "$(date -Is) end res256 s42 (orphan finished)" >> "$H/queue.log"
export WAVE10_ROOT=$R PYTHONPATH=$HOME/.cache/uv/archive-v0/WJsZ0bTkPvUUDbtD:$HOME/.cache/uv/archive-v0/sxSefcG03il0Xsg_:$HOME/.cache/uv/archive-v0/Qs8EG1m1Qs0cwUja
for job in res256:43 res256:44 cns:42 cns:43 cns:44 wd01:42 wd01:43 wd01:44 ep24:42 ep24:43 ep24:44 res320:42 res320:43 res320:44; do
  v=${job%%:*}; s=${job##*:}
  [ -e "$H/SKIP_$v" ] && { echo "$(date -Is) skip $v s$s" >> "$H/queue.log"; continue; }
  echo "$(date -Is) start $v s$s" >> "$H/queue.log"
  SEED_OVERRIDE=$s uv run --locked --no-sync python -u "$H/variants.py" $v >> "$H/${v}_s$s.log" 2>&1
  echo "$(date -Is) end $v s$s rc=$?" >> "$H/queue.log"
done
echo "$(date -Is) queue9 done" >> "$H/queue.log"
