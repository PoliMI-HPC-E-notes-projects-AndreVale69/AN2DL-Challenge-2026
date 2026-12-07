#!/usr/bin/env bash
# 2026-11-30 17:40 queue10: ConvNeXt-S 3-seed result is all-positive (+.0022/+.0016/+.0054, bag +.0034) but the
# bootstrap P is .80 < .9, so add seeds 45/46 (paired with the existing D2_full base s45/s46) before wd01/ep24.
# queue9 keeps running wd01 s42; SKIP_wd01/SKIP_ep24 stop its remaining items and this queue takes them over.
set -u
R=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026
H=$R/outputs/runs/dell/darksky_probe_20261129
cd "$R"
while pgrep -f night_queue9.sh >/dev/null; do sleep 30; done
echo "$(date -Is) queue10 start (queue9 finished)" >> "$H/queue.log"
export WAVE10_ROOT=$R PYTHONPATH=$HOME/.cache/uv/archive-v0/WJsZ0bTkPvUUDbtD:$HOME/.cache/uv/archive-v0/sxSefcG03il0Xsg_:$HOME/.cache/uv/archive-v0/Qs8EG1m1Qs0cwUja
for job in cns:45 cns:46 wd01:43 wd01:44 ep24:42 ep24:43 ep24:44; do
  v=${job%%:*}; s=${job##*:}
  [ -e "$H/SKIP10_$v" ] && { echo "$(date -Is) skip $v s$s (queue10)" >> "$H/queue.log"; continue; }
  echo "$(date -Is) start $v s$s" >> "$H/queue.log"
  SEED_OVERRIDE=$s uv run --locked --no-sync python -u "$H/variants.py" $v >> "$H/${v}_s$s.log" 2>&1
  echo "$(date -Is) end $v s$s rc=$?" >> "$H/queue.log"
done
echo "$(date -Is) queue10 done" >> "$H/queue.log"
