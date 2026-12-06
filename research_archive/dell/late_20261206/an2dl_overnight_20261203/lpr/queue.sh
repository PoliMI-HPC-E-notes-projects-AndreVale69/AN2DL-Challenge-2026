#!/usr/bin/env bash
# Overnight 2026-12-03/04 Priority 1 queue (Dell XPU). Resumable: each call skips finished folds and resumes epochs from foldN_resume.pt.
# Order: matched pair on fold 1 first, then the pilot arm, then the remaining control folds. Touch STOP to stop between folds.
set -u
L=$HOME/an2dl_overnight_20261203/lpr; HY=$HOME/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
export LPR_BUNDLE=$HOME/an2dl_overnight_20261203/bundle1 LPR_IMG=$HY/data/train
cd "$HY"
for job in "lpr 42 1" "lpx 42 1" "lpr 42 2" "lpr 42 3" "lpr 42 4" "lpx 42 2" "lpx 42 3" "lpx 42 4"; do
  [ -e $L/STOP ] && { echo "$(date -Is) STOP" >> $L/queue.log; exit 0; }
  set -- $job; echo "$(date -Is) start $job" >> $L/queue.log
  printf '{"updated":"%s","running":"%s"}\n' "$(date -Is)" "$job" > $L/status.json
  uv run --locked --no-sync python -u $L/dell_lpr.py $1 $2 $3 >> $L/${1}_s$2.log 2>&1 || { echo "$(date -Is) FAIL $job" >> $L/queue.log; exit 1; }
  echo "$(date -Is) done $job" >> $L/queue.log
done
printf '{"updated":"%s","running":"none","state":"queue done"}\n' "$(date -Is)" > $L/status.json; echo "$(date -Is) queue done" >> $L/queue.log
