#!/usr/bin/env bash
# 2026-12-04: after the final fits, re-run ctl s42-44 folds 1-4 saving fold weights (out_save/). Resumable per fold.
K=$HOME/an2dl_overnight_20261203/k21dell
HY=$HOME/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
while ! grep -qE 'done|FAIL' $K/status_final.json; do sleep 60; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 K21DELL_THREADS=1
export K21DELL_JOBS=ctl:42:1,ctl:42:2,ctl:42:3,ctl:42:4,ctl:43:1,ctl:43:2,ctl:43:3,ctl:43:4,ctl:44:1,ctl:44:2,ctl:44:3,ctl:44:4
for try in 1 2 3; do
  [ -e $K/STOP ] && exit 0
  echo "$(date -Is) chain_save: start try $try" >> $K/resume.log
  cd $HY && uv run --locked --no-sync python -u $K/dell_k21save.py >> $K/save.log 2>&1 && { echo "$(date -Is) chain_save: done" >> $K/resume.log; exit 0; }
done
echo "$(date -Is) chain_save: FAIL" >> $K/resume.log
