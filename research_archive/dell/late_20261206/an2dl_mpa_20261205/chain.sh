#!/usr/bin/env bash
# MPA pilot chain (2026-12-05): stage 2 adaptation, then stage 3 ctl-recipe s42 folds 1-4 from the adapted weights. Choices frozen.
M=$HOME/an2dl_mpa_20261205
HY=$HOME/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 K21DELL_THREADS=1 MPA_THREADS=1
cd $HY
echo '{"status":"adapting"}' > $M/status.json
[ -f $M/adapted.pth ] || uv run --locked --no-sync python -u $M/mpa_adapt.py >> $M/adapt.log 2>&1 || { echo '{"status":"FAIL adapt"}' > $M/status.json; exit 1; }
echo '{"status":"classifier"}' > $M/status.json
export K21DELL_JOBS=mpa:42:1,mpa:42:2,mpa:42:3,mpa:42:4
for try in 1 2 3; do
  [ -e $M/STOP ] && exit 0
  uv run --locked --no-sync python -u $M/mpa_ctl.py >> $M/ctl.log 2>&1 && { echo '{"status":"done"}' > $M/status.json; exit 0; }
done
echo '{"status":"FAIL classifier"}' > $M/status.json
