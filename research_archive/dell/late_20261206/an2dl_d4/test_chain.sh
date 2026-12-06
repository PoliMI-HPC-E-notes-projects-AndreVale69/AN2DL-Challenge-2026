#!/usr/bin/env bash
HY=$HOME/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 K21DELL_THREADS=1
export K21DELL_JOBS=ctl:42:1,ctl:42:2,ctl:42:3,ctl:42:4,ctl:43:1,ctl:43:2,ctl:43:3,ctl:43:4,ctl:44:1,ctl:44:2,ctl:44:3,ctl:44:4
cd $HY
for try in 1 2 3; do [ -e $HOME/an2dl_d4/STOP ] && exit 0; uv run --locked --no-sync python -u $HOME/an2dl_d4/dell_d4_test.py >> $HOME/an2dl_d4/test.log 2>&1 && exit 0; done
