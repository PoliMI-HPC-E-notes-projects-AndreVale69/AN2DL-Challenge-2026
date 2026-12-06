#!/usr/bin/env bash
# run.sh ARM SEED [FOLDS] -- Dell XPU, k11 bundle and data as dell_lpr queue.sh
HY=$HOME/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
export LPR_BUNDLE=$HOME/an2dl_overnight_20261203/bundle1 LPR_IMG=$HY/data/train
cd "$HY" && uv run --locked --no-sync python -u $HOME/an2dl_lpaux/dell_lpaux.py "$@"
