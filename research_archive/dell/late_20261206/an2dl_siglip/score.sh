#!/usr/bin/env bash
# score.sh ARM_ROOT ARM [SEEDS] -- same inputs/env as ~/an2dl_overnight_20261203/score/run_score.sh
HY=$HOME/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
export OVN_KO=$HOME/an2dl_overnight_20261203/score/kaggle/out \
  OVN_HP6=$HOME/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/hp/received_wave5_final_20261126/train/six_block
cd $HY && uv run --locked --no-sync python $HOME/an2dl_siglip/score_ctlslot.py "$@"
