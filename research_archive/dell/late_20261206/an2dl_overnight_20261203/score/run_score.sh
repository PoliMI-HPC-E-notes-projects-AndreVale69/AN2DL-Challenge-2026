#!/usr/bin/env bash
# Score Priority 1 on Dell from its own copies (inputs byte-identical to X58: HP6 OOF sha 65e6ef19.., k11 lp_s42 fold1 sha c66a8947..)
HY=$HOME/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
export OVN_KO=$HOME/an2dl_overnight_20261203/score/kaggle/out OVN_LPR=$HOME/an2dl_overnight_20261203/lpr \
  OVN_HP6=$HOME/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/hp/received_wave5_final_20261126/train/six_block
cd $HY && uv run --locked --no-sync python $HOME/an2dl_overnight_20261203/score/${1:-score_lpr.py}
