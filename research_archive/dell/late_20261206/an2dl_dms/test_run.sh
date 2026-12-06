#!/usr/bin/env bash
HY=$HOME/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
export DMS_BUNDLE=$HOME/an2dl_overnight_20261203/bundle1 DMS_IMG=$HY/data/train LPT_BUNDLE=$HOME/an2dl_overnight_20261203/bundle1 LPT_TEST=$HOME/hp6dell/data/test LPT_RO=$HOME/hp6dell/inputs/test_rgb_order.csv
cd $HY && uv run --locked --no-sync python -u $HOME/an2dl_dms/test_infer_lp.py "$@"
