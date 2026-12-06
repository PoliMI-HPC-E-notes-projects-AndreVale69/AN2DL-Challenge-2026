#!/usr/bin/env bash
# X58 chain (2026-12-06): wait for DMS s44 queue, then DMS s44 test inference.
until grep -q "seed 44 done" ~/an2dl_dms/queue.log 2>/dev/null; do sleep 30; done
cd ~/AN2DL-Challenge-2026 && export DMS_BUNDLE=$HOME/AN2DL-X58/outputs/runs/x58/overnight_20261203/bundle1 DMS_IMG=$HOME/AN2DL-Challenge-2026/data/train LPT_BUNDLE=$HOME/AN2DL-X58/outputs/runs/x58/overnight_20261203/bundle1 LPT_TEST=$HOME/AN2DL-Challenge-2026/data/test LPT_RO=$HOME/hp_port/inputs/test_rgb_order.csv LPT_PROCS=4
uv run --locked --no-sync python -u ~/an2dl_dms/test_infer_lp.py ~/an2dl_dms/out/dms_s44 >> ~/an2dl_dms/test_s44.log 2>&1
echo "CHAIN DONE $(date -Is)" >> ~/an2dl_dms/test_s44.log
