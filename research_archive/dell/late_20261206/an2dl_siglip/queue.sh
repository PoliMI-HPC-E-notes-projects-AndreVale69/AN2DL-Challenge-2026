#!/usr/bin/env bash
# SigLIP 2 B/16 in ctl slot, Dell XPU. Resumable per fold (finished folds skipped). Usage: SIG_JOBS=sig:42:1,... queue.sh
set -u; HY=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
cd "$HY"; uv run --locked --no-sync python -u $HOME/an2dl_siglip/dell_siglip.py >> $HOME/an2dl_siglip/run.log 2>&1; echo "EXIT $?" >> $HOME/an2dl_siglip/run.log
