#!/usr/bin/env bash
# Priority 2 local fallback (2026-12-04): k21 ctl vs llrd, seed 42, strict folds 1-4 on Dell XPU bf16. Resumable per fold (rerun skips finished folds).
set -u; K=$HOME/an2dl_overnight_20261203/k21dell
HY=/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
cd "$HY"; printf '{"updated":"%s","state":"running"}\n' "$(date -Is)" > $K/status.json
uv run --locked --no-sync python -u $K/dell_k21.py >> $K/run.log 2>&1 && st=done || st=FAIL
printf '{"updated":"%s","state":"%s"}\n' "$(date -Is)" "$st" > $K/status.json
