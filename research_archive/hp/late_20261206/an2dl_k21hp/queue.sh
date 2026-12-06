#!/usr/bin/env bash
# 2026-12-04: k21 ctl (HP6 recipe) seed 42 strict folds 1-4 on HP GTX 1050 CUDA FP32 (2x16 accumulation). Resumable per fold.
set -u; K=$HOME/an2dl_k21hp
cd $HOME/AN2DL-HP-foundation; printf '{"updated":"%s","state":"running"}\n' "$(date -Is)" > $K/status.json
uv run --locked --no-sync python -u $K/hp_k21.py >> $K/run.log 2>&1 && st=done || st=FAIL
printf '{"updated":"%s","state":"%s"}\n' "$(date -Is)" "$st" > $K/status.json
