#!/usr/bin/env bash
# Cron watchdog for the Kaggle offload daemon (CPU only on HP). The daemon holds its own
# flock, so a running instance makes this a no-op. Stop: touch .../kaggle_offload_20261129/STOP
set -u
REPO=/home/andre/AN2DL-HP-foundation; OFF=$REPO/outputs/runs/hp/kaggle_offload_20261129
export PATH=/home/andre/.local/bin:/usr/local/bin:/usr/bin:/bin
[ -e "$OFF/STOP" ] && exit 0
grep -q '"done"' "$OFF/state.json" 2>/dev/null && exit 0
exec 9>>"$OFF/daemon.lock"; flock -n 9 || exit 0; flock -u 9; exec 9>&-
cd "$REPO" || exit 1
setsid nohup uv run --locked --no-sync python -u src/hp_kaggle_offload.py daemon >> "$OFF/daemon.out" 2>&1 < /dev/null &
