#!/usr/bin/env bash
# Cron watchdog for the Wave 11 completion campaign supervisor (HP).
# Starts the supervisor only if it is not running (flock in the supervisor), the
# campaign is not finished and no STOP file exists. Safe to run every few minutes.
#   stop:    touch outputs/runs/hp/campaign_w11_completion_20261129/STOP
#   remove:  crontab -l | grep -v hp-campaign-watchdog | crontab -
set -u
REPO=/home/andre/AN2DL-HP-foundation
C=$REPO/outputs/runs/hp/campaign_w11_completion_20261129
export PATH=/home/andre/.local/bin:/usr/local/bin:/usr/bin:/bin
mkdir -p "$C"
[ -e "$C/STOP" ] && exit 0
# top-level state only (the history list keeps old "finished_*" entries, which must not block a resumed campaign)
if [ -f "$C/state.json" ] && python3 -c 'import json,sys; sys.exit(0 if str(json.load(open(sys.argv[1])).get("state","")).startswith(("finished","halted")) else 1)' "$C/state.json"; then exit 0; fi
# already running? (non-blocking probe of the supervisor's own lock)
exec 9>>"$C/supervisor.lock"
if ! flock -n 9; then exit 0; fi
flock -u 9; exec 9>&-
cd "$REPO" || exit 1
echo "$(date -Is) watchdog: starting supervisor" >> "$C/watchdog.log"
setsid nohup uv run --locked --no-sync python -u src/hp_campaign_supervisor.py >> "$C/supervisor.out" 2>&1 < /dev/null &
