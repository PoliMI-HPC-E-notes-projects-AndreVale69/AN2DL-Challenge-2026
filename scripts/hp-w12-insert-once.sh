#!/usr/bin/env bash
# One-shot (cron, every 5 min): once Wave 11 (wave11_resume) is complete, restart the
# supervisor at that task boundary so it reloads its task list with the new
# wave12_asinh task. The interrupted next task resumes from its own checkpoints.
# Removes its own cron line when done. Tag: hp-campaign-watchdog
set -u
REPO=/home/andre/AN2DL-HP-foundation
C=$REPO/outputs/runs/hp/campaign_w11_completion_20261129
DONE=$C/w12_insert_done
LOG=$C/watchdog.log
[ -e "$DONE" ] && { crontab -l | grep -v hp-w12-insert-once | crontab -; exit 0; }
python3 - "$C/state.json" <<'EOF' || exit 0
import json,sys
s=json.load(open(sys.argv[1]))
t=s.get("tasks",{})
ok=t.get("wave11_resume",{}).get("status")=="complete" and t.get("wave12_asinh",{}).get("status") is None
sys.exit(0 if ok else 1)
EOF
[ -e "$C/STOP" ] && exit 0
echo "$(date -Is) w12-insert: wave11 complete; restarting supervisor to load wave12_asinh" >> "$LOG"
touch "$C/STOP"
for i in $(seq 1 120); do
  exec 9>>"$C/supervisor.lock"
  if flock -n 9; then flock -u 9; exec 9>&-; break; fi
  exec 9>&-; sleep 5
done
rm -f "$C/STOP"
touch "$DONE"
/home/andre/AN2DL-HP-foundation/scripts/hp-campaign-watchdog.sh
echo "$(date -Is) w12-insert: supervisor restarted" >> "$LOG"
crontab -l | grep -v hp-w12-insert-once | crontab -
