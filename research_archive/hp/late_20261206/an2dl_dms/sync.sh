#!/usr/bin/env bash
# Every 3 min: Dell + HP finished DMS fold csv/json -> X58 ~/an2dl_dms/res/{dell,hp}. Stop: tmux kill-session -t dmssync
while true; do
  mkdir -p /tmp/dmsrel/dell /tmp/dmsrel/hp
  rsync -aq --include='*/' --include='fold?.csv' --include='fold?.json' --exclude='*' andre-dell:an2dl_dms/out/ /tmp/dmsrel/dell/ 2>/dev/null
  rsync -aq --include='*/' --include='fold?.csv' --include='fold?.json' --exclude='*' $HOME/an2dl_dms/out/ /tmp/dmsrel/hp/ 2>/dev/null
  rsync -aq /tmp/dmsrel/ x58-server-local:an2dl_dms/res/ 2>/dev/null
  rsync -aq andre-dell:an2dl_dms/queue.log /tmp/dmsrel/dell_queue.log 2>/dev/null; cp $HOME/an2dl_dms/queue.log /tmp/dmsrel/hp_queue.log 2>/dev/null
  rsync -aq /tmp/dmsrel/*_queue.log x58-server-local:an2dl_dms/res/ 2>/dev/null
  sleep 180
done
