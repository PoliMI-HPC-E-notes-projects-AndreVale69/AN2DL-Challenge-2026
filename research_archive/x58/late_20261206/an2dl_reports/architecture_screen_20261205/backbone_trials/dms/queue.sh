#!/usr/bin/env bash
# DMS matched-pair queue. Usage: queue.sh SEED ; needs DMS_BUNDLE DMS_IMG DMS_MB PYRUN (python launcher) exported. Resumable. Stop: touch STOP
L=$HOME/an2dl_dms; S=$1
for f in 1 2 3 4; do for a in dms dmc; do
  [ -e $L/STOP ] && { echo "$(date -Is) STOP" >> $L/queue.log; exit 0; }
  echo "$(date -Is) start $a $S $f" >> $L/queue.log
  $PYRUN $L/dms_train.py $a $S $f >> $L/${a}_s$S.log 2>&1 || { echo "$(date -Is) FAIL $a $S $f" >> $L/queue.log; exit 1; }
done; done; echo "$(date -Is) seed $S done" >> $L/queue.log
