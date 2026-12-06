#!/usr/bin/env bash
# lpaux seed queue (resumable: finished folds skipped, epochs resume). Usage: queue.sh SEED. Stop between folds: touch STOP
L=$HOME/an2dl_lpaux; S=${1:-42}
for f in 1 2 3 4; do for a in lpa lpc; do
  [ -e $L/STOP ] && { echo "$(date -Is) STOP" >> $L/queue.log; exit 0; }
  echo "$(date -Is) start $a $S $f" >> $L/queue.log
  $L/run.sh $a $S $f >> $L/${a}_s$S.log 2>&1 || { echo "$(date -Is) FAIL $a $S $f" >> $L/queue.log; exit 1; }
done; done; echo "$(date -Is) seed $S done" >> $L/queue.log
