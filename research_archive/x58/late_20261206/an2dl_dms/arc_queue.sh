#!/usr/bin/env bash
# H3 arc queue (PREREG_WAVE7.md). Usage: arc_queue.sh SEED ; needs DMS_BUNDLE DMS_IMG DMS_MB PYRUN exported. Resumable.
L=$HOME/an2dl_dms; S=$1
for f in 1 2 3 4; do
  echo "$(date -Is) start arc $S $f" >> $L/arc_queue.log
  $PYRUN $L/arc_train.py arc $S $f >> $L/arc_s$S.log 2>&1 || { echo "$(date -Is) FAIL arc $S $f" >> $L/arc_queue.log; exit 1; }
done; echo "$(date -Is) arc seed $S done" >> $L/arc_queue.log
