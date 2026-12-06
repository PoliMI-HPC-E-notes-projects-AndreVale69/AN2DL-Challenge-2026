#!/usr/bin/env bash
# Push replay kernels when a Kaggle GPU slot is free and the source regen kernel has completed.
cd /home/andre/AN2DL-Challenge-2026; K=scripts/kaggle-cli/kaggle-cli
st() { timeout 60 $K kernels status andrevale69/an2dl-$1 2>&1 | tail -1 | grep -oE 'QUEUED|RUNNING|COMPLETE|ERROR|CANCEL[A-Z]*' ; }
todo="${TODO:-lp cnb cnl}"
while [ -n "$todo" ]; do
  for a in $todo; do
    if [ "$(st regen-$a)" = "COMPLETE" ] && { [ "$a" != cnb ] || [ "$(st rpl-cnb)" != RUNNING ]; }; then
      r=$(timeout 300 $K kernels push -p /home/andre/an2dl_regen/replay/k_$a 2>&1 | tail -1)
      echo "$(date -u +%H:%M) push rpl-$a: $r"
      echo "$r" | grep -q successfully && todo=$(echo $todo | sed "s/\b$a\b//")
    fi
    [ "$(st regen-$a)" = "ERROR" ] && { echo "$(date -u +%H:%M) regen-$a ERROR"; todo=$(echo $todo | sed "s/\b$a\b//"); }
  done
  todo=$(echo $todo); [ -n "$todo" ] && sleep 300
done
echo "$(date -u +%H:%M) all replay kernels pushed"
