#!/usr/bin/env bash
# Resume the k21dell queue only when no dotnet build (VBCSCompiler/MSBuild) has run for 10 min and the CPU package is < 70 C.
K=$HOME/an2dl_overnight_20261203/k21dell; q=0
while true; do
  [ -e $K/STOP ] && { echo "$(date -Is) STOP" >> $K/resume.log; exit 0; }
  t=$(cat /sys/class/hwmon/hwmon*/temp1_input 2>/dev/null | sort -n | tail -1)
  if pgrep -f 'VBCSCompiler|MSBuild.dll' >/dev/null || [ "${t:-99000}" -ge 70000 ]; then q=0; else q=$((q+1)); fi
  if [ $q -ge 20 ]; then echo "$(date -Is) quiet; resuming queue" >> $K/resume.log; bash $K/queue.sh; st=$(cat $K/status.json); echo "$(date -Is) queue exit $st" >> $K/resume.log
    grep -q done $K/status.json && exit 0; q=0; fi
  sleep 30
done
