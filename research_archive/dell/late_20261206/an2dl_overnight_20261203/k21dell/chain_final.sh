#!/usr/bin/env bash
# 2026-12-04: wait for the running OOF queue (ctl s42f4, s43, s44); relaunch it on failure (finished folds are skipped), then ctl final fits s42-44 + test inference.
K=$HOME/an2dl_overnight_20261203/k21dell
HY=$HOME/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
J=ctl:42:4,ctl:43:1,ctl:43:2,ctl:43:3,ctl:43:4,ctl:44:1,ctl:44:2,ctl:44:3,ctl:44:4
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 K21DELL_THREADS=1
for try in 1 2 3 4 5; do
  while pgrep -f 'k21dell/dell_k21.py' >/dev/null; do sleep 60; done
  grep -q done $K/status.json && break
  [ -e $K/STOP ] && exit 0
  echo "$(date -Is) chain: OOF queue not done ($(cat $K/status.json)); relaunch try $try" >> $K/resume.log
  K21DELL_JOBS=$J bash $K/queue.sh
done
echo "$(date -Is) chain: starting finals" >> $K/resume.log
printf '{"updated":"%s","state":"final_running"}\n' "$(date -Is)" > $K/status_final.json
cd $HY && uv run --locked --no-sync python -u $K/dell_k21final.py >> $K/final.log 2>&1 && st=done || st=FAIL
printf '{"updated":"%s","state":"%s"}\n' "$(date -Is)" "$st" > $K/status_final.json
echo "$(date -Is) chain: finals $st" >> $K/resume.log
