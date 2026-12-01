#!/usr/bin/env bash
# Wave 8 chain (one GPU job at a time, flock-guarded, resumable, one bounded retry per step).
# A (shared_c4/N0 fold4) was launched first by hand with the same fit.py; the chain waits for it.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/AN2DL-Challenge-2026/.venv/bin/python}
exec 9>.chain.lock; flock -n 9 || { echo 'DUPLICATE CHAIN BLOCKED'; exit 1; }
status(){ printf '{"utc":"%s","status":"%s"}\n' "$(date -u +%FT%TZ)" "$1" > .status.tmp && mv .status.tmp status.json; echo "STATUS $(date -u +%T) $1"; }
step(){ for try in 1 2; do $PY -u "$@" && return 0; echo "STEP FAILED ($*) try $try"; sleep 20; done; status "FAILED $*"; exit 1; }
NO_NEW=$(date -d '2026-11-28T05:15:00Z' +%s)
can_train(){ [ "$(date +%s)" -lt "$NO_NEW" ]; }
fitb(){ # arch norm fold [extra inference-only norm]
  can_train || { echo "SKIP fit $* (no new training after 05:15 UTC)"; return 1; }
  status "FIT $1 $2 fold$3"; step src/fit.py "$1" "$2" "$3" 2>&1 | tee -a "logs/fit_$1_$2_fold$3.log" | grep -E 'COMPLETE|RESUME|THERMAL|Error|error' ; [ -f "runs/$1_$2_seed43_fold$3/metadata.json" ] || { status "FAILED fit $*"; exit 1; }
  status "BENCH $1 $2 fold$3"; step src/bench.py run "$1" "$2" "$3"
  [ $# -ge 4 ] && step src/bench.py run "$1" "$2" "$3" "$4"
  return 0; }
gate(){ $PY -c "import json,sys;g=json.load(open('metrics/screen_fold4/analysis.json'))['gates'];sys.exit(0 if g.get('$1',{}).get('passed') else 1)"; }
status "WAIT_NORMDIAG"; until [ -f metrics/normdiag/gallery_class0.png ]; do sleep 30; done
NSTAR=$($PY -c "import json;print(json.load(open('metrics/normdiag/normdiag.json'))['selection']['selected'])")
echo "N* = $NSTAR"

status "WAIT_A"; until [ -f runs/shared_c4_N0_seed43_fold4/metadata.json ]; do sleep 30; done
step src/repro.py
status "BENCH A + archived controls"
step src/bench.py run shared_c4 N0 4
step src/bench.py run shared_c4 N0 4 N1
step src/bench.py run shared_c4 N0 4 N2
for f in 1 2 3 4; do step src/bench.py w4 $f N0; done
for f in 1 2 3; do step src/bench.py w4 $f N1 identity blur_0.7 blur_1.0 skyblur_0.7 mixture_A noise_8; done
for f in 1 2 3 4; do step src/bench.py w4 $f N2 identity blur_0.7 blur_1.0 skyblur_0.7; done

fitb resgc4 N0 4 N1                                     # C
if [ "$NSTAR" != "None" ]; then fitb shared_c4 "$NSTAR" 4; fitb resgc4 "$NSTAR" 4; fi   # B, D
status "SCREEN ANALYSIS"; step src/analyze.py screen

REPRO=$($PY -c "import json;print(int(json.load(open('metrics/reproduction_check.json'))['accepted']))")
CONF=""
for arm in C B D; do
  gate $arm || { echo "arm $arm: screen FAIL -> no confirmation"; continue; }
  case $arm in C) a=resgc4; n=N0; x=N1;; B) a=shared_c4; n=$NSTAR; x="";; D) a=resgc4; n=$NSTAR; x="";; esac
  if [ "$REPRO" != "1" ]; then for f in 1 2 3; do fitb shared_c4 N0 $f N1 || break; done; fi
  ok=1; for f in 1 2 3; do fitb $a $n $f $x || { ok=0; break; }; done
  [ $ok = 1 ] && CONF="${CONF:+$CONF,}$arm"
done
if [ -n "$CONF" ]; then status "CONFIRM ANALYSIS $CONF"; step src/analyze.py confirm "$CONF"; fi
fitb resgc4_max N0 4 && step src/analyze.py screen      # E, optional ablation (time permitting)
status "COMPLETE chain (confirmed arms: ${CONF:-none})"
