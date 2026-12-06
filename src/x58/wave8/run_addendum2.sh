#!/usr/bin/env bash
# Addenda after the fold-4 screen: H_D (protocol_addendum2_HD.json) then H_div (protocol_addendum_Hdiv.json), then E' ablation.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/AN2DL-Challenge-2026/.venv/bin/python}
exec 9>.chain.lock; flock -n 9 || { echo 'LOCK HELD'; exit 1; }
status(){ printf '{"utc":"%s","status":"%s"}\n' "$(date -u +%FT%TZ)" "ADDENDA $1" > .status.tmp && mv .status.tmp status.json; echo "STATUS $(date -u +%T) $1"; }
step(){ for try in 1 2; do $PY -u "$@" && return 0; echo "STEP FAILED ($*) try $try"; sleep 20; done; status "FAILED $*"; exit 1; }
NO_NEW=$(date -d '2026-11-28T05:15:00Z' +%s)
fitb(){ [ "$(date +%s)" -lt "$NO_NEW" ] || { echo "SKIP fit $* (05:15 cutoff)"; return 1; }
  status "FIT $1 $2 fold$3"; step src/fit.py "$1" "$2" "$3" 2>&1 | tee -a "logs/fit_$1_$2_fold$3.log" | grep -E 'COMPLETE|RESUME|THERMAL|Error'
  [ -f "runs/$1_$2_seed43_fold$3/metadata.json" ] || { status "FAILED fit $*"; exit 1; }
  status "BENCH $1 $2 fold$3"; step src/bench.py run "$1" "$2" "$3"; [ $# -ge 4 ] && step src/bench.py run "$1" "$2" "$3" "$4"; return 0; }
a=1; for f in 1 2 3; do fitb shared_c4 N0 $f N1 || a=0; done
d=1; for f in 1 2 3; do fitb resgc4 N2 $f || d=0; done
if [ $a = 1 ] && [ $d = 1 ]; then status "ANALYSIS H_D"; step src/hd.py; step src/analyze.py confirm D; fi
c=1; for f in 1 2 3; do fitb resgc4 N0 $f N1 || c=0; done
if [ $a = 1 ] && [ $c = 1 ]; then status "ANALYSIS H_div"; step src/hdiv.py; step src/analyze.py confirm C; fi
fitb resgc4_max N2 4 && echo "E' done"
status "COMPLETE (A=$a D=$d C=$c)"
