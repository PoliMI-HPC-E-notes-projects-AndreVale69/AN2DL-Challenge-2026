#!/usr/bin/env bash
# Addendum H_div (configs/protocol_addendum_Hdiv.json). Waits for the main chain to release its lock (one GPU job at a time).
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/AN2DL-Challenge-2026/.venv/bin/python}
exec 9>.chain.lock; echo "waiting for main chain lock $(date -u +%T)"; flock 9; echo "lock acquired $(date -u +%T)"
status(){ printf '{"utc":"%s","status":"%s"}\n' "$(date -u +%FT%TZ)" "ADDENDUM $1" > .status.tmp && mv .status.tmp status.json; echo "STATUS $(date -u +%T) $1"; }
step(){ for try in 1 2; do $PY -u "$@" && return 0; echo "STEP FAILED ($*) try $try"; sleep 20; done; status "FAILED $*"; exit 1; }
NO_NEW=$(date -d '2026-11-28T05:15:00Z' +%s)
fitb(){ [ "$(date +%s)" -lt "$NO_NEW" ] || { echo "SKIP fit $* (05:15 cutoff)"; return 1; }
  status "FIT $1 $2 fold$3"; step src/fit.py "$1" "$2" "$3" 2>&1 | tee -a "logs/fit_$1_$2_fold$3.log" | grep -E 'COMPLETE|RESUME|THERMAL|Error'
  [ -f "runs/$1_$2_seed43_fold$3/metadata.json" ] || { status "FAILED fit $*"; exit 1; }
  status "BENCH $1 $2 fold$3"; step src/bench.py run "$1" "$2" "$3"; [ $# -ge 4 ] && step src/bench.py run "$1" "$2" "$3" "$4"; return 0; }
ok=1
for f in 1 2 3; do fitb shared_c4 N0 $f N1 || ok=0; done
for f in 1 2 3; do fitb resgc4 N0 $f N1 || ok=0; done
if [ $ok = 1 ]; then status "ANALYSIS"; step src/hdiv.py; step src/analyze.py confirm C; status "COMPLETE"; else status "INCOMPLETE (cutoff)"; fi
