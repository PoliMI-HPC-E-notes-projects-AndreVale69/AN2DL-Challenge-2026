#!/usr/bin/env bash
# Pull finished DMS fold CSV/JSON from Dell (via HP) and HP, copy X58's own, then score. X58 cannot ssh to Dell/HP directly.
R=$HOME/an2dl_dms/res; mkdir -p $R/dell $R/hp $R/x58
for a in dms_s44 dmc_s44; do [ -d $HOME/an2dl_dms/out/$a ] && mkdir -p $R/x58/$a && cp $HOME/an2dl_dms/out/$a/fold?.csv $HOME/an2dl_dms/out/$a/fold?.json $R/x58/$a/ 2>/dev/null; done
cd /home/andre/AN2DL-Challenge-2026 && uv run --locked --no-sync python $HOME/an2dl_dms/score_dms.py "$@"
