#!/usr/bin/env bash
# HP chain v2 (2026-12-06 01:47): wait for DMS s43 queue, push dms_s43 fold models to Dell (Dell infers them), then MaxViT test inference here.
until grep -q "seed 43 done" ~/an2dl_dms/queue.log 2>/dev/null; do sleep 20; done
ssh andre-dell mkdir -p an2dl_dms/out/dms_s43 && scp -q ~/an2dl_dms/out/dms_s43/fold?_model.pt ~/an2dl_dms/out/dms_s43/fold?.csv andre-dell:an2dl_dms/out/dms_s43/ && ssh andre-dell touch an2dl_dms/out/dms_s43/PUSHED && echo "PUSHED s43 $(date -Is)" >> ~/an2dl_maxvit/test.log
cd ~/an2dl_maxvit && .venv/bin/python -I -u hp_maxvit_test.py >> test.log 2>&1
echo "CHAIN DONE $(date -Is)" >> ~/an2dl_maxvit/test.log
