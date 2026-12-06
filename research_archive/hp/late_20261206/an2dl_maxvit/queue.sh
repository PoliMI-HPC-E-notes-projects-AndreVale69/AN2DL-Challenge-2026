#!/usr/bin/env bash
# MaxViT-T ctl-slot pilot on HP GTX 1050. Resumable per fold. Stop: tmux kill-session -t mxv42
cd $HOME/an2dl_maxvit && .venv/bin/python -I -u hp_maxvit.py >> run.log 2>&1; echo "EXIT $?" >> run.log
