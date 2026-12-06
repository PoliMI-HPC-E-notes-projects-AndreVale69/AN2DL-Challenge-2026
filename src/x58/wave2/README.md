# X58 Wave 2 reproducibility
Run in /home/andre/AN2DL-X58, exp/x58-custom-cnn, using existing locked venv:
```bash
export UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv
export PATH=/home/andre/.local/bin:$PATH
```
- export_fixed.py: recover last.pt on the exact held-out development fold. Metadata includes source/checkpoint/prediction hashes. Never uses fold0/test.
- train_fixed.py: frozen original training loop, raw best outputs exploratory, primary fixed exports separate. Run IDs must be unique. Resume uses original --resume support; not tested in Wave2.
- confirm.sh: serial 9 missing-fold runs; aggregate.py validates complete 2382-row OOF and group-bootstrap statistics. Do not rerun the entire script over existing completed runs.
- followup.sh: waits for core OOF success, screens smaller Shared C4, then two seeds by predeclared accuracy/time gate.
- fit_release.py: explicit manifest/split paths, fixed schedule. --fold 1..4 for development; --all-clean requires --authorize-all-clean and is not permitted before coordinating approval.
- predict_release.py: accepts one or more epoch-80 run directories, explicit manifest/split, policy ordinary/c4/d4, sample CSV and image directory, writes predictions/submission only with --authorize-test-inference. This switch is a technical guard, not a substitute for user approval. No submission API call. Do not invoke against test data now.
- source and output metadata: outputs/runs/x58/wave2/{fold4,raw,fixed,oof,seeds}; cache is local only. OOF folders and fixed exports are primary results; raw results.json is exploratory.
- status: systemctl --user status an2dl-x58-wave2-core an2dl-x58-wave2-followup; tail -f outputs/runs/x58/wave2/core.log
