# Wave 6 — morphology recovery
Source snapshots and frozen protocols for the clean/robust mixture and training-side-only representation probes. The runtime sources expect the original research layout under `outputs/runs/x58/wave6_morphology_recovery_20261127/` with verified Wave 4/5 artifacts and HP6 development bundles. Do not overwrite historical runs. The replication wrapper uses byte-identical Wave 5 training sources, original strict manifest and qualified GPU policy. All datasets, predictions, weights, review outputs and other generated artifacts are retained privately, outside Git.

The historical controller used an incorrect CLI argument sequence for aggregation; the version here fixes it and explicitly rejects a missing pooled OOF report. No retraining is required for the corrected analysis:

```sh
O=outputs/runs/x58/wave6_morphology_recovery_20261127
uv run --locked --no-sync python "$O/src/w6_confirm.py" analyze 1,2,3 confirmation_only
uv run --locked --no-sync python "$O/src/w6_confirm.py" analyze 1,2,3,4 oof
uv run --locked --no-sync python "$O/src/w6_report.py" corrected_oof
```

The corrected report is a new milestone, not a replacement for the historical final bundle. See the research log for measured results and limitations. The binary diagnostic probe was implemented as unweighted logistic regression despite the protocol describing it as balanced; interpret the published AUC accordingly. The dual model has twice the encoder cost, with no matched two-original-seed control in this strict protocol.
