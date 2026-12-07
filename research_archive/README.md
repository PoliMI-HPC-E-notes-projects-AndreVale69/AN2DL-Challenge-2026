# Research archive

The research history behind the final solution: every script, notebook and log that the three team machines (Dell,
HP, X58) produced while exploring, kept for traceability. **Nothing here is needed to read or rerun the delivery**,
which lives in [`src/final/`](../src/final/).

| Folder | Content |
|---|---|
| `dell/code/` | Dell scripts and notebooks (`dell_*`), Waves 9-12 (`wave*/`), research log `RESEARCH_LOG_DELL.md` |
| `hp/code/` | HP scripts (`hp_*`, `hp6_*` diagnostics), Kaggle kernels (`kaggle_d2arms_20261130/`), research log `RESEARCH_LOG_HP.md` |
| `x58/code/` | X58 package (`x58/`), research log `RESEARCH_LOG_X58.md` |
| `shared/` | team research log `RESEARCH_LOG.md`, `submission_validation.py`, `final_inference.py` |
| `dell/`, `hp/`, `x58/` (other folders) | dated snapshots of results, each with its own README |

## Moved from `src/` on 7 December 2026

Until 7 December these files lived directly under `src/`. Older documents (for example the JSON files in
`docs/reproducibility/`) still record the old paths; map them as follows.

| Old path | New path |
|---|---|
| `src/01_*.ipynb` … `src/12_*.ipynb`, `src/spaghetti_utils.py`, `src/galaxy_features.py`, `src/review_app.py` | `src/experiments/exploration/` |
| `src/dell_*`, `src/wave9/`, `src/wave10_campaign/`, `src/wave11_*/`, `src/wave12_*/`, `src/RESEARCH_LOG_DELL.md` | `research_archive/dell/code/` |
| `src/hp_*`, `src/hp6_*`, `src/kaggle_d2arms_20261130/`, `src/dell_export_20261201/`, `src/astra_high7_20261202/`, `src/test_hp_campaign.py`, `src/HP6_TRAINING_DIAGNOSTICS.md`, `src/RESEARCH_LOG_HP.md` | `research_archive/hp/code/` |
| `src/x58/`, `src/RESEARCH_LOG_X58.md` | `research_archive/x58/code/` |
| `src/RESEARCH_LOG.md`, `src/submission_validation.py`, `src/final_inference.py` | `research_archive/shared/` |

The scripts keep their original relative imports and paths (for example `from submission_validation import ...` or
`outputs/runs/...`), so they will not run from their new location without restoring the old layout. They are kept as
a record of what was done, not as runnable code. Saved notebook outputs are unchanged.
