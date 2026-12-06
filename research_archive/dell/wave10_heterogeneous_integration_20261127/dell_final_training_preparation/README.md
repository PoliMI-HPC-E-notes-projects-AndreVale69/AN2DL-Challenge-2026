# Dell final permutation-trained EfficientNetV2-S — prepared, qualified, NOT executed

Status: **qualified (`qualification.json`), not authorized**. `cache`, `train` and `infer` refuse to run until the team writes the authorization files below. Nothing in this directory has fitted a final model or touched test images.

## Recipe (unchanged Wave 9 `perm` arm; imported from the delivered engine, sha `fb225e1c…`)
- `tf_efficientnetv2_s.in1k`, frozen eval-mode prefix (prefix sha `97b6e8b1…`, identical to Wave 5/9), last block group + conv_head + bn2 affine + linear head trainable.
- Identity training geometry; per (seed, epoch, id): with p = 0.5 a uniformly sampled non-identity RGB permutation (precomputed prefix banks), else RGB.
- 12 epochs, batch 16, AdamW (head 1e-3, backbone 3e-5, wd 0.01), 2-epoch warmup + cosine to 0.1, bf16 autocast, grad clip 5. No validation selection.
- Seeds 42, 43, 44; inference = clean D4 8-view softmax mean per seed, equal 3-seed mean (the Wave 9 primary reference).

## Final training population (`final_training_manifest.csv`, sha `dbf6b019…`)
Same population HP used for its authorized HP6 final fit: 2,979 conservative-clean V1 rows (2,104 strict-dev + 272 rows embargoed only for development isolation + 603 fold-0 rows used **for training only, never evaluated**). Six rows of three acquisition families with unresolved discordant labels (`train_00284, 00713, 00854, 00944, 01821, 02152`) are excluded. No relabelling, no dataset v2.
- Development embargo (278 historical rows) was a *development-isolation* constraint, so those rows are legitimately reinstated for a final fit; the 6 discordant-label exclusions are genuine *data-quality* exclusions and stay excluded.
- **Decision for the team:** this uses fold-0 rows as training data, as HP6's authorized final fit did. If the team wants fold 0 excluded from Dell's final fit as well, say so; the script would need the 2,376-row variant.

## Costs (estimates from qualification + Wave 9 timings on this XPU)
| Step | Work | Time | Disk |
|---|---|---|---|
| cache | 2,979 × 6 prefix extractions | ~5–10 min | 2.1 GiB |
| train ×3 | 2,244 updates/seed | ~6 min/seed | ~60 MB/seed |
| infer (separate authorization) | 14,736 × 8 views, 3 tails | ~25–40 min | <50 MB |

## Exact commands (from the Dell experimental worktree root)
```bash
cd /home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026-dell-modern-cnn-hybrid
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:outputs/runs/dell/direct_deps
P=../AN2DL-Challenge-2026/outputs/runs/dell/wave10_heterogeneous_integration_20261127/dell_final_training_preparation
uv run --locked --no-sync python -W ignore $P/final_fit.py qualify          # already passed
# after the team writes $P/authorization_final_fit.json = {"status":"TEAM_APPROVED","scopes":["final_fit"],"by":"...","date":"..."}
uv run --locked --no-sync python -W ignore $P/final_fit.py cache
for s in 42 43 44; do uv run --locked --no-sync python -W ignore $P/final_fit.py train --seed $s; done
# test inference needs a SEPARATE authorization_test_inference.json (scope "test_inference"); the infer step is deliberately a stub until then.
```

## Expected artifact structure
```
final_runs/cache/{ids.csv, identity.npy, perm_{RBG,GRB,GBR,BRG,BGR}.npy, *.json}
final_runs/perm_final_seed{42,43,44}/{config.json, last.pt, final.pt, completion.json}
(after inference authorization) final_inference/{seed42,seed43,seed44,mean3}/probabilities.csv, submission.csv, validation_report.json, SHA256SUMS
```

## Is it worth doing? (Wave 10 evidence; see ../REPORT.md)
On clean strict OOF, Dell permutation adds **nothing beyond Dell no-permutation** in HP6 ensembles (D−DN +0.0010, CI [−0.003, +0.005]), and the three-way HP6/X58/Dell blend E is **below** HP6+X58 (E−B −0.0044). Dell's value is robustness under colour permutation/mixture corruption (see robustness results). Final fitting is justified only if the team wants a robustness-oriented candidate; it is not expected to raise clean development F1.
