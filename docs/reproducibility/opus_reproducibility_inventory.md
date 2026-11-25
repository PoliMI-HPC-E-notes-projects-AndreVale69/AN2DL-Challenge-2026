# Reproducibility inventory and archival plan

Date: 2026-11-25 (after the Dell pipeline logged `COMPLETE VALIDATED no upload` at 19:05).
Generator: `tests/t11_reproducibility_inventory.py` (read-only).
Machine-readable outputs, in `reproducibility/`:
- `reproducibility_inventory.csv`: 135 rows; candidate, role, kind, path, existence, bytes, SHA-256, note.
- `reproducibility_environment.json`: dependency pins, dataset fingerprint, counts, gaps.

Competition prediction outputs (Dell `test_dell/`, `validated_candidate/`, `completion_report.json`, and the two historical submission CSVs) are listed by **existence only**. Their contents were not opened or hashed. The pipeline's own `completion_report.json` holds their hashes.

## 1. Roles

| Role | Meaning | Bytes listed |
|---|---|---|
| **inference** | needed to regenerate competition probabilities from finished checkpoints | 0.70 GB |
| **training** | additionally needed to regenerate those checkpoints | 0.39 GB (plus training images) |
| **science** | development evidence behind the choice: OOF predictions, development checkpoints, research code, logs | 3.22 GB |

## 2. Environment (all candidates)

| Item | Value | Source |
|---|---|---|
| Python | ≥ 3.12, < 3.13 | `pyproject.toml` |
| torch | 2.14.1+xpu (Dell runs; CUDA/CPU profiles in the same lock) | `uv.lock` |
| numpy / pandas / scikit-learn / scipy / pillow | 2.5.5 / 3.1.1 / 1.9.1 / 1.18.1 / 13.0.0 | `uv.lock` |
| Dell CNN extras (isolated, `PYTHONPATH=outputs/runs/dell/direct_deps`) | timm 1.0.31, torchvision 0.29.1+xpu, safetensors 0.8.0, huggingface-hub 2.4.0 | `direct_deps/*.dist-info` |
| Training images | 4,328 PNG; directory fingerprint `6c12408e55262cbec3b4da538ae0bd242b46356072f41c6deafbe87acfa007f9` (SHA-256 over sorted "name file-SHA" lines) | T11 |
| Manifest / split v1 | `99caedaf…5b9` / `bad273c3…9db` | verified |
| Official template | `sample_submission.csv` `417de953…a73d` | verified |

**Gaps:**
- `direct_deps` is installed `--no-deps` outside `uv.lock`. Record it as an explicit, documented requirements file before archiving.
- HP and X58 environments (CUDA wheels, GPU driver) are recorded only inside their run configs on those machines.

## 3. Candidates

### C1 — Dell EfficientNetV2-S, 3 seeds, D4, all 2,985 clean images (final candidate, produced)

| Role | Files (see CSV for hashes) |
|---|---|
| inference | Import closure of the production path (resolved from source): `dell_submit_v1_native.py`, `dell_submit_v1_cache.py`, `dell_wave4_contract.py`, `dell_wave2_finetune.py`, `dell_wave3_rotation.py`, `dell_wave3_ensemble.py`, `dell_modern_cnn_direct.py`, `dell_gate_smoke_contract.py`, `final_inference.py`, `submission_validation.py`; `run_pipeline.sh`; `test_inference_authorization.json` (`86b39db5…`); pretrained `tf_efficientnetv2_s.in1k.safetensors` (`b8a4b546…`) + config + revision; checkpoints `seed_{42,43,44}/last.pt` (`60b6fa92…`, `f3b3e373…`, `71965129…`, **each equal to its `training_complete.json`**); official template |
| training | `final_training_authorization.json` (`c8cbd7a3…`), `final_train.csv` (`48439e70…`), per-seed `config.json`, `history.csv`, `training_complete.json`, `train_ids.csv`; regenerable prefix cache `training_prefix/*` (`ad51b327…`, shared by all three seeds); manifest, split, `train.csv`, training images |
| science | 12 development checkpoints (W2-003 fold 1–4 seed 42; W3-010i fold 1–4 seeds 43/44), `seed_mean_oof.csv` (0.718537), Wave-2 identity prefix cache, research scripts and `RESEARCH_LOG_DELL.md` |

Note: `dell_wave2_finetune.py`, `dell_wave3_rotation.py`, `dell_wave3_ensemble.py` and `dell_modern_cnn_direct.py` are *research* modules on which the production path depends. They are pinned by hash in the approval. Archive them byte-identical **together with** the production scripts.

### C2 — HP DINOv2-B, last block + CLS, C4, seeds 42/43 (development only; no final fit yet)

| Role | Files |
|---|---|
| inference | `dell_gate_hp_native_v2.py` (adapter, not yet run on real data); **DINOv2 ViT-B/14 weights (SHA `0b8b82f8…`, revision `7764ea0f…`) — not on the Dell** |
| training | transferred HP source (`hp_foundation.py`, `hp_wave2*.py`, `hp_wave3*.py`, HP notebook and log); canonical copies live on the HP machine |
| science | seed 42: `HP-W2-014_base_cls_fold{1..4}_seed42/last.pt` (fixed epoch 20, replayed as HP-W3-002); seed 43: `HP-W3-010_b1_cls_fold{1..4}_seed43/final.pt`; per-fold C4 logits; `oof_v1/hp2.csv` (0.772774); `hp_seed43_files.json`, `paired_vs_hp2seed.json` |

### C3 — HP70/Dell30 ensemble (development; strongest complete fixed-schedule configuration)

- science: `oof_v1/hp_dell_70.csv` (0.780907), `ensemble_candidates.csv`, `fold_metrics.csv`, `dell_wave4_integrate.py`, `complete_artifact_comparison_plan.json`, `candidate_selection_provisional.md`.
- inference: `final_inference.py` (weighted merger), plus all C1 and C2 inference items (final-fit HP checkpoints do not exist yet).

### C4 — X58 Shared C4 CNN (folds 1, 2, 4)

- science: checkpoints fold 4 (`8c3db2a8…`), fold 1 (`7147a414…`) and fold 2 (`3ff2df36…`), with `ordinary.csv` predictions. **Fold 3 is missing.**
- training: transferred X58 source (`models.py`, `train.py`, `architectures/symmetry.py`, `architectures/run_variant.py`, `wave2/*.py`, `galaxy_features.py`).
- inference: `dell_gate_x58_native_v2.py` (adapter, not yet run on real data). No pretrained weights are needed.

### C5 — Physical morphology logistic

`dell_wave4_physical.py`, `galaxy_features.py`, `outputs/features/features_v1_plain.csv`, `oof_v1/physical.csv`.

### Historical public submissions

`08_cnn_long_training.ipynb` (public 0.6661) and `06_classical_baseline.ipynb` (0.5741). The submitted CSVs exist and are listed by existence only.

### Verification already available

- The equivalence suite (`equivalence/`) shows that restoring development checkpoints on CPU reproduces recorded accelerator probabilities: Dell 3-seed D4 to 1.7e-7, X58 fold 4 to 5.4e-7.
- HP C4 aggregation reproduces the HP OOF to 3e-8.
- Bitwise reproducibility of *training* on XPU is not claimed: BF16 autocast and backend kernels.

## 4. Archival plan (proposal; no commits or tags created)

Principles:
- Archive **byte-identical** copies before any refactoring, so that every SHA pinned in approvals, configs and logs stays verifiable.
- Never commit data, images, checkpoints, caches or competition outputs to Git (repository rules). Archive those as an off-Git bundle with a hash manifest.

1. **Freeze the evidence (no Git writes).**
   - Re-run T11 and the equivalence suite.
   - Copy `reproducibility_inventory.csv`, `golden/MANIFEST.json` and the Dell `completion_report.json` (hash-only use) into an archive staging folder outside the repository.
2. **Off-Git artifact bundle** (team storage, private):
   - Every `inference` and `training` row of C1, the C2/C4 checkpoints and logits, the OOF CSVs, `direct_weights/`, and the X58/HP transfer bundles with their `transfer_manifest.json`.
   - Store as a tar plus `SHA256SUMS` generated from the inventory. Verify with `sha256sum -c` after copying.
3. **Git, research branch (when authorised).**
   - Commit the 50 scripts, 4 audit notebooks and `RESEARCH_LOG_DELL.md` **in place** on `exp/dell-modern-cnn-hybrid`, so `ROOT = parents[1]` paths keep working.
   - Suggested conventional commits, one per area:
     - `feat(research): add dell wave1-2 transfer-learning scripts`
     - `feat(research): add dell wave3 rotation and seed scripts`
     - `feat(research): add dell wave4 integration and native adapters`
     - `feat(submission): add dell independent final pipeline`
     - `docs(research): add dell research log`
   - Do not stage `data` (symlink), `knowledge/.rag-venv` (symlink) or `deep-research-report.md` without a separate decision.
   - Then create an annotated tag, e.g. `research-archive-2026-11-25`, whose message lists the approval-file SHA-256 values.
4. **HP and X58:** ask each machine's owner to commit and tag their canonical source the same way, including their environment lock. Then record the commit IDs in the archive manifest, instead of relying on the transferred copies in `outputs/`.
5. **Only after 1–4:** start the consolidation (`REPOSITORY_CONSOLIDATION_PLAN.md`). Every port must pass `equivalence/test_equivalence.py` with `AN2DL_IMPL=impl_package`.
6. **Report and ZIP:** the ZIP notebooks reference the archive tag and the checkpoint SHA-256 values, so examiners can match the report numbers to exact artifacts.

## 5. Open items

- DINOv2 ViT-B/14 weights and the HP environment are not on the Dell, so C2/C3 inference can only be reproduced on the HP machine or after a sanctioned weight transfer. The weights are general-purpose and Apache-2.0; transferring them within the team is fine.
- X58 fold 3 is missing, so C4 has no complete OOF.
- HP and X58 final fits on all 2,985 images have not been run. C3 has no final checkpoints yet.
