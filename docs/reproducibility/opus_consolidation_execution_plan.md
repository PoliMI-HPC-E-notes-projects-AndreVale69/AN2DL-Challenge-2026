# Consolidation execution plan (refines REPOSITORY_CONSOLIDATION_PLAN.md; nothing executed)

Date: 2026-11-25. Worktree state: **66 untracked paths**, including 8 new Wave 5 files, the `data` symlink, the `knowledge/.rag-venv` symlink and `deep-research-report.md`. No Git action was taken.

## 0. Hard constraints discovered since the first plan

| Constraint | Consequence |
|---|---|
| `final_training_authorization.json → script_sha256` pins 8 files: `dell_submit_v1_native.py`, `dell_submit_v1_cache.py`, `dell_gate_efficientnet.py`, `dell_wave2_finetune.py`, `dell_wave3_seed_train.py`, `dell_wave4_contract.py`, `final_inference.py`, `submission_validation.py` (all verified unchanged, T12) | these bytes must be archived **exactly** |
| The production import closure adds 4 unpinned modules: `dell_wave3_rotation.py`, `dell_wave3_ensemble.py`, `dell_modern_cnn_direct.py`, `dell_gate_smoke_contract.py` | archive them byte-identically too; the final submission cannot be re-run without them |
| Wave 5 hashes 101 protected files, gates on this review's equivalence log ("Ran 26 tests"), and reads 14 files from `tmp/claude-independent-review/` | keep `tmp/claude-independent-review/` in place and unchanged until Wave 5 has archived its own copies; keep the 26-test suite exactly as is |
| Scripts locate data with `ROOT = Path(__file__).parents[1]` | moving files breaks execution, so archive **in place** first (tag), and copy to a new layout only later |
| `timm`, `torchvision`, `safetensors`, `huggingface-hub` are absent from `uv.lock` (installed `--no-deps` in `outputs/runs/dell/direct_deps`) | must be resolved before the package is declared reproducible (ENVIRONMENT_REPRODUCIBILITY_PLAN §2) |

## 1. Exact file classes

### 1a. Archive byte-identically, required for reproduction of the submitted candidate (12)

- 8 pinned: `dell_submit_v1_native.py`, `dell_submit_v1_cache.py`, `dell_gate_efficientnet.py`, `dell_wave2_finetune.py`, `dell_wave3_seed_train.py`, `dell_wave4_contract.py`, `final_inference.py`, `submission_validation.py`.
- 4 closure modules: `dell_wave3_rotation.py`, `dell_wave3_ensemble.py`, `dell_modern_cnn_direct.py`, `dell_gate_smoke_contract.py`.
- Plus the non-code run inputs (off-Git; REPRODUCIBILITY_INVENTORY C1): `run_pipeline.sh`, both authorisation JSONs, `final_train.csv`.

### 1b. Archive byte-identically, scientific evidence (all remaining research scripts and notebooks)

`dell_wave1–4*`, `dell_gate_*`, `dell_hp_fusion_screen.py`, `dell_manifest_audit.py`, the 4 executed `dell_wave*.ipynb`, `RESEARCH_LOG_DELL.md`, and the 8 Wave 5 files once Wave 5 is complete.

### 1c. Obsolete for the *maintained* package (keep in the archive; do not port)

| File | Superseded by |
|---|---|
| `dell_wave3_train.py` | `dell_wave3_seed_train.py` |
| `dell_gate_hp_native.py` | `dell_gate_hp_native_v2.py` |
| `dell_gate_x58_native.py` | `dell_gate_x58_native_v2.py` |
| `dell_gate_audit.py` | `dell_gate_audit_complete.py` |
| `dell_wave4_outer_evaluation.py` | `dell_gate_outer_evaluation.py` |
| `dell_gate_efficientnet.py`, `dell_wave4_efficientnet.py` | `dell_submit_v1_native.py` |
| `dell_wave4_hp_native.py` | `dell_gate_hp_native_v2.py` |
| `dell_wave4_prepare.py` | one-off draft tool |

Note: `dell_gate_efficientnet.py` is obsolete for maintenance but **pinned**, so it is archived.

## 2. Proposed package and dependency graph

```
                          provenance  (sha256, state hashes, approval guards)
                               ▲
          ┌────────────────────┼─────────────────────────────┐
        data  (manifest v1, clean selection, groups, splits, pair manifests)
          ▲            ▲                    ▲
 preprocessing    symmetry (D4 view,     metrics (weighted_f1, macro_f1_10,
 (3 named         orbit mean, C4)        macro_f1_observed, NLL, Brier, ECE15)
  pipelines)          ▲                     ▲
      ▲               │                 statistics (group bootstrap, paired
      │               │                  deltas, meta-LOFO)
 models/efficientnet  models/dinov2  models/x58 (SmallCNN, SharedViewCNN, C4CNN)
      ▲   (prefix/tail/head)  ▲ (vendored DINOv2 adapter)   ▲
      └──── prefix_cache ─────┘                             │
                 ▲                                          │
 schedules (epoch_warmup_cosine_floor, step_warmup_cosine)  │
                 ▲                                          │
 training/  dell_last_stage.py   dinov2_blocks.py   x58_scratch.py   consistency.py (Wave 5)   distill.py (future)
                 ▲
 checkpoints (trainable-only save, full restore, hashes)
                 ▲
 inference (per-family predict → probabilities CSV contract)
                 ▲
 submission (template, checked_probs, weighted merge, validate)
```

Rules:
- Dependencies point upward only: no package module imports a research script.
- **Three architecture-specific training loops**, deliberately not unified. Their schedules, precision (BF16 vs FP32), accumulation, augmentation and BN handling differ mathematically.
- `consistency.py` reuses `dell_last_stage.py` and adds only the auxiliary terms; `distill.py` reuses `x58_scratch.py`.

**Notebook dependencies:** notebooks 09–14 import `an2dl.*` only (plus numpy/pandas/torch/sklearn/timm and the vendored DINOv2 adapter), never `research/` scripts. Every notebook prints the package version (Git commit) and the SHA-256 of its inputs.

## 3. Migration sequence with acceptance criteria

| Step | Action | Acceptance criterion (all CPU) |
|---|---|---|
| 0 | **Freeze**. Wait until Wave 5, HP and X58 jobs finish. Re-run T11 inventory, T12 Dell verification, the 26-test suite and the 14-test Wave 5 suite | all pass; record outputs |
| 1 | **Archive in place**: commit research and production files on `exp/dell-modern-cnn-hybrid` without moving them (commits in §4); annotated tag `research-archive-YYYYMMDD` | every SHA in `final_training_authorization.json`, run `config.json` files and Wave 5 `environment.json` equals `git show <tag>:<path> \| sha256sum` |
| 2 | Off-Git bundle (checkpoints, caches, weights, OOF, transfer bundles) with `SHA256SUMS` | `sha256sum -c` passes after copy |
| 3 | Create `src/an2dl/provenance.py`, `data.py` | the T01 invariants reproduce (2,985/603/2,382, groups, hashes) |
| 4 | `preprocessing.py` (3 pipelines) | `equivalence` T1 tests with `AN2DL_IMPL=impl_package`: ≤ 1e-6 (observed 0.0 for research loaders) |
| 5 | `symmetry.py` | T2 tests exact; invariance ≤ 1e-6 |
| 6 | `models/*` | T3: X58 logits ≤ 1e-5 from stored state dicts; EfficientNet prefix/tail ≤ 1e-4 and `tail(prefix(x)) == m(x)` |
| 7 | `checkpoints.py` + `inference` | T4: X58 fold-4 and Dell fold-4 3-seed D4 replays ≤ 1e-5 vs golden, ≤ 2e-4 vs recorded |
| 8 | `schedules.py` | T5 ≤ 1e-12 including LambdaLR stepping |
| 9 | `metrics.py`, `statistics.py` | T6/T7 exact to 1e-12; the metric contract keeps both macro functions |
| 10 | `submission.py` | T9 byte-identical CSV; all negative fixtures rejected; then a **dry re-validation** of the archived Dell v1 submission: structure only, no content inspection |
| 11 | `training/dell_last_stage.py` | 1-epoch CPU smoke on 64 dev images from the same seed: trainable parameter tensors equal to the research loop to ≤ 1e-6 (CPU FP32; BF16/XPU only "close") |
| 12 | `training/consistency.py` | `equivalence_wave5` 14 checks pass against the package (adapter swap) and the 9 mutants are still detected |
| 13 | `training/x58_scratch.py`, `training/dinov2_blocks.py` | 1-epoch CPU smoke vs archived source on a small subset (parameters ≤ 1e-6, FP32) |
| 14 | Notebooks 09–14 executed from a clean kernel | each reproduces its archived development metric (e.g. Dell 0.718537, HP 0.772774, X58 0.7367) **from stored probabilities**, plus a short real CPU replay |

At every step: no golden fixture is regenerated to make a test pass. A deliberate numerical change needs a team decision, a new golden set and a research-log entry.

## 4. Proposed Git staging procedure (do not execute without team authorisation)

Branch: `exp/dell-modern-cnn-hybrid` (research). Conventional Commits, one area per commit. Stage **explicit paths only**, never `git add -A`.

1. `chore(git): ignore local symlinks and review scratch`
   - worktree `.gitignore`: add `knowledge/.rag-venv` **without a trailing slash**. The current `/knowledge/.rag-venv/` pattern matches directories only, so the symlink still shows as untracked. Also add `data` (symlink to the main data directory).
   - main repo `.gitignore`: add `/tmp/` (or keep `tmp/claude-independent-review/` deliberately versioned on a separate docs branch, see step 7).
2. `feat(submission): add dell independent v1 production pipeline`: the 12 files of §1a.
3. `feat(research): add dell wave1-2 transfer-learning scripts`
4. `feat(research): add dell wave3 rotation, seed and promotion scripts`
5. `feat(research): add dell wave4 integration and native gate adapters`
6. `feat(research): add dell wave5 consistency-learning scripts` (after Wave 5 completes)
7. `docs(research): add dell research log and audit notebooks`
8. Optional, separate branch `docs/independent-review`: copy `tmp/claude-independent-review/` (≈ 25 MB; exclude any large artifacts if needed) so the audit, tests and fixtures are versioned. Wave 5 references the `tmp/` path, so copy rather than move.
9. Annotated tag `research-archive-YYYYMMDD` whose message lists the approval SHA-256 values and the off-Git bundle hash.

Never stage: `data`, `outputs/` (git-ignored), `knowledge/.rag-venv`, credentials, `deep-research-report.md` (separate decision: provenance and licence of its content unknown).

## 5. Housekeeping proposal

| Item | Proposal |
|---|---|
| `tmp/claude-independent-review/` (main repo, untracked, not ignored) | Keep in place while Wave 5 depends on it. Later either version it on a docs branch (step 8) or ignore `/tmp/` and keep it off-Git with its hashes in the archive manifest. Do not delete. |
| `knowledge/.rag-venv` symlink (worktree) | Ignore with a no-slash pattern; never commit. The target environment remains in the main repo. |
| `data` symlink (worktree) | ignore |
| `an2dl2627.zip`, `deep-research-report.md` (main repo, untracked) | Team decision. The zip is presumably the competition data download: never commit it. |
| `__pycache__` under `src/` and `final_gate/` | already ignored or harmless; verify with `git check-ignore` |
