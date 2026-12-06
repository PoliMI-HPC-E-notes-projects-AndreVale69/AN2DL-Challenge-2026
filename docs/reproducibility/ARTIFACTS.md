# Artifact management and restoration

This is a Git **source/documentation snapshot**, not a distribution of competition data or predictions. The repository remote was verified private with authenticated admin access and collaborator write permissions; do not make it public or share outside the team. Source byte identity is documented in [source inventory](source_inventory.csv), [pinned sources](pinned_sources.json), and [review inventory](review_inventory.csv). No active branches are merged, reset or rebased.

## Off-Git inventory
[artifact_inventory.csv](artifact_inventory.csv) records relative paths, origins, sizes, SHA-256 and verification mode. It includes stable selected development checkpoints, probabilities, configs, logs/provenance where applicable, environment fingerprints, final Dell/HP bundles and X58 seed42 receipts. Seven very large regenerable arrays have recorded metadata digests rather than a new full-file read. It is not a backup of all raw data/caches, and no checkpoint/prediction bytes were copied into Git. See original research logs for earlier experiment directories and [historical inventory](opus_reproducibility_inventory.md). Preserve all original files on their machines.

Origin aliases:
- dell: experimental worktree (outputs/runs/dell points to central artifact storage).
- hp, x58: their experimental worktrees.
- hp_received: original integration outputs/runs/hp/received_independent_submission_v1_20261125.
- x58_received: original integration outputs/runs/x58/received_independent_submission_v1_20261125.
- original_integration: original integration repository.
- independent_review: original tmp/claude-independent-review snapshot.

To restore, obtain the original official dataset through authorized competition access, verify train/sample/manifest/split hashes, restore the selected relative artifact paths from private team storage and validate SHA-256. Keep all original approval JSON unchanged. Follow corresponding run configs, recorded scripts and research logs; do not reinterpret approvals as authorization for new training/test access. Keep original artifacts read-only. Recreate derived caches from pinned inputs. Final test CSV/probabilities never enter Git.

## Exact local source and review archives
The consolidation worktree's ignored `tmp/consolidation/{dell,hp,x58,review}` contains original source snapshots and stable independent review files. Four network-specific transfer implementations and four machine-specific shell scripts stay off Git; they are not needed for inference math, but must be restored at the original paths for exact historical orchestration. Six historical docs/notebooks have local paths redacted, with originals retained by hash. The active HP Wave4 notebook remains off Git; its exact captured version is not declared a final result. Review source originals are preserved under their original relative locations; [review artifact hashes](review_artifact_sha256.json) allow restoration. Transient acceptance-test harness temporary files are excluded from the manifest. Never distribute credentials, tokens, private network addresses, raw records, raw images, model weights, or competition predictions.

## Successful pipeline entry points (historical, not run automatically)
- Dell `src/dell_submit_v1_cache.py`, `src/dell_submit_v1_native.py`, `src/final_inference.py`, `src/submission_validation.py`; exact final configs and commands remain in outputs/runs/dell/independent_submission_v1. Preserve the three checkpoints and full probability matrices.
- HP `src/hp_independent_v1.py`, `src/hp_independent_v1_validation.py`; pinned final train/inference approval and restored DINOv2 vendor inputs.
- X58 `src/x58/independent_v1/run.py` and `src/x58/wave2/{fit_release,predict_release}.py`; seed42 validation receipt preserved; seed43 still active.
- HP/Dell ensemble `src/dell_wave6_prepare_submission.py`, fixed .7/.3, read-only member probability replay. Requires completed original member bundles at the expected paths. Never uploads.
- Development notebooks under src retain original filenames and visible outputs. These research analysis notebooks often consume existing outputs; they do not by themselves satisfy the final self-contained fully executed training-notebook requirement. Prepare final report notebooks separately after team selection.

## Unresolved cleanup
No package rewrite was performed. Historical versioned adapters intentionally remain distinct. The Opus proposed future package migration should be separately reviewed with equivalence gates. Private transport scripts require environment-configurable paths in a future version; never edit pinned originals to make them portable. No dataset v2 adoption, label relabeling, new test inspection or hyperparameter tuning in this snapshot.
