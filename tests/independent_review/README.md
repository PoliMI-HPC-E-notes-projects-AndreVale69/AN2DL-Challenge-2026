# Independent numerical equivalence verification

The original two suites are preserved byte-for-byte in `equivalence/` (26 tests) and `equivalence_wave5/` (14 tests). They exercise real archived functions, CPU replay, objective mathematics, gradient flow, partition guards and a tiny synthetic harness; they do not fit full real models. Restore private `equivalence/golden/` from the original review artifact store; do not generate new fixtures to make failures disappear. Its exact file digests are in `golden_sha256.json` and docs/reproducibility/review_artifact_sha256.json. Golden data include derived development examples and official template IDs, so no fixture binaries or CSVs are tracked.

From the repository root with compatible locked dependencies and local artifacts available (read-only data/output paths), run:

```bash
export AN2DL_MAIN=/path/to/original-integration
export AN2DL_WORKTREE="$PWD"
export PYTHONPATH=/path/to/direct_deps
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
uv run --locked --no-sync python -m unittest discover -s tests/independent_review/equivalence -p 'test_*.py' -v
uv run --locked --no-sync python -m unittest discover -s tests/independent_review/equivalence_wave5 -p 'test_*.py' -v
uv run --locked --no-sync python src/dell_wave6_tests.py
```

The historical adapter reads received HP/X58 source and checkpoints from the original output bundle layout. This is intentional: exact historical reconstruction, not a claim that a fresh clone alone contains all model assets. Tests must be CPU-only, using the already-qualified environment without modifying active research environments. See [environment limitations](../../docs/reproducibility/ENVIRONMENTS.md).
