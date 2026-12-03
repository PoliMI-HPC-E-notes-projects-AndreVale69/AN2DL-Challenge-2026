# Reproduce Wave 9
From /home/andre/AN2DL-X58 using the existing pinned CUDA environment:
```bash
export PATH=/home/andre/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
O=outputs/runs/x58/wave9_resgc4_confirmation_20261128
uv run --locked --no-sync python -u "$O/src/w9.py" audit
uv run --locked --no-sync python -u "$O/src/test_gcnn.py"
# One fresh fit and matched benchmark (do not run concurrently with the controller):
uv run --locked --no-sync python -u "$O/src/w9.py" fit D 42 1
uv run --locked --no-sync python -u "$O/src/w9.py" bench D 42 1
uv run --locked --no-sync python -u "$O/src/w9_analysis.py"
```
Exact Wave8 fit.py, gcnn.py, w8_common.py, bench.py, and test_gcnn.py were copied byte-for-byte. The Wave8 CLI hardcodes seed43; the Wave9 wrapper passes the seed explicitly through the original function and validates run provenance. No recipe modification. Reused caches are symlinked to immutable Wave8 files and verified against deterministic raw-image rendering and full SHA256 digests. N0 training cache is the verified Wave4 cache; N2 is the Wave8 cache. The original strict manifest and verified HP6 OOF are reused via the Wave6 loader. The frozen queue is in configs/protocol.json. Do not bypass the budget, rerun on fold0, or fit final competition models. No external data or new augmentation.
