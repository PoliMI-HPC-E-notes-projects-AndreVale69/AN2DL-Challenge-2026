# Reproduction / interruption recovery
Use existing pinned environment and the strict Wave4/HP6 artifacts; do not sync dependencies.
```sh
cd /home/andre/AN2DL-X58
export PATH=/home/andre/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv
O=outputs/runs/x58/wave10_equivariant_refinement_20261128
uv run --locked --no-sync python -u "$O/src/w10_core.py" audit
# Resume ONLY when no Wave10 controller or GPU process is active:
uv run --locked --no-sync python -u "$O/src/w10_controller.py"
# Single qualified development arm (not concurrent with controller):
uv run --locked --no-sync python -u "$O/src/w10_qual.py" resgc4_asym
uv run --locked --no-sync python -u "$O/src/w10_variant.py" fit resgc4_asym 42 1
uv run --locked --no-sync python -u "$O/src/w10_variant.py" bench resgc4_asym 42 1
```
Epoch checkpoints are atomic, bind config/source hashes and store optimizer/scheduler/shuffle/Torch RNG. The controller checks all completed fold artifacts before skipping. No deadline or budget stop; thermal/disk safety remains mandatory. Do not execute development code against reserved fold0 or final population. Final fitting is a separate authorised operation.
