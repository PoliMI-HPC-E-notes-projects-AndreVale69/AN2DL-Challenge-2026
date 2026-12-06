# Reproduce Wave 10

All commands from the main repository root with the prepared pinned environment (`uv run --locked --no-sync`, PyTorch 2.14.1+xpu). No network needed. Inputs are the received HP/X58 deliveries and Dell Wave 9 (hash-checked by the scripts).

```bash
cd /home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026
S=outputs/runs/dell/wave10_heterogeneous_integration_20261127/src
export OMP_NUM_THREADS=4
uv run --locked --no-sync python $S/stage_a_protocol_registry.py      # 154 protocol checks + registry (seconds)
uv run --locked --no-sync python $S/stage_b_ensembles.py              # frozen matrix (hash-gated), ~1 min
uv run --locked --no-sync python $S/stage_c_complementarity.py
uv run --locked --no-sync python $S/stage_h_calibration.py
# HP corruption inference (XPU, ~55 min for both models; resumable; skips existing files)
(cd outputs/runs/dell/wave10_heterogeneous_integration_20261127 && \
  uv run --locked --no-sync python -W ignore src/stage_d_hp_inference.py --exp six_block && \
  uv run --locked --no-sync python -W ignore src/stage_d_hp_inference.py --exp hp4_control)
uv run --locked --no-sync python $S/stage_d_robustness.py             # frozen robustness matrix (hash-gated)
uv run --locked --no-sync python $S/stage_d_supplement_FvsB.py        # post-hoc F vs B
uv run --locked --no-sync python $S/stage_astra_reproduction.py       # independent check of Astra claims
uv run --locked --no-sync python $S/stage_e_candidates.py --verify     # rebuild S1-S3 in memory, byte-compare
uv run --locked --no-sync python $S/figures.py
uv run --locked --no-sync python $S/consolidate.py
cd outputs/runs/dell/wave10_heterogeneous_integration_20261127 && sha256sum -c --quiet SHA256SUMS
```
`stage_e_candidates.py` without `--verify` refuses to overwrite existing candidates. Astra: `astra_independent_review/invoke.sh` (exact invocation; a re-run is a new independent review, not a deterministic replay). Dell final fitting: `dell_final_training_preparation/README.md` (requires authorization).
