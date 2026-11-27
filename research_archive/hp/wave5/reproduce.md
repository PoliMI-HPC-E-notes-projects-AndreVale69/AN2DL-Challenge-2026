# Wave 5 reproduction

Use repository root and the validated CUDA uv environment, no sync.
Do not rerun over existing outputs. For a new run preserve the strict membership
and use a new dedicated output directory.

    uv run --locked --no-sync python src/hp_wave5_audit.py
    uv run --locked --no-sync python src/hp_wave5_probes.py
    uv run --locked --no-sync python src/hp_wave5_train.py qualify hp4_control
    uv run --locked --no-sync python src/hp_wave5_train.py qualify six_block
    uv run --locked --no-sync python src/hp_wave5_train.py fit hp4_control --fold 4

The controller waits for the published first control, qualifies/fits candidates
serially, then runs remaining matched controls and at most two promotions:

    uv run --locked --no-sync python src/hp_wave5_pipeline.py

Report only, no training:

    uv run --locked --no-sync python src/hp_wave5_report.py --final

Original source hashes and cache metadata are in audit.json. Fixed parameters
and gates are in protocol.json. Last checkpoint includes optimizer/scheduler
state; final is predetermined epoch20 trainable state. No fold0/test CLI.
