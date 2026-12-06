# Submission readiness — Wave 4

## Readiness and authorization

The draft JSON files final_training_config.json and outer_evaluation_config.json have status DRAFT_NOT_AUTHORIZED and no authorized scopes. They cannot authorize training on all clean rows, outer evaluation or test inference. No outer images, no test images, no test predictions and no Kaggle submission were accessed/generated during Wave 4 (sample submission metadata only). Original manifest and split immutable; all outputs separate. The team must freeze selected models, weights, seeds and manifest digests before making a separate reviewed TEAM_APPROVED JSON. No script promotes the draft automatically.

Current code supports original clean selections, or explicit subsets of those labels, with exact ID, group, fold, label and SHA checks. Alternative corrected manifests are intentionally rejected; need separate reviewed protocol. Final-training code is implemented for HP, Dell and physical, but HP native dependencies are on HP and its new adapter is syntax-checked only. Dell raw model replay and physical replay passed; the new final-training schedules are implemented but not executed. X58 final training/loader requires source/checkpoint transfer, not guessed from metadata. Do not claim end-to-end final submission already tested.

## Verified development tests

- 2,382-row HP70/Dell30 central merge reproduced .7809074722, macro .7670394673, max probability delta 1.11e-16.
- Dell 64 raw held-out images, shared frozen prefix across three seeds, delta 2.805e-7; 10.903s, peak allocated XPU 396.6MiB, process RSS 1869.9MiB.
- Physical 64 raw images, original extractor and fold4 coefficients, exact probabilities, 2.298s.
- HP fixed final epoch20 per-view logits independently reaggregated on Dell, file SHA verified; no raw DINO inference on Dell.
- Official sample submission 14,736 rows, columns id,label, exact ID order, SHA 417de953194f8497793abf5952baac3ed0ac832570979b41af6a3a026a65a73d. Validation of template succeeds; it is not a generated prediction.
- Negative tests reject duplicate IDs, missing rows, NaN, nonnormalized probabilities, wrong class order; draft gate blocks outer/final/test.
- Incoming X58 full-OOF importer tested to reject missing fold1. Fold4 archive and probability hashes verified, native checkpoint/source absent.
- HP final transfer job c280009d still polling HTTPError at 17:46; existing completed inference bundle safe; no partial artifacts consumed.

## Commands — review only, do NOT execute authorized phases now

In Dell worktree, set:
    export PYTHONPATH="$PWD/outputs/runs/dell/direct_deps" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
    W=outputs/runs/dell/wave4

Re-run read-only development validation:
    uv run --locked --no-sync python src/submission_validation.py data/sample_submission.csv
    uv run --locked --no-sync python src/dell_wave4_x58_oof.py --bundle-root ../AN2DL-Challenge-2026/outputs/runs/x58/received_wave1_fixed_schedule_20261125 --out "$W/x58_complete_oof"

The latter fails closed until all four received markers exist. Use a new output directory for any later analysis.

### Only after separate explicit outer approval

Create a reviewed approved JSON (not by modifying the preserved draft); status TEAM_APPROVED, authorized_scopes ["outer"], approved candidates, training manifest digest, selected protocol. Set APPROVAL to its path and A to sha256sum of that exact file. The approved manifest must match the hash in the approval.
    A=$(sha256sum "$APPROVAL" | cut -d' ' -f1)
    uv run --locked --no-sync python src/dell_wave4_contract.py outer-manifest --approval "$APPROVAL" --approval-sha256 "$A" --out "$W/outer_train.csv"
    M=$(sha256sum "$W/outer_train.csv" | cut -d' ' -f1)
    for s in 42 43 44; do
      nice -n 10 uv run --locked --no-sync python src/dell_wave4_efficientnet.py train --scope outer --approval "$APPROVAL" --approval-sha256 "$A" --manifest "$W/outer_train.csv" --manifest-sha256 "$M" --seed "$s" --output "$W/outer_dell_$s"
    done
    uv run --locked --no-sync python src/dell_wave4_efficientnet.py infer --scope outer --approval "$APPROVAL" --approval-sha256 "$A" --checkpoints "$W/outer_dell_42/last.pt" "$W/outer_dell_43/last.pt" "$W/outer_dell_44/last.pt" --output "$W/outer_dell_probs"
    uv run --locked --no-sync python src/dell_wave4_physical.py train --scope outer --approval "$APPROVAL" --approval-sha256 "$A" --manifest "$W/outer_train.csv" --manifest-sha256 "$M" --output "$W/outer_physical"
    uv run --locked --no-sync python src/dell_wave4_physical.py infer --scope outer --approval "$APPROVAL" --approval-sha256 "$A" --checkpoint "$W/outer_physical/checkpoint.npz" --output "$W/outer_physical_probs"

On HP native worktree, privately transfer the two new src/dell_wave4_contract.py and src/dell_wave4_hp_native.py files, approved JSON and exact manifest (not credentials). Use its existing verified native DINOv2 modules and locked environment. Set APPROVAL, A, MANIFEST, M and HP_OUT to the corresponding local paths/hashes.
    uv run --locked --no-sync python src/dell_wave4_hp_native.py train --scope outer --approval "$APPROVAL" --approval-sha256 "$A" --manifest "$MANIFEST" --manifest-sha256 "$M" --seed 42 --batch 32 --output "$HP_OUT/outer_hp42"
    uv run --locked --no-sync python src/dell_wave4_hp_native.py infer --scope outer --approval "$APPROVAL" --approval-sha256 "$A" --checkpoints "$HP_OUT/outer_hp42/final.pt" --output "$HP_OUT/outer_hp_probs"

Native HP script syntax-checked only; verify import and small development replay with native HP team before approval. Copy exported HP probabilities and provenance privately to Dell, not via public links. Then one consolidated outer evaluation:
    uv run --locked --no-sync python src/dell_wave4_outer_evaluation.py --approval "$APPROVAL" --approval-sha256 "$A" --member hp "$W/outer_hp_probs/probabilities.csv" "$W/outer_hp_probs/provenance.json" --member dell "$W/outer_dell_probs/probabilities.csv" "$W/outer_dell_probs/provenance.json" --member physical "$W/outer_physical_probs/probabilities.csv" "$W/outer_physical_probs/provenance.json" --output "$W/outer_evaluation"
Run only approved member commands; change member list to match frozen candidates exactly. No re-selection after seeing scores.

### Only after final selection and explicit final-training approval

Use a separately reviewed approved JSON with selected weights, authorized_scopes ["final"], final clean selection digest. 
    uv run --locked --no-sync python src/dell_wave4_contract.py final-manifest --approval "$APPROVAL" --approval-sha256 "$A" --out "$W/final_train.csv"
Use same native train commands above, --scope final, final manifest SHA and fresh final paths; only selected branches/seeds. No outer or test data read by training. For HP cache shape 2985×4×257×768 FP32 ~9.43 GB, memmap; Dell identity cache ~375 MB. No final-training execution occurred.

### Only after separate explicit test-inference approval

New approved JSON must authorize scope test, keep selected weights and training manifest digest, reference exact earlier training approval hash in training_approval_sha256.final (if separate approval). Use native infer commands above with --scope test and final checkpoints/paths, then transfer private probability CSVs and provenance. Central merge (example HP only; add member arguments exactly according to approved weights):
    uv run --locked --no-sync python src/final_inference.py --scope test --config "$APPROVAL" --config-sha256 "$A" --member hp "$W/test_hp_probs/probabilities.csv" "$W/test_hp_probs/provenance.json" --output "$W/test_candidate"
    uv run --locked --no-sync python src/submission_validation.py "$W/test_candidate/submission.csv" --probabilities "$W/test_candidate/probabilities.csv"
The script never submits. A team member may submit the validated CSV manually only after explicit authorization; each participant must satisfy official individual submission requirement.

## Cost and deployment
Use native hardware in parallel; transfer small probability tables. HP raw C4 ~67.7min (received raw reflection timing proxy; D4 ~135.4min), Dell three-seed D4 ~41.8min (actual 64-image extrapolation), X58 Shared C4 ~1min (received 603-image timing), physical ~8.8min (actual 64-image extrapolation). No guarantee at full test scale. HP 603.7MiB peak allocated historical reflection inference, Dell 396.6MiB measured, physical CPU RSS ~163MiB, X58 inference peak not supplied. Avoid repeated prefix computation across compatible seeds; validate identical frozen weights first. No test activation cache needed for streaming inference.
