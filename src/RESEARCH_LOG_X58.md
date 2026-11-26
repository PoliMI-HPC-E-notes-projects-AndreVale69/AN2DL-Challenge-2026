# X58 custom CNN research log — wave 1 (2026-11-25)

## Scope and integrity
- Branch `exp/x58-custom-cnn`, worktree `/home/andre/AN2DL-X58`, based on `8974d6869cd7fb2311c159a487bcf09aaf72e73a`; original main checkout untouched. Code uncommitted, no push.
- Kaggle Rules verified via CLI (saved `outputs/runs/x58/kaggle_rules.json`): no external datasets; general-purpose pretrained allowed, space-specific models prohibited; no inter-team code sharing. Instructor logbook retrieved on 2026-11-25 and stresses understanding and explaining every line of AI-assisted work. No submissions or test inference.
- Exact Dell split and manifest transferred over Tailscale with matching SHA-256, original automatic clean mask; 4328 rows and no duplicate groups spanning folds. Clean training folds 1–3: 1779; clean inner fold 4: 603; outer fold 0 not evaluated. No manual validation annotations used.
- Source: notebooks 07/08 and existing research log, notebook 04 preprocessing; architecture and training settings from 08. Literature: https://sander.ai/2014/04/05/galaxy-zoo.html (shared encoder, orientation views and crops), https://arxiv.org/abs/1503.07077 (rotation invariance), https://arxiv.org/abs/1602.02660 (cyclic symmetry), https://arxiv.org/abs/2311.01500 (group convolutions). Abstracts/blog inspected, full papers not yet reviewed. No external dataset, checkpoints, or prior competition source code used. Course RAG CLI attempted in offline mode, timed out during embedding initialization; no retrieved citations claimed. DeepSeek plan review invoked but timed out; no external review claimed.

## X58-000 qualification (completed)
GTX 1050 Ti 4096 MiB, Xeon X5675, torch 2.14.1+cu126. CUDA forward/backward passed. Exact baseline 584170 trainable parameters. Synthetic FP32 128px batch64: 322.8 train img/s, 1182.4 infer img/s, peak allocated 1222.9 MiB; batch32 FP32 315.9 vs AMP 165.8 img/s. 192px batch16 FP32 141.0 img/s; 256px batch8 FP32 82.2 img/s. Short tests (3 measured train steps, 5 inference steps), synthetic inputs; no model quality claim. Results JSON contains all trials. Prefer FP32; larger batches probed serially before subsequent runs.

## X58-001 baseline (completed; initial protocol notes)
80 epochs, seed42, same AdamW/smoothing/warmup/cosine/dihedral/roll and full batch64; checkpoint selected on single-view inner weighted F1. Original noise normalization and asinh(·/3) then 2x box mean. Only development images decoded to float32 memory-mapped arrays; no full dataset float32 load, no DataLoader workers needed. Per-epoch history and best/last checkpoints atomically persisted. Verified CPU checkpoint load, optimizer and scheduler state present; interruption/restart equivalence has not yet been exercised. Inner fold results not directly comparable to prior fold-0 ensemble; final TTA reported on inner only. Training duration in results includes final validation inference; history separates train and validation times.

## Architecture prototypes (initial CPU qualification; subsequent training completed)
- ResidualCNN: 594954 params; same width and spatial schedule, projection skips. Non-invariant control.
- SharedViewCNN C4: 584170 params; four rotations, common encoder, group mean before classifier; input B×3×H×W, encoder batch 4B; pooled B×128. D4 eight-view optional (not queued). Mean feature with linear head equals mean logits in evaluation, not mean probabilities.
- C4CNN: 420318 params; lifting rotated spatial filters, then group conv with W[g,h]=R_g W_base[(h-g) mod 4], shared BN, group and spatial pooling. Feature tensors B×4×C×H×W; exact C4 on divisible-by-16 square inputs with symmetric padding. CPU synthetic max feature equivariance error 1.58e-8, output rotation error 1.86e-9. Reflection is not claimed for C4; D4 shared view output reflection error zero in tested input. All prototypes passed gradient finiteness checks. GPU feasibility was subsequently tested; see Wave 1 results below.
- Parameter-matched conventional control (28,56,112,104) 423918 params (0.86% larger than C4).

## Execution queue
`src/x58/architectures/wave1.sh` serializes resolution (192,256), wider CNN, residual, shared C4, parameter-matched conventional control, and C4 group CNN. All use seed42/inner4/80 epochs; batch size selected by synthetic FP32 probe, 64 effective batch via accumulation when needed. Resource gate: reserved <=3500 MiB and >=25 synthetic train img/s (operational decision, not a performance hypothesis). 192 area resampling, 256 full resolution, shift radius scaled by resolution; microbatch BN differences explicitly confound resolution/symmetry comparisons if accumulation is necessary. No outer fold 0 evaluation, no test access beyond initial file count. Phase 2 components and repeated seeds/folds deferred until measured wave results justify them.

Operational issue: advertised X58 MCP start_background/system_info endpoints returned Unknown tool. User-level systemd units used instead (Linger=yes); existing unrelated jobs untouched. Baseline unit an2dl-x58-001; queued wave unit named in live status. `outputs/runs/x58/wave1_summary.md` regenerated as runs finish. Use actual files/services for current status, not this initial log. Final report notebook still needs full training results and self-contained reproducibility check.

## Wave 1 completed — 2026-11-25 16:32:28 CET
All 8 seed-42 fold-4 runs, 640 epochs, systemd exit 0. Best-checkpoint results below are exploratory because the checkpoint was chosen on the evaluation fold. All last checkpoints are retained.

| Run | Architecture | Best single F1 | Best-checkpoint D4 F1 | Epoch-80 single F1 | Params | Runtime s |
|---|---|---:|---:|---:|---:|---:|
| 001 | SmallCNN 128 | .71336 | .72018 | .70940 | 584170 | 575.79 |
| 002 | SmallCNN 192 | .67996 | .66104 | .66906 | 584170 | 1249.99 |
| 003 | SmallCNN 256 | .59376 | .59772 | .59018 | 584170 | 2232.68 |
| 004 | Wide CNN | .71474 | .71383 | .71458 | 911650 | 1223.90 |
| 005 | Residual CNN | .71867 | .70624 | .71155 | 594954 | 670.96 |
| 010 | Shared C4 | .73947 | .73501 | .73708 | 584170 | 2031.26 |
| 011 | Matched CNN | .71958 | .72313 | .71644 | 423918 | 600.43 |
| 012 | Group C4 | .71330 | .70086 | .70453 | 420318 | 1165.95 |

Negative findings: increased resolution and width do not help under this schedule; Group C4 trails its parameter-matched control. Shared C4 leads; matched CNN is efficient. Different microbatches, normalization, preprocessing and compute confound causality. Do not compare these inner scores directly to outer or HP pooled OOF.

## Wave 2 — fixed schedule, confirmation and integration (2026-11-25)
Approved original split/manifest SHA-256 unchanged. All model selection is restricted to folds 1–4, fold 0 locked. No test-image reads, no submission or Git commit/push. Root Wave 1 source and artifacts preserved. Core wrapper uses the unchanged original loop but exports last.pt at epoch 80 separately; raw best-checkpoint results are exploratory, never primary. Validation is diagnostic only, with no early stopping or adaptive schedule.

Recovered epoch-80 fold-4 ordinary/C4/D4 F1: Shared .737076/.737076/.736045; matched .716435/.719181/.715899; baseline .709397/.707947/.719602; residual .711552/.722196/.716108. Every ordinary result exactly matches recorded epoch-80 history. Per-class precision/recall/F1/support, confusion matrices, runtimes, checkpoints and SHA-256 probability exports in outputs/runs/x58/wave2/fold4. Reflection probability/logit .736045/.735933; 4.20s for 603 images, full external D4 16.64s, ordinary 2.46s. Trained Shared C4 quarter-turn max probability difference 2.98e-7, argmax agreement 100%; reflection-only vs D4 max probability difference 1.5e-7. Reflection not beneficial on fold4; do not train Shared D4 yet.

2000 paired fold4 duplicate-group bootstrap draws, 599 groups. Shared F1 CI [.698229,.773421]; delta vs ordinary baseline +.027679 CI [-.0000896,.054890]; vs baseline D4 +.017474 CI [-.004301,.040944]; vs matched ordinary +.020640 CI [-.005420,.047500]. Architecture selected on fold4, therefore exploratory even with fixed checkpoints. Bootstrap conditions on trained models and split; does not measure training-seed variance.

Dell fold4 bundle verified at 16:44:43 CET, SHA-256 66896df046571305c035a8b9695368b30181fd88b6453f2aa396a7e5b1a2acdb. Standardized columns id,label,fold,group,p0..p9; four model metadata files and all probability hashes verified. Authorized private tailnet endpoint restricted to Dell IP and bearer token, eight-hour service lifetime; Dell receiver polls for atomic complete shared/matched/baseline OOF bundles, verifies archive and CSV hashes. No large cache or checkpoints transferred. Dell destination outputs/runs/x58/received_wave1_fixed_schedule_20261125/.

Core service an2dl-x58-wave2-core: Shared C4 folds 1,2,3 (micro16); matched CNN folds 1,2,3 (micro64); original CNN folds 1,2,3 (micro64). All seed42, FP32, effective64, original augmentation/schedule. After each architecture, aggregate 2382 distinct clean development IDs, check label/fold/group, per-fold and pooled metrics, stratified paired group bootstrap (2000, fixed RNG, common group order), publish atomic OOF bundle. No fold0. Followup service waits for core complete, then 423918-param Shared C4 fold4; choose it for seed43/44 only if within .005 absolute F1 and at least 20% faster than original Shared C4; otherwise replicate original. This prespecified operational gate was chosen by the assistant, not user specified. Additional seed ensemble is fold4 only. No broad search or D4 training scheduled. Optional no-rotation, residual encoder and corruption consistency deferred pending results.

### Mathematics of symmetry modules
Let C4={0,1,2,3}, R_k rotate by k*90 degrees, phi shared encoder, GAP average spatial positions. SharedViewCNN concatenates orbit on batch axis (4B,C,H,W), encodes once with shared weights, averages H,W, reshapes (4,B,C'), averages group axis, then dropout/linear classifier. In eval, applying R_j permutes the summands: z(R_j x)=z(x); mean logits equals linear classifier of mean features (not mean probabilities). D4 adds the reflected orbit. Reflection-aware inference averages the two cosets in probability or logit space; these are different operations. C4 is not arbitrary-angle or reflection invariance. BatchNorm sees the orbit as extra batch samples; dropout occurs after pooling. Training augmentation may still affect optimization, especially reflection/translation composition and numerical reduction order.

Group C4 lifting uses W_g=R_g W, output (B,4,C,H,W). GroupConvC4 expands relative orientation filters W[g,h]=R_g W_base[(h-g) mod 4], concatenates input orientation into channels, and uses dense convolution; then reshapes back to orientation axis. GroupBN shares affine/running statistics over B*4; group pooling is per-plane max pooling, final spatial/orientation mean yields invariant logits. The group action is T_r f[g,u]=f[g-r,R_-r u]. Exact quarter-turn property requires square grids and compatible even pooling dimensions; not arbitrary-angle equivariance. Synthetic numerical tests in Wave1 and trained Shared C4 test in Wave2. No benefit established for Group C4, so deprioritized.

### Submission preparation
src/x58/wave2/fit_release.py supports explicit approved manifest/split hashes, fixed fold training or explicitly authorized full-clean fit without validation, seed and microbatch settings, CPU model checkpoints. Smaller candidate synthetic CPU forward/backward and rotation invariance passed (423918 parameters). predict_release.py provides batched inference, probability ensemble across checkpoint runs, optimized shared C4/D4 inference, guarded sample-submission-aligned CSV; no test data read, no Kaggle action implemented. CLI and synthetic smoke verified; full-clean and test end-to-end deliberately not exercised, and new fit_release runner does not yet resume interrupted training. Primary rotating confirmation uses established resumable Wave1 runner. Approval is needed before full-clean fitting (includes fold0) or test inference. No claim of fully validated submission yet.


### Wave 3 milestone — launched

# X58 Wave 3 — development evidence

Stage: launched. Generated 2026-11-26T11:59:01.485869+00:00.

## Scientific protocol
Shared C4 maps an image through the same CNN at 0, 90, 180 and 270 degrees, then averages the four feature vectors before classification. A C4 rotation permutes the set of features; averaging makes the prediction invariant up to floating-point error. Shared weights avoid quadrupling parameter count, not quadrupling computation.
OOF predicts each clean development observation using a model trained on other development folds. Duplicate groups are kept together. Pooled weighted F1 is computed over all predictions; mean fold F1 is a distinct statistic. Fold 4 was a previously explored screening fold. Seeds vary initialization and augmentation/shuffle streams; they do not change the partition.
Probability averaging preserves the fixed family ratio (50% HP4, 50% X58); a better standalone model can be redundant with HP. Rescue/harm counts and error correlations test complementarity.
KD uses the two-block HP-W3-011 teacher, fit on the student training partition. Its targets are in-sample for the teacher, not nested OOF. Per-view logits are temperature-scaled, softmaxed and averaged. CE uses smoothing 0.1; KL sums across classes and averages examples. T²=16 rescales the soft target term, and microbatch loss is weighted by the fraction of effective-batch examples. No gradients flow through fixed teacher targets.
Parameter counts 584,170 versus 86,580,480 backbone (~148×); this is not a runtime or energy claim.
Bootstrap: 2,000 paired duplicate-group draws within fold, seed 20261126; conditional on fitted models and not selection-adjusted. ECE: 15 equal-width confidence bins; Brier: sum squared error over ten classes, mean over examples.
No fold0 evaluation, test access, repeated competition inference or Kaggle upload. Public scores are team-supplied context only, not tuning evidence. AI assistance: GPT-6.2 (current verified model); Astra 6.2 findings supplied by team, not independently verified as model identity.

## Prespecified promotion decisions
```json
{
  "seed44_gate": {
    "min_pooled_weighted_f1_gain": 0.003,
    "min_macro_f1_gain": 0.0,
    "confirmation_fold_max_drop": 0.01,
    "interpretation": "Conservative prespecified operationalization of substantial degradation: any fold 1\u20133 drop greater than 0.010 fails the gate, regardless of explanation."
  },
  "kd_gate": {
    "temperature": 4,
    "alpha": 0.7,
    "min_standalone_weighted_f1_gain": 0.01,
    "min_standalone_macro_f1_gain": 0.0,
    "max_heterogeneous_weighted_f1_drop": 0.003,
    "max_heterogeneous_macro_f1_drop": 0.003,
    "interpretation": "Screening fold4 only; both heterogeneous metrics must stay within 0.003 of the matched supervised combination."
  }
}
```

## Reproduction artifacts
Per-fold training membership, config, final checkpoint, history, probabilities, metrics and hashes are under `runs/`. Complete matrices, per-class confusion, calibration, group bootstrap comparisons and subset results are under `analysis/`. Verified teacher and HP data are under `inputs/`. Transfer receipts are under `transfer/`.



### Wave 3 milestone — reference_verified

# X58 Wave 3 — development evidence

Stage: reference_verified. Generated 2026-11-26T12:00:38.096928+00:00.

## Scientific protocol
Shared C4 maps an image through the same CNN at 0, 90, 180 and 270 degrees, then averages the four feature vectors before classification. A C4 rotation permutes the set of features; averaging makes the prediction invariant up to floating-point error. Shared weights avoid quadrupling parameter count, not quadrupling computation.
OOF predicts each clean development observation using a model trained on other development folds. Duplicate groups are kept together. Pooled weighted F1 is computed over all predictions; mean fold F1 is a distinct statistic. Fold 4 was a previously explored screening fold. Seeds vary initialization and augmentation/shuffle streams; they do not change the partition.
Probability averaging preserves the fixed family ratio (50% HP4, 50% X58); a better standalone model can be redundant with HP. Rescue/harm counts and error correlations test complementarity.
KD uses the two-block HP-W3-011 teacher, fit on the student training partition. Its targets are in-sample for the teacher, not nested OOF. Per-view logits are temperature-scaled, softmaxed and averaged. CE uses smoothing 0.1; KL sums across classes and averages examples. T²=16 rescales the soft target term, and microbatch loss is weighted by the fraction of effective-batch examples. No gradients flow through fixed teacher targets.
Parameter counts 584,170 versus 86,580,480 backbone (~148×); this is not a runtime or energy claim.
Bootstrap: 2,000 paired duplicate-group draws within fold, seed 20261126; conditional on fitted models and not selection-adjusted. ECE: 15 equal-width confidence bins; Brier: sum squared error over ten classes, mean over examples.
No fold0 evaluation, test access, repeated competition inference or Kaggle upload. Public scores are team-supplied context only, not tuning evidence. AI assistance: GPT-6.2 (current verified model); Astra 6.2 findings supplied by team, not independently verified as model identity.

## Prespecified promotion decisions
```json
{
  "seed44_gate": {
    "min_pooled_weighted_f1_gain": 0.003,
    "min_macro_f1_gain": 0.0,
    "confirmation_fold_max_drop": 0.01,
    "interpretation": "Conservative prespecified operationalization of substantial degradation: any fold 1\u20133 drop greater than 0.010 fails the gate, regardless of explanation."
  },
  "kd_gate": {
    "temperature": 4,
    "alpha": 0.7,
    "min_standalone_weighted_f1_gain": 0.01,
    "min_standalone_macro_f1_gain": 0.0,
    "max_heterogeneous_weighted_f1_drop": 0.003,
    "max_heterogeneous_macro_f1_drop": 0.003,
    "interpretation": "Screening fold4 only; both heterogeneous metrics must stay within 0.003 of the matched supervised combination."
  }
}
```

## reference — 2382 examples / 2370 groups
| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| seed42 | 0.736651 | 0.706786 | 0.746851 | 0.780954 | 0.363787 | 0.059074 |
| hp4 | 0.803721 | 0.790514 | 0.806465 | 0.865473 | 0.308251 | 0.109541 |
| hp4_x58_42 | 0.809445 | 0.793553 | 0.814022 | 0.587193 | 0.276585 | 0.049346 |

| Comparison | Δ weighted F1 | 95% CI | Rescued | Harmed |
|---|---:|---|---:|---:|
| hp4_x58_42_minus_hp4 | +0.005724 | -0.002231, +0.013393 | 55 | 37 |
| seed42_minus_hp4 | -0.067070 | -0.085362, -0.049937 | 159 | 301 |

Per-class F1 (official order):
| Class | seed42 | hp4 | hp4_x58_42 |
|---|---:|---:|---:|
| 0 Spaghetti alla rinfusa (disturbed) | 0.2297 | 0.4046 | 0.3837 |
| 1 Gemelli (pair) | 0.7750 | 0.8612 | 0.8635 |
| 2 Gnocchi (round smooth) | 0.8790 | 0.8992 | 0.9048 |
| 3 Ravioli (round-ish smooth) | 0.8666 | 0.8817 | 0.8928 |
| 4 Penne (cigar) | 0.6400 | 0.8095 | 0.8049 |
| 5 Fusilli con la sbarra (barred spiral) | 0.7435 | 0.8330 | 0.8287 |
| 6 Fusilli stretti (tight spiral) | 0.6983 | 0.7195 | 0.7412 |
| 7 Riccioli (loose spiral) | 0.6160 | 0.6667 | 0.6849 |
| 8 Linguine (edge-on thin) | 0.8011 | 0.9049 | 0.9003 |
| 9 Lasagna (edge-on bulge) | 0.8187 | 0.9249 | 0.9307 |

confirmation_1_3: seed42=0.736488, hp4=0.799076, hp4_x58_42=0.806159

screening_4: seed42=0.737076, hp4=0.816151, hp4_x58_42=0.818182

## Reproduction artifacts
Per-fold training membership, config, final checkpoint, history, probabilities, metrics and hashes are under `runs/`. Complete matrices, per-class confusion, calibration, group bootstrap comparisons and subset results are under `analysis/`. Verified teacher and HP data are under `inputs/`. Transfer receipts are under `transfer/`.

