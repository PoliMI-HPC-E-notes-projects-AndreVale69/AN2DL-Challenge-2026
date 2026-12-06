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



### Wave 3 milestone — seed43_delivered

# X58 Wave 3 — development evidence

Stage: seed43_delivered. Generated 2026-11-26T13:38:58.628862+00:00.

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

## seed43 — 2382 examples / 2370 groups
| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| seed42 | 0.736651 | 0.706786 | 0.746851 | 0.780954 | 0.363787 | 0.059074 |
| seed43 | 0.759982 | 0.734622 | 0.771201 | 0.769334 | 0.351779 | 0.072307 |
| x58_42_43 | 0.745339 | 0.711381 | 0.756507 | 0.756580 | 0.351181 | 0.071055 |
| hp4 | 0.803721 | 0.790514 | 0.806465 | 0.865473 | 0.308251 | 0.109541 |
| hp4_x58_42 | 0.809445 | 0.793553 | 0.814022 | 0.587193 | 0.276585 | 0.049346 |
| hp4_x58_42_43 | 0.811101 | 0.795379 | 0.816121 | 0.580709 | 0.273351 | 0.043106 |

| Comparison | Δ weighted F1 | 95% CI | Rescued | Harmed |
|---|---:|---|---:|---:|
| seed43_minus_seed42 | +0.023331 | +0.011782, +0.035234 | 125 | 67 |
| x58_42_43_minus_seed42 | +0.008688 | +0.000101, +0.016697 | 62 | 39 |
| hp4_x58_42_minus_hp4 | +0.005724 | -0.002231, +0.013393 | 55 | 37 |
| hp4_x58_42_43_minus_hp4 | +0.007380 | -0.000607, +0.015526 | 58 | 35 |
| hp4_x58_42_43_minus_hp4_x58_42 | +0.001656 | -0.002467, +0.005645 | 14 | 9 |
| seed42_minus_hp4 | -0.067070 | -0.085362, -0.049937 | 159 | 301 |
| seed43_minus_hp4 | -0.043739 | -0.061037, -0.027463 | 169 | 253 |

Per-class F1 (official order):
| Class | seed42 | seed43 | x58_42_43 | hp4 | hp4_x58_42 | hp4_x58_42_43 |
|---|---:|---:|---:|---:|---:|---:|
| 0 Spaghetti alla rinfusa (disturbed) | 0.2297 | 0.2400 | 0.2010 | 0.4046 | 0.3837 | 0.3802 |
| 1 Gemelli (pair) | 0.7750 | 0.7984 | 0.7771 | 0.8612 | 0.8635 | 0.8682 |
| 2 Gnocchi (round smooth) | 0.8790 | 0.8820 | 0.8820 | 0.8992 | 0.9048 | 0.9091 |
| 3 Ravioli (round-ish smooth) | 0.8666 | 0.8700 | 0.8726 | 0.8817 | 0.8928 | 0.8893 |
| 4 Penne (cigar) | 0.6400 | 0.7222 | 0.6197 | 0.8095 | 0.8049 | 0.8148 |
| 5 Fusilli con la sbarra (barred spiral) | 0.7435 | 0.7727 | 0.7628 | 0.8330 | 0.8287 | 0.8278 |
| 6 Fusilli stretti (tight spiral) | 0.6983 | 0.7368 | 0.7291 | 0.7195 | 0.7412 | 0.7495 |
| 7 Riccioli (loose spiral) | 0.6160 | 0.6569 | 0.6317 | 0.6667 | 0.6849 | 0.6905 |
| 8 Linguine (edge-on thin) | 0.8011 | 0.8223 | 0.8097 | 0.9049 | 0.9003 | 0.8974 |
| 9 Lasagna (edge-on bulge) | 0.8187 | 0.8449 | 0.8281 | 0.9249 | 0.9307 | 0.9270 |

confirmation_1_3: seed42=0.736488, seed43=0.759314, x58_42_43=0.746642, hp4=0.799076, hp4_x58_42=0.806159, hp4_x58_42_43=0.807388

screening_4: seed42=0.737076, seed43=0.761609, x58_42_43=0.741325, hp4=0.816151, hp4_x58_42=0.818182, hp4_x58_42_43=0.821213

## seed44_gate.json
```json
{
  "promote": false,
  "delta": 0.0016562728835755047,
  "macro_delta": 0.0018264663804913317,
  "confirmation_fold_deltas": {
    "1": -0.0036116414696457655,
    "2": 0.004873836531852138,
    "3": 0.002230840852352034
  },
  "rule": {
    "min_pooled_weighted_f1_gain": 0.003,
    "min_macro_f1_gain": 0.0,
    "confirmation_fold_max_drop": 0.01,
    "interpretation": "Conservative prespecified operationalization of substantial degradation: any fold 1\u20133 drop greater than 0.010 fails the gate, regardless of explanation."
  },
  "paired_ci95": [
    -0.002467035372957077,
    0.005644917426340418
  ]
}
```

## Reproduction artifacts
Per-fold training membership, config, final checkpoint, history, probabilities, metrics and hashes are under `runs/`. Complete matrices, per-class confusion, calibration, group bootstrap comparisons and subset results are under `analysis/`. Verified teacher and HP data are under `inputs/`. Transfer receipts are under `transfer/`.



### Wave 3 milestone — kd_screening_delivered

# X58 Wave 3 — development evidence

Stage: kd_screening_delivered. Generated 2026-11-26T14:49:01.013750+00:00.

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

## kd_screening — 603 examples / 599 groups
| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| supervised | 0.742387 | 0.703935 | 0.751244 | 0.766634 | 0.358612 | 0.053421 |
| kd | 0.756914 | 0.725127 | 0.764511 | 0.855043 | 0.358227 | 0.144998 |
| teacher2 | 0.799977 | 0.779935 | 0.802653 | 0.723606 | 0.291104 | 0.087527 |
| hp4 | 0.816151 | 0.796728 | 0.819237 | 0.778976 | 0.286824 | 0.101537 |
| hp4_supervised | 0.818620 | 0.804949 | 0.824212 | 0.562833 | 0.267546 | 0.046493 |
| hp4_kd | 0.810184 | 0.790380 | 0.815920 | 0.594028 | 0.269625 | 0.069301 |

| Comparison | Δ weighted F1 | 95% CI | Rescued | Harmed |
|---|---:|---|---:|---:|
| kd_minus_supervised | +0.014527 | -0.006449, +0.035260 | 24 | 16 |
| supervised_minus_teacher2 | -0.057591 | -0.091679, -0.023547 | 40 | 71 |
| kd_minus_teacher2 | -0.043063 | -0.075885, -0.011899 | 40 | 63 |
| hp4_supervised_minus_hp4 | +0.002469 | -0.011215, +0.016693 | 12 | 9 |
| hp4_kd_minus_hp4 | -0.005966 | -0.025810, +0.014173 | 19 | 21 |
| hp4_kd_minus_hp4_supervised | -0.008435 | -0.024295, +0.007014 | 9 | 14 |

Per-class F1 (official order):
| Class | supervised | kd | teacher2 | hp4 | hp4_supervised | hp4_kd |
|---|---:|---:|---:|---:|---:|---:|
| 0 Spaghetti alla rinfusa (disturbed) | 0.3158 | 0.2667 | 0.3188 | 0.3284 | 0.3607 | 0.3226 |
| 1 Gemelli (pair) | 0.8142 | 0.8142 | 0.8000 | 0.8319 | 0.8421 | 0.8393 |
| 2 Gnocchi (round smooth) | 0.8687 | 0.8750 | 0.8817 | 0.8947 | 0.8901 | 0.8808 |
| 3 Ravioli (round-ish smooth) | 0.8919 | 0.9103 | 0.9371 | 0.9296 | 0.9371 | 0.9371 |
| 4 Penne (cigar) | 0.5333 | 0.6667 | 0.8000 | 0.8235 | 0.8889 | 0.8235 |
| 5 Fusilli con la sbarra (barred spiral) | 0.7286 | 0.7111 | 0.7910 | 0.8504 | 0.8421 | 0.8244 |
| 6 Fusilli stretti (tight spiral) | 0.7350 | 0.7500 | 0.7717 | 0.8000 | 0.8065 | 0.7967 |
| 7 Riccioli (loose spiral) | 0.6632 | 0.7150 | 0.7351 | 0.7358 | 0.7539 | 0.7604 |
| 8 Linguine (edge-on thin) | 0.7368 | 0.7629 | 0.8889 | 0.8776 | 0.8542 | 0.8660 |
| 9 Lasagna (edge-on bulge) | 0.7519 | 0.7794 | 0.8750 | 0.8955 | 0.8741 | 0.8529 |

screening_4: supervised=0.742387, kd=0.756914, teacher2=0.799977, hp4=0.816151, hp4_supervised=0.818620, hp4_kd=0.810184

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

## seed43 — 2382 examples / 2370 groups
| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| seed42 | 0.736651 | 0.706786 | 0.746851 | 0.780954 | 0.363787 | 0.059074 |
| seed43 | 0.759982 | 0.734622 | 0.771201 | 0.769334 | 0.351779 | 0.072307 |
| x58_42_43 | 0.745339 | 0.711381 | 0.756507 | 0.756580 | 0.351181 | 0.071055 |
| hp4 | 0.803721 | 0.790514 | 0.806465 | 0.865473 | 0.308251 | 0.109541 |
| hp4_x58_42 | 0.809445 | 0.793553 | 0.814022 | 0.587193 | 0.276585 | 0.049346 |
| hp4_x58_42_43 | 0.811101 | 0.795379 | 0.816121 | 0.580709 | 0.273351 | 0.043106 |

| Comparison | Δ weighted F1 | 95% CI | Rescued | Harmed |
|---|---:|---|---:|---:|
| seed43_minus_seed42 | +0.023331 | +0.011782, +0.035234 | 125 | 67 |
| x58_42_43_minus_seed42 | +0.008688 | +0.000101, +0.016697 | 62 | 39 |
| hp4_x58_42_minus_hp4 | +0.005724 | -0.002231, +0.013393 | 55 | 37 |
| hp4_x58_42_43_minus_hp4 | +0.007380 | -0.000607, +0.015526 | 58 | 35 |
| hp4_x58_42_43_minus_hp4_x58_42 | +0.001656 | -0.002467, +0.005645 | 14 | 9 |
| seed42_minus_hp4 | -0.067070 | -0.085362, -0.049937 | 159 | 301 |
| seed43_minus_hp4 | -0.043739 | -0.061037, -0.027463 | 169 | 253 |

Per-class F1 (official order):
| Class | seed42 | seed43 | x58_42_43 | hp4 | hp4_x58_42 | hp4_x58_42_43 |
|---|---:|---:|---:|---:|---:|---:|
| 0 Spaghetti alla rinfusa (disturbed) | 0.2297 | 0.2400 | 0.2010 | 0.4046 | 0.3837 | 0.3802 |
| 1 Gemelli (pair) | 0.7750 | 0.7984 | 0.7771 | 0.8612 | 0.8635 | 0.8682 |
| 2 Gnocchi (round smooth) | 0.8790 | 0.8820 | 0.8820 | 0.8992 | 0.9048 | 0.9091 |
| 3 Ravioli (round-ish smooth) | 0.8666 | 0.8700 | 0.8726 | 0.8817 | 0.8928 | 0.8893 |
| 4 Penne (cigar) | 0.6400 | 0.7222 | 0.6197 | 0.8095 | 0.8049 | 0.8148 |
| 5 Fusilli con la sbarra (barred spiral) | 0.7435 | 0.7727 | 0.7628 | 0.8330 | 0.8287 | 0.8278 |
| 6 Fusilli stretti (tight spiral) | 0.6983 | 0.7368 | 0.7291 | 0.7195 | 0.7412 | 0.7495 |
| 7 Riccioli (loose spiral) | 0.6160 | 0.6569 | 0.6317 | 0.6667 | 0.6849 | 0.6905 |
| 8 Linguine (edge-on thin) | 0.8011 | 0.8223 | 0.8097 | 0.9049 | 0.9003 | 0.8974 |
| 9 Lasagna (edge-on bulge) | 0.8187 | 0.8449 | 0.8281 | 0.9249 | 0.9307 | 0.9270 |

confirmation_1_3: seed42=0.736488, seed43=0.759314, x58_42_43=0.746642, hp4=0.799076, hp4_x58_42=0.806159, hp4_x58_42_43=0.807388

screening_4: seed42=0.737076, seed43=0.761609, x58_42_43=0.741325, hp4=0.816151, hp4_x58_42=0.818182, hp4_x58_42_43=0.821213

## seed44_gate.json
```json
{
  "promote": false,
  "delta": 0.0016562728835755047,
  "macro_delta": 0.0018264663804913317,
  "confirmation_fold_deltas": {
    "1": -0.0036116414696457655,
    "2": 0.004873836531852138,
    "3": 0.002230840852352034
  },
  "rule": {
    "min_pooled_weighted_f1_gain": 0.003,
    "min_macro_f1_gain": 0.0,
    "confirmation_fold_max_drop": 0.01,
    "interpretation": "Conservative prespecified operationalization of substantial degradation: any fold 1\u20133 drop greater than 0.010 fails the gate, regardless of explanation."
  },
  "paired_ci95": [
    -0.002467035372957077,
    0.005644917426340418
  ]
}
```

## kd_gate.json
```json
{
  "promote": false,
  "delta": 0.014527429367919065,
  "macro_delta": 0.021191811095184088,
  "heterogeneous_delta": -0.008435233646695628,
  "heterogeneous_macro_delta": -0.014568910441317473,
  "rule": {
    "temperature": 4,
    "alpha": 0.7,
    "min_standalone_weighted_f1_gain": 0.01,
    "min_standalone_macro_f1_gain": 0.0,
    "max_heterogeneous_weighted_f1_drop": 0.003,
    "max_heterogeneous_macro_f1_drop": 0.003,
    "interpretation": "Screening fold4 only; both heterogeneous metrics must stay within 0.003 of the matched supervised combination."
  },
  "paired_ci95": [
    -0.006449428530228465,
    0.03526011513929975
  ],
  "heterogeneous_ci95": [
    -0.024294794444262868,
    0.0070137822966117955
  ]
}
```

## Reproduction artifacts
Per-fold training membership, config, final checkpoint, history, probabilities, metrics and hashes are under `runs/`. Complete matrices, per-class confusion, calibration, group bootstrap comparisons and subset results are under `analysis/`. Verified teacher and HP data are under `inputs/`. Transfer receipts are under `transfer/`.



### Wave 3 milestone — final

# X58 Wave 3 — development evidence

Stage: final. Generated 2026-11-26T14:49:04.041912+00:00.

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

## kd_screening — 603 examples / 599 groups
| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| supervised | 0.742387 | 0.703935 | 0.751244 | 0.766634 | 0.358612 | 0.053421 |
| kd | 0.756914 | 0.725127 | 0.764511 | 0.855043 | 0.358227 | 0.144998 |
| teacher2 | 0.799977 | 0.779935 | 0.802653 | 0.723606 | 0.291104 | 0.087527 |
| hp4 | 0.816151 | 0.796728 | 0.819237 | 0.778976 | 0.286824 | 0.101537 |
| hp4_supervised | 0.818620 | 0.804949 | 0.824212 | 0.562833 | 0.267546 | 0.046493 |
| hp4_kd | 0.810184 | 0.790380 | 0.815920 | 0.594028 | 0.269625 | 0.069301 |

| Comparison | Δ weighted F1 | 95% CI | Rescued | Harmed |
|---|---:|---|---:|---:|
| kd_minus_supervised | +0.014527 | -0.006449, +0.035260 | 24 | 16 |
| supervised_minus_teacher2 | -0.057591 | -0.091679, -0.023547 | 40 | 71 |
| kd_minus_teacher2 | -0.043063 | -0.075885, -0.011899 | 40 | 63 |
| hp4_supervised_minus_hp4 | +0.002469 | -0.011215, +0.016693 | 12 | 9 |
| hp4_kd_minus_hp4 | -0.005966 | -0.025810, +0.014173 | 19 | 21 |
| hp4_kd_minus_hp4_supervised | -0.008435 | -0.024295, +0.007014 | 9 | 14 |

Per-class F1 (official order):
| Class | supervised | kd | teacher2 | hp4 | hp4_supervised | hp4_kd |
|---|---:|---:|---:|---:|---:|---:|
| 0 Spaghetti alla rinfusa (disturbed) | 0.3158 | 0.2667 | 0.3188 | 0.3284 | 0.3607 | 0.3226 |
| 1 Gemelli (pair) | 0.8142 | 0.8142 | 0.8000 | 0.8319 | 0.8421 | 0.8393 |
| 2 Gnocchi (round smooth) | 0.8687 | 0.8750 | 0.8817 | 0.8947 | 0.8901 | 0.8808 |
| 3 Ravioli (round-ish smooth) | 0.8919 | 0.9103 | 0.9371 | 0.9296 | 0.9371 | 0.9371 |
| 4 Penne (cigar) | 0.5333 | 0.6667 | 0.8000 | 0.8235 | 0.8889 | 0.8235 |
| 5 Fusilli con la sbarra (barred spiral) | 0.7286 | 0.7111 | 0.7910 | 0.8504 | 0.8421 | 0.8244 |
| 6 Fusilli stretti (tight spiral) | 0.7350 | 0.7500 | 0.7717 | 0.8000 | 0.8065 | 0.7967 |
| 7 Riccioli (loose spiral) | 0.6632 | 0.7150 | 0.7351 | 0.7358 | 0.7539 | 0.7604 |
| 8 Linguine (edge-on thin) | 0.7368 | 0.7629 | 0.8889 | 0.8776 | 0.8542 | 0.8660 |
| 9 Lasagna (edge-on bulge) | 0.7519 | 0.7794 | 0.8750 | 0.8955 | 0.8741 | 0.8529 |

screening_4: supervised=0.742387, kd=0.756914, teacher2=0.799977, hp4=0.816151, hp4_supervised=0.818620, hp4_kd=0.810184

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

## seed43 — 2382 examples / 2370 groups
| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| seed42 | 0.736651 | 0.706786 | 0.746851 | 0.780954 | 0.363787 | 0.059074 |
| seed43 | 0.759982 | 0.734622 | 0.771201 | 0.769334 | 0.351779 | 0.072307 |
| x58_42_43 | 0.745339 | 0.711381 | 0.756507 | 0.756580 | 0.351181 | 0.071055 |
| hp4 | 0.803721 | 0.790514 | 0.806465 | 0.865473 | 0.308251 | 0.109541 |
| hp4_x58_42 | 0.809445 | 0.793553 | 0.814022 | 0.587193 | 0.276585 | 0.049346 |
| hp4_x58_42_43 | 0.811101 | 0.795379 | 0.816121 | 0.580709 | 0.273351 | 0.043106 |

| Comparison | Δ weighted F1 | 95% CI | Rescued | Harmed |
|---|---:|---|---:|---:|
| seed43_minus_seed42 | +0.023331 | +0.011782, +0.035234 | 125 | 67 |
| x58_42_43_minus_seed42 | +0.008688 | +0.000101, +0.016697 | 62 | 39 |
| hp4_x58_42_minus_hp4 | +0.005724 | -0.002231, +0.013393 | 55 | 37 |
| hp4_x58_42_43_minus_hp4 | +0.007380 | -0.000607, +0.015526 | 58 | 35 |
| hp4_x58_42_43_minus_hp4_x58_42 | +0.001656 | -0.002467, +0.005645 | 14 | 9 |
| seed42_minus_hp4 | -0.067070 | -0.085362, -0.049937 | 159 | 301 |
| seed43_minus_hp4 | -0.043739 | -0.061037, -0.027463 | 169 | 253 |

Per-class F1 (official order):
| Class | seed42 | seed43 | x58_42_43 | hp4 | hp4_x58_42 | hp4_x58_42_43 |
|---|---:|---:|---:|---:|---:|---:|
| 0 Spaghetti alla rinfusa (disturbed) | 0.2297 | 0.2400 | 0.2010 | 0.4046 | 0.3837 | 0.3802 |
| 1 Gemelli (pair) | 0.7750 | 0.7984 | 0.7771 | 0.8612 | 0.8635 | 0.8682 |
| 2 Gnocchi (round smooth) | 0.8790 | 0.8820 | 0.8820 | 0.8992 | 0.9048 | 0.9091 |
| 3 Ravioli (round-ish smooth) | 0.8666 | 0.8700 | 0.8726 | 0.8817 | 0.8928 | 0.8893 |
| 4 Penne (cigar) | 0.6400 | 0.7222 | 0.6197 | 0.8095 | 0.8049 | 0.8148 |
| 5 Fusilli con la sbarra (barred spiral) | 0.7435 | 0.7727 | 0.7628 | 0.8330 | 0.8287 | 0.8278 |
| 6 Fusilli stretti (tight spiral) | 0.6983 | 0.7368 | 0.7291 | 0.7195 | 0.7412 | 0.7495 |
| 7 Riccioli (loose spiral) | 0.6160 | 0.6569 | 0.6317 | 0.6667 | 0.6849 | 0.6905 |
| 8 Linguine (edge-on thin) | 0.8011 | 0.8223 | 0.8097 | 0.9049 | 0.9003 | 0.8974 |
| 9 Lasagna (edge-on bulge) | 0.8187 | 0.8449 | 0.8281 | 0.9249 | 0.9307 | 0.9270 |

confirmation_1_3: seed42=0.736488, seed43=0.759314, x58_42_43=0.746642, hp4=0.799076, hp4_x58_42=0.806159, hp4_x58_42_43=0.807388

screening_4: seed42=0.737076, seed43=0.761609, x58_42_43=0.741325, hp4=0.816151, hp4_x58_42=0.818182, hp4_x58_42_43=0.821213

## seed44_gate.json
```json
{
  "promote": false,
  "delta": 0.0016562728835755047,
  "macro_delta": 0.0018264663804913317,
  "confirmation_fold_deltas": {
    "1": -0.0036116414696457655,
    "2": 0.004873836531852138,
    "3": 0.002230840852352034
  },
  "rule": {
    "min_pooled_weighted_f1_gain": 0.003,
    "min_macro_f1_gain": 0.0,
    "confirmation_fold_max_drop": 0.01,
    "interpretation": "Conservative prespecified operationalization of substantial degradation: any fold 1\u20133 drop greater than 0.010 fails the gate, regardless of explanation."
  },
  "paired_ci95": [
    -0.002467035372957077,
    0.005644917426340418
  ]
}
```

## kd_gate.json
```json
{
  "promote": false,
  "delta": 0.014527429367919065,
  "macro_delta": 0.021191811095184088,
  "heterogeneous_delta": -0.008435233646695628,
  "heterogeneous_macro_delta": -0.014568910441317473,
  "rule": {
    "temperature": 4,
    "alpha": 0.7,
    "min_standalone_weighted_f1_gain": 0.01,
    "min_standalone_macro_f1_gain": 0.0,
    "max_heterogeneous_weighted_f1_drop": 0.003,
    "max_heterogeneous_macro_f1_drop": 0.003,
    "interpretation": "Screening fold4 only; both heterogeneous metrics must stay within 0.003 of the matched supervised combination."
  },
  "paired_ci95": [
    -0.006449428530228465,
    0.03526011513929975
  ],
  "heterogeneous_ci95": [
    -0.024294794444262868,
    0.0070137822966117955
  ]
}
```

## Reproduction artifacts
Per-fold training membership, config, final checkpoint, history, probabilities, metrics and hashes are under `runs/`. Complete matrices, per-class confusion, calibration, group bootstrap comparisons and subset results are under `analysis/`. Verified teacher and HP data are under `inputs/`. Transfer receipts are under `transfer/`.



### Competition submission — HP4/X58 seed-42 fixed 50/50 (2026-11-26)

Team-authorized combination of existing final competition probabilities only: p = 0.50 HP4 + 0.50 Shared C4 seed42. No weight search, training, inference, test-label inspection, leaderboard optimization or upload. Complete development reference 0.8094450967385645 weighted F1 on 2382 observations / 2370 groups, not a competition score.
Both final fits used the identical 2985-row approved training membership. HP4 config compared against four HP-W4-001 folds; X58 config compared against four fixed Wave 2 folds. HP4 uses mean of four orientation softmax probabilities; saved logits replay on Dell max absolute difference 1.8486116692972843e-07. X58 uses ordinary inference with internal C4 feature pooling. All source artifacts and checkpoint hashes verified; pretrained weight identity is recorded provenance, not a new hash of the original pretrained binary.

HP4 checkpoint SHA256: 3d19346d7165b40da5f2a83d9188824eed75becfa5346a2e508c7c462d718e22
X58 checkpoint SHA256: 06ac3f447be591eca28e09c6ebbc48fcbfc596ae5b99c7e9711c643396c83455
Submission SHA256: 1ec0062a4c1b4a4de158c69978d10848a480d9ac5c1f828ceaad39fa905c3cf6
Probability SHA256: 983c7ba2d44862048a7a9b2927e2b6a49f6b6d40a3654e9966528c666d45a65b
Transfer manifest SHA256: 7c8e2992ffa560383d68377bbba5eab4ab85bfeb73249ae6065985334b9103d6
Official template SHA256: 417de953194f8497793abf5952baac3ed0ac832570979b41af6a3a026a65a73d
Rows: 14736; exact class order 0–9; independent scalar recombination and Dell recombination both max absolute delta 0.0; all labels match argmax; X58 and Dell validators passed.

Disagreement counts (not error rates; test labels unavailable):
- ensemble_vs_hp4: 814 (5.524%)
- ensemble_vs_x58: 2983 (20.243%)
- hp4_vs_x58: 3755 (25.482%)
- ensemble_differs_from_both: 42 (0.285%)

X58: /home/andre/AN2DL-X58/outputs/runs/x58/heterogeneous_submission_hp4_x58_seed42/submission.csv
Dell: /home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/x58/heterogeneous_submission_hp4_x58_seed42/submission.csv
All 12 manifest-listed files verified after authenticated private SSH transfer, then independently recombined on Dell; receipt copied back and hash-matched. AI assistance: GPT-6.2. No Git commit or push.


### Wave 4 milestone — diagnostics

# X58 Wave 4 — Geometry-aware morphology

Milestone: diagnostics · generated 2026-11-26T18:36:12.597735+00:00.

## 1. Executive summary
The strict protocol keeps 2,104 clean rows / 2,097 conservative safety groups, with 278 historical clean development observations embargoed (130 locked-related). Geometry descriptors add +0.038231 weighted F1 to the legacy HGB in training-side rotating-fold diagnostics. The diagnostic gate passes; the selected neural intervention is a lightweight log-polar branch with a parameter-matched Cartesian branch control. Neither descriptor results nor transformation tests establish a neural or competition improvement.
## 2. Historical evidence
Shared C4 seed43 historical OOF 0.759982 vs seed42 0.736651; seed42+43 HP4 heterogeneous 0.811101. KD improved standalone fold4 by 0.014527 but decreased HP4 combination by 0.008435; no promotion. Historical resolution trials 192/256 were worse than 128 with seed42; do not rerun blindly. Team-supplied public scores .8274 and .8282 are recorded as context, never used to tune.
## 3. Data audit and strict protocol
Original Astra SHA256SUMS verified for 24 selected files. All four pilot memberships reconstructed independently; HP Wave5 strict membership independently hash-verified and identical. Strict fold sizes 515,531,533,525. 24 strong training-side links independently supported by >=3 native high-pass tiles (unmasked identity-only spot check, not a full independent census). Fold0 pixels not opened. Original clean, grey, blank, overlay labels unchanged. Astra estimates 2,982 clean source families, 14 potentially new nonblank source families outside clean, zero verified new labelled independent sources. No recovery/extra data.
Exact original manifest/split digests and current branch/revision in audit.json; strict manifest SHA256 918c88006814e67a772a391f253acd5955d401b88576d1f63755337099d0415a. Safety guard single-fold rule and removal of discordant clean pairs reproduce Astra; no fitting on embargoed families. Existing HP predictions restricted to strict IDs, but HP historically trained on extra embargoed observations; same fixed HP member in comparisons, not a strict retrained teacher.
## 4. Morphological error anatomy
| Model | Scope | Weighted F1 | Errors | 0↔7 | 6↔7 |
|---|---|---:|---:|---:|---:|
| hp4 | historical | 0.803721 | 461 | 70 | 79 |
| hp4 | strict_subset | 0.801719 | 411 | 64 | 68 |
| seed42 | historical | 0.736651 | 603 | 68 | 74 |
| seed42 | strict_subset | 0.733323 | 538 | 63 | 66 |
| seed43 | historical | 0.759982 | 545 | 67 | 66 |
| seed43 | strict_subset | 0.757632 | 485 | 62 | 55 |
| hp4_x58_42 | historical | 0.809445 | 443 | 73 | 71 |
| hp4_x58_42 | strict_subset | 0.805469 | 399 | 67 | 62 |
| hp4_x58_42_43 | historical | 0.811101 | 438 | 70 | 70 |
| hp4_x58_42_43 | strict_subset | 0.807353 | 394 | 64 | 61 |

The two confusions remain substantial on strict IDs. They are associated with overlapping morphology measurements; label ambiguity, low visibility, resolution and aggregation are plausible, not proven causal. No re-labelling. Historical OOF subset is not matched strict training.
## 5. Structural descriptor diagnostics
Folds 1–3 only, train on two and validate on third. HGB 150 iterations, LR .06, 31 leaves, L2=1, no early stopping, seed43. Reuse existing 36-ish scalar features (exclude HOG/PSD), add per-radius angular Fourier modes, radial moments, phase coherence and winding proxies; all features deterministic per image. Pair probes standardize on training rows only.
| Representation | Weighted F1 | Macro F1 | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| legacy_scalar | 0.577526 | 0.557334 | 1.292954 | 0.576816 | 0.164332 |
| geometry_only | 0.504759 | 0.458473 | 1.516912 | 0.653296 | 0.178353 |
| legacy_plus_geometry | 0.615757 | 0.581705 | 1.179782 | 0.524250 | 0.132379 |

| Pair probe | 0 vs 7 ROC AUC | 6 vs 7 ROC AUC |
|---|---:|---:|
| legacy_pitch | 0.602083 | 0.698667 |
| asymmetry | 0.640791 | 0.666302 |
| geometry | 0.728580 | 0.784218 |
| legacy_scalar | 0.685908 | 0.820181 |
| legacy_plus_geometry | 0.723899 | 0.788616 |

Asymmetry is highest on disturbed galaxies but overlaps loose spirals. Geometry package improves 0/7 pair discrimination over legacy scalars, but not 6/7. Ten-class HGB fusion improves on all three training-side folds; this supports complementary information rather than geometric replacement. Individual pitch proxy frequently saturates near the maximum (0 slope), so it is not accepted as physical pitch ground truth. Historical margin correlations are weak (absolute Spearman <.09).
## 6. Polar and log-polar analysis
r=a exp(bθ) implies log r=log a+bθ, pitch=arctan(|b|). For ideal m-arm pattern phase slope is m/b; estimate a proxy from maximum coherent angular phase score. Real inclination, bars, multiple nuclei and noise violate ideal assumptions. Log sampling 32×64, r=1.5…60 pixels at 128 resolution, angular circular padding. No deprojection; center estimated from smoothed positive noise-normalized intensity inside fixed central aperture, clipped to ±16. Original RGB branch preserves size, color and ellipticity.
| Ideal pitch | Resolution | Estimated pitch | Coherence |
|---:|---:|---:|---:|
| 10 | 128 | 9.8658 | 0.9847 |
| 10 | 256 | 9.8658 | 0.9936 |
| 20 | 128 | 19.9831 | 0.9998 |
| 20 | 256 | 19.9831 | 1.0000 |
| 35 | 128 | 33.6901 | 0.9947 |
| 35 | 256 | 33.6901 | 0.9951 |

## 7. Rotation, centering and corruption qualification
| Diagnostic | Median azimuthal residual correlation |
|---|---:|
| rotation_corr | 1.000000 |
| center_shift_corr | 0.780295 |
| fixed_center_corr | 0.609971 |
| native128_corr | 0.971510 |
| center_offset | 2.427471 |
| channel_permutation_corr | 1.000000 |
| gain_1_3_corr | 0.993362 |
| blur_sigma1_5_corr | 0.931187 |
| noise_sd5_corr | 0.997962 |
| native_high_vs_low | 0.971510 |
| native_high_vs_upsampled | 0.970806 |
| low_vs_upsampled | 0.998802 |
| rotation37_corr | 0.978176 |

Center displacement is the main identified vulnerability. Quarter-turn rotation gives angular cyclic shifts; arbitrary angles approximate this after interpolation. RGB channel reversal invariance is for grayscale structural map only, not the RGB CNN. Native256 versus upsampled 128 correlation ≈.971; no evidence to prioritize expensive high-resolution training yet. Actual stratified 10-class gallery `morphology_gallery.png` shows original, linear polar, log-polar and angular residual; all examples drawn from training-side eligible IDs.
## 8. Shared C4 representation and spatial information
Pinned SmallCNN blocks: 2×3×3 conv-BN-ReLU then 2×2 maxpool, widths 32,64,128,128. Final 8×8×128 feature map; theoretical receptive field after fourth pooling is 76×76 input pixels with stride16. GAP discards explicit location; nonlinear encoder can retain arrangement in channels but not guaranteed. Each C4 orientation uses shared weights; orbit mean gives invariant logits in eval, not layerwise equivariant maps. Probe final GAP vs four radial bins, quadrant bins, earlier-layer features, descriptor fusion; train embeddings in-sample from matched baseline, fold4 held out, screening association not causal proof.
## 9. Architecture and scientific motivation
Selected logpolar: preserve original 584,170-parameter encoder/head; extra grayscale log-polar branch conv channels 8→16→24, two maxpools, 4 radial regions ×24 channels, angular average, orbit mean, zero-initialized residual linear head. 589,906 parameters (+5,736, <1%). Cartesian control has identical parameters and widths, uses 32×64 grayscale resize and nonperiodic padding. Thus tested intervention is representation + boundary convention, not transform alone. Original schedule seed43, 80 epochs, AdamW .002, WD .0001, smoothing .1, warmup3 cosine, effective64 micro16 FP32; original D4 and ±8 cyclic translation. Branch transform computed on augmented input. No global augmentation change. Optional radial pooling family only if logpolar diagnostic fails and spatial probe qualifies.
## 10. Controlled results and 11. Compute / uncertainty / per-class evidence
Only completed metadata are summarized below. All new results use predetermined epoch80. Paired 2,000 bootstrap repeats seed20261126 stratified by fold and safety group, conditional on fitted models; not training-seed or selection-adjusted uncertainty.

### diagnostic_replay.json
- legacy_scalar: weighted F1 0.577526, CI [0.5516522721409393, 0.6024721679311981].
- geometry_only: weighted F1 0.504759, CI [0.48145111942315255, 0.5292866442048688].
- legacy_plus_geometry: weighted F1 0.615757, CI [0.5914161124749925, 0.6402542763453484].
- hp4: weighted F1 0.799273, CI [0.7785728420066653, 0.8199385682068278].
- historical_seed43: weighted F1 0.757594, CI [0.7359843847516838, 0.7791911565699601].
- hp4_legacy_scalar: weighted F1 0.791961, CI [0.7693989599577935, 0.8121022261360404].
- hp4_geometry_fusion: weighted F1 0.787814, CI [0.7647996740431809, 0.8084582388795729].
- cnn_legacy_scalar: weighted F1 0.709705, CI [0.685893063857409, 0.7333806785477365].
- cnn_geometry_fusion: weighted F1 0.711745, CI [0.6870949415584228, 0.7354785462050365].
- legacy_plus_geometry_minus_legacy_scalar: delta +0.038231, paired CI [0.019081993841991194, 0.05859027532915296].
- hp4_geometry_fusion_minus_hp4: delta -0.011458, paired CI [-0.024817411780960082, 0.0023943518920958367].
- hp4_geometry_fusion_minus_hp4_legacy_scalar: delta -0.004147, paired CI [-0.01489860273875426, 0.00726414791647719].
- cnn_geometry_fusion_minus_historical_seed43: delta -0.045850, paired CI [-0.06616758251808219, -0.02611535843089913].
- cnn_geometry_fusion_minus_cnn_legacy_scalar: delta +0.002040, paired CI [-0.014331049954085769, 0.017999460595932992].

## 12. Heterogeneous ensemble and calibration
Fixed 50% HP4 + 50% new CNN. Both new CNN arms use exactly the strict membership. Historical HP4 and historical X58 ensembles are restricted comparators, not strict retraining. Use only aligned development predictions. See machine-readable analyses for precision, recall, normalized confusion matrices, error agreement/correlation, group CIs and individual predictions.
## 13. Corruption-aware integration dependency
No Dell augmentation incorporated. The observed preliminary permutation result has promising synthetic stress gain but no independently confirmed strict-protocol eligibility/promotion. Dell Wave7 finite-D4 comparison gate did not promote its tested alternative. Do not assume this is the same experiment. No competition distribution statistics used.
## 14. Negative findings and decisions
Asymmetry alone is weak, physical pitch proxy rejected, high-resolution neural search deferred; geometry-only HGB below legacy HGB, fusion useful; no blanket deprojection; no teacher imitation or new seed search. Diagnostic gate passed: True.

## 15. Reproduction and provenance
From isolated X58 worktree with approved input files and the original pinned environment: `export PATH=/home/andre/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv`. Commands: `uv run --locked --no-sync python src/x58/wave4/audit.py`; `... diagnose.py`; `... qualify_geometry.py`; `... diagnostic_replay.py`; `... train_strict.py baseline 4`; `... probe_spatial.py`; `... qualify_models.py cuda baseline cart_control logpolar`; `... train_strict.py cart_control 4`; `... train_strict.py logpolar 4`; `... evaluate.py screening baseline cart_control logpolar`; `... stress.py baseline cart_control logpolar`; then conditional folds as defined in pipeline.sh. Use a fresh isolated output directory/worktree to reproduce; existing runs never overwritten. Configs, exact memberships, final checkpoints, histories and probabilities under runs/. Source and artifact checksums in transfer manifests.
Literature (original research, no external datasets):
- Dieleman, Willett & Dambre 2015, Rotation-invariant convolutional neural networks for galaxy morphology prediction — https://arxiv.org/abs/1503.07077 — shared rotations exploit image symmetry; orientation averaging is already established in X58
- Lotz, Primack & Madau 2004, A New Non-Parametric Approach to Galaxy Morphological Classification — https://arxiv.org/abs/astro-ph/0311352 — Gini/M20 and concentration/asymmetry are useful but quality/segmentation dependent; reuse existing descriptor code
- Esteves et al. 2018, Polar Transformer Networks — https://arxiv.org/abs/1709.01889 — polar sampling converts rotation to angular translation; test center error and circular padding before training

## 16. Recommendations and limitations
Only promote geometry on fixed practical and calibration/cost guards, capacity control and positive heterogeneous contribution. Strict baseline all folds independent of promotion. More expensive resolution, auxiliary supervision, deprojection, harmonic convolution, alternative teacher and augmentation integration are deferred absent evidence. Historical HP reference is not a fully strict retrained model. A single screening fold cannot establish generalization; report confirmation folds separately. AI assistance: GPT-6.2; Astra/Opus findings team-reported unless reproduced. No fold0 development evaluation, test inference, external data, upload, commits or pushes.

Current milestone diagnostics. Incomplete training/analysis is explicitly pending until its final metadata and receipt exist.



### Wave 4 milestone — diagnostics_verified

# X58 Wave 4 — Geometry-aware morphology

Milestone: diagnostics_verified · generated 2026-11-26T18:37:22.246691+00:00.

## 1. Executive summary
The strict protocol keeps 2,104 clean rows / 2,097 conservative safety groups, with 278 historical clean development observations embargoed (130 locked-related). Geometry descriptors add +0.038231 weighted F1 to the legacy HGB in training-side rotating-fold diagnostics. The diagnostic gate passes; the selected neural intervention is a lightweight log-polar branch with a parameter-matched Cartesian branch control. Neither descriptor results nor transformation tests establish a neural or competition improvement.
## 2. Historical evidence
Shared C4 seed43 historical OOF 0.759982 vs seed42 0.736651; seed42+43 HP4 heterogeneous 0.811101. KD improved standalone fold4 by 0.014527 but decreased HP4 combination by 0.008435; no promotion. Historical resolution trials 192/256 were worse than 128 with seed42; do not rerun blindly. Team-supplied public scores .8274 and .8282 are recorded as context, never used to tune.
## 3. Data audit and strict protocol
Original Astra SHA256SUMS verified for 24 selected files. All four pilot memberships reconstructed independently; HP Wave5 strict membership independently hash-verified and identical. Strict fold sizes 515,531,533,525. 24 strong training-side links independently supported by >=3 native high-pass tiles (unmasked identity-only spot check, not a full independent census). Fold0 pixels not opened. Original clean, grey, blank, overlay labels unchanged. Astra estimates 2,982 clean source families, 14 potentially new nonblank source families outside clean, zero verified new labelled independent sources. No recovery/extra data.
Exact original manifest/split digests and current branch/revision in audit.json; strict manifest SHA256 918c88006814e67a772a391f253acd5955d401b88576d1f63755337099d0415a. Safety guard single-fold rule and removal of discordant clean pairs reproduce Astra; no fitting on embargoed families. Existing HP predictions restricted to strict IDs, but HP historically trained on extra embargoed observations; same fixed HP member in comparisons, not a strict retrained teacher.
## 4. Morphological error anatomy
| Model | Scope | Weighted F1 | Errors | 0↔7 | 6↔7 |
|---|---|---:|---:|---:|---:|
| hp4 | historical | 0.803721 | 461 | 70 | 79 |
| hp4 | strict_subset | 0.801719 | 411 | 64 | 68 |
| seed42 | historical | 0.736651 | 603 | 68 | 74 |
| seed42 | strict_subset | 0.733323 | 538 | 63 | 66 |
| seed43 | historical | 0.759982 | 545 | 67 | 66 |
| seed43 | strict_subset | 0.757632 | 485 | 62 | 55 |
| hp4_x58_42 | historical | 0.809445 | 443 | 73 | 71 |
| hp4_x58_42 | strict_subset | 0.805469 | 399 | 67 | 62 |
| hp4_x58_42_43 | historical | 0.811101 | 438 | 70 | 70 |
| hp4_x58_42_43 | strict_subset | 0.807353 | 394 | 64 | 61 |

The two confusions remain substantial on strict IDs. They are associated with overlapping morphology measurements; label ambiguity, low visibility, resolution and aggregation are plausible, not proven causal. No re-labelling. Historical OOF subset is not matched strict training.
## 5. Structural descriptor diagnostics
Folds 1–3 only, train on two and validate on third. HGB 150 iterations, LR .06, 31 leaves, L2=1, no early stopping, seed43. Reuse existing 36-ish scalar features (exclude HOG/PSD), add per-radius angular Fourier modes, radial moments, phase coherence and winding proxies; all features deterministic per image. Pair probes standardize on training rows only.
| Representation | Weighted F1 | Macro F1 | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| legacy_scalar | 0.577526 | 0.557334 | 1.292954 | 0.576816 | 0.164332 |
| geometry_only | 0.504759 | 0.458473 | 1.516912 | 0.653296 | 0.178353 |
| legacy_plus_geometry | 0.615757 | 0.581705 | 1.179782 | 0.524250 | 0.132379 |

| Pair probe | 0 vs 7 ROC AUC | 6 vs 7 ROC AUC |
|---|---:|---:|
| legacy_pitch | 0.602083 | 0.698667 |
| asymmetry | 0.640791 | 0.666302 |
| geometry | 0.728580 | 0.784218 |
| legacy_scalar | 0.685908 | 0.820181 |
| legacy_plus_geometry | 0.723899 | 0.788616 |

Asymmetry is highest on disturbed galaxies but overlaps loose spirals. Geometry package improves 0/7 pair discrimination over legacy scalars, but not 6/7. Ten-class HGB fusion improves on all three training-side folds; this supports complementary information rather than geometric replacement. Individual pitch proxy frequently saturates near the maximum (0 slope), so it is not accepted as physical pitch ground truth. Historical margin correlations are weak (absolute Spearman <.09).
## 6. Polar and log-polar analysis
r=a exp(bθ) implies log r=log a+bθ, pitch=arctan(|b|). For ideal m-arm pattern phase slope is m/b; estimate a proxy from maximum coherent angular phase score. Real inclination, bars, multiple nuclei and noise violate ideal assumptions. Log sampling 32×64, r=1.5…60 pixels at 128 resolution, angular circular padding. No deprojection; center estimated from smoothed positive noise-normalized intensity inside fixed central aperture, clipped to ±16. Original RGB branch preserves size, color and ellipticity.
| Ideal pitch | Resolution | Estimated pitch | Coherence |
|---:|---:|---:|---:|
| 10 | 128 | 9.8658 | 0.9847 |
| 10 | 256 | 9.8658 | 0.9936 |
| 20 | 128 | 19.9831 | 0.9998 |
| 20 | 256 | 19.9831 | 1.0000 |
| 35 | 128 | 33.6901 | 0.9947 |
| 35 | 256 | 33.6901 | 0.9951 |

## 7. Rotation, centering and corruption qualification
| Diagnostic | Median azimuthal residual correlation |
|---|---:|
| rotation_corr | 1.000000 |
| center_shift_corr | 0.780295 |
| fixed_center_corr | 0.609971 |
| native128_corr | 0.971510 |
| center_offset | 2.427471 |
| channel_permutation_corr | 1.000000 |
| gain_1_3_corr | 0.993362 |
| blur_sigma1_5_corr | 0.931187 |
| noise_sd5_corr | 0.997962 |
| native_high_vs_low | 0.971510 |
| native_high_vs_upsampled | 0.970806 |
| low_vs_upsampled | 0.998802 |
| rotation37_corr | 0.978176 |

Center displacement is the main identified vulnerability. Quarter-turn rotation gives angular cyclic shifts; arbitrary angles approximate this after interpolation. RGB channel reversal invariance is for grayscale structural map only, not the RGB CNN. Native256 versus upsampled 128 correlation ≈.971; no evidence to prioritize expensive high-resolution training yet. Actual stratified 10-class gallery `morphology_gallery.png` shows original, linear polar, log-polar and angular residual; all examples drawn from training-side eligible IDs.
## 8. Shared C4 representation and spatial information
Pinned SmallCNN blocks: 2×3×3 conv-BN-ReLU then 2×2 maxpool, widths 32,64,128,128. Final 8×8×128 feature map; theoretical receptive field after fourth pooling is 76×76 input pixels with stride16. GAP discards explicit location; nonlinear encoder can retain arrangement in channels but not guaranteed. Each C4 orientation uses shared weights; orbit mean gives invariant logits in eval, not layerwise equivariant maps. Probe final GAP vs four radial bins, quadrant bins, earlier-layer features, descriptor fusion; train embeddings in-sample from matched baseline, fold4 held out, screening association not causal proof.
## 9. Architecture and scientific motivation
Selected logpolar: preserve original 584,170-parameter encoder/head; extra grayscale log-polar branch conv channels 8→16→24, two maxpools, 4 radial regions ×24 channels, angular average, orbit mean, zero-initialized residual linear head. 589,906 parameters (+5,736, <1%). Cartesian control has identical parameters and widths, uses 32×64 grayscale resize and nonperiodic padding. Thus tested intervention is representation + boundary convention, not transform alone. Original schedule seed43, 80 epochs, AdamW .002, WD .0001, smoothing .1, warmup3 cosine, effective64 micro16 FP32; original D4 and ±8 cyclic translation. Branch transform computed on augmented input. No global augmentation change. Optional radial pooling family only if logpolar diagnostic fails and spatial probe qualifies.
## 10. Controlled results and 11. Compute / uncertainty / per-class evidence
Only completed metadata are summarized below. All new results use predetermined epoch80. Paired 2,000 bootstrap repeats seed20261126 stratified by fold and safety group, conditional on fitted models; not training-seed or selection-adjusted uncertainty.

### diagnostic_replay.json
- legacy_scalar: weighted F1 0.577526, CI [0.5516522721409393, 0.6024721679311981].
- geometry_only: weighted F1 0.504759, CI [0.48145111942315255, 0.5292866442048688].
- legacy_plus_geometry: weighted F1 0.615757, CI [0.5914161124749925, 0.6402542763453484].
- hp4: weighted F1 0.799273, CI [0.7785728420066653, 0.8199385682068278].
- historical_seed43: weighted F1 0.757594, CI [0.7359843847516838, 0.7791911565699601].
- hp4_legacy_scalar: weighted F1 0.791961, CI [0.7693989599577935, 0.8121022261360404].
- hp4_geometry_fusion: weighted F1 0.787814, CI [0.7647996740431809, 0.8084582388795729].
- cnn_legacy_scalar: weighted F1 0.709705, CI [0.685893063857409, 0.7333806785477365].
- cnn_geometry_fusion: weighted F1 0.711745, CI [0.6870949415584228, 0.7354785462050365].
- legacy_plus_geometry_minus_legacy_scalar: delta +0.038231, paired CI [0.019081993841991194, 0.05859027532915296].
- hp4_geometry_fusion_minus_hp4: delta -0.011458, paired CI [-0.024817411780960082, 0.0023943518920958367].
- hp4_geometry_fusion_minus_hp4_legacy_scalar: delta -0.004147, paired CI [-0.01489860273875426, 0.00726414791647719].
- cnn_geometry_fusion_minus_historical_seed43: delta -0.045850, paired CI [-0.06616758251808219, -0.02611535843089913].
- cnn_geometry_fusion_minus_cnn_legacy_scalar: delta +0.002040, paired CI [-0.014331049954085769, 0.017999460595932992].

## 12. Heterogeneous ensemble and calibration
Fixed 50% HP4 + 50% new CNN. Both new CNN arms use exactly the strict membership. Historical HP4 and historical X58 ensembles are restricted comparators, not strict retraining. Use only aligned development predictions. See machine-readable analyses for precision, recall, normalized confusion matrices, error agreement/correlation, group CIs and individual predictions.
## 13. Corruption-aware integration dependency
No Dell augmentation incorporated. The observed preliminary permutation result has promising synthetic stress gain but no independently confirmed strict-protocol eligibility/promotion. Dell Wave7 finite-D4 comparison gate did not promote its tested alternative. Do not assume this is the same experiment. No competition distribution statistics used.
## 14. Negative findings and decisions
Asymmetry alone is weak, physical pitch proxy rejected, high-resolution neural search deferred; geometry-only HGB below legacy HGB, fusion useful; no blanket deprojection; no teacher imitation or new seed search. Diagnostic gate passed: True.

## 15. Reproduction and provenance
From isolated X58 worktree with approved input files and the original pinned environment: `export PATH=/home/andre/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv`. Commands: `uv run --locked --no-sync python src/x58/wave4/audit.py`; `... diagnose.py`; `... qualify_geometry.py`; `... diagnostic_replay.py`; `... train_strict.py baseline 4`; `... probe_spatial.py`; `... qualify_models.py cuda baseline cart_control logpolar`; `... train_strict.py cart_control 4`; `... train_strict.py logpolar 4`; `... evaluate.py screening baseline cart_control logpolar`; `... stress.py baseline cart_control logpolar`; then conditional folds as defined in pipeline.sh. Use a fresh isolated output directory/worktree to reproduce; existing runs never overwritten. Configs, exact memberships, final checkpoints, histories and probabilities under runs/. Source and artifact checksums in transfer manifests.
Literature (original research, no external datasets):
- Dieleman, Willett & Dambre 2015, Rotation-invariant convolutional neural networks for galaxy morphology prediction — https://arxiv.org/abs/1503.07077 — shared rotations exploit image symmetry; orientation averaging is already established in X58
- Lotz, Primack & Madau 2004, A New Non-Parametric Approach to Galaxy Morphological Classification — https://arxiv.org/abs/astro-ph/0311352 — Gini/M20 and concentration/asymmetry are useful but quality/segmentation dependent; reuse existing descriptor code
- Esteves et al. 2018, Polar Transformer Networks — https://arxiv.org/abs/1709.01889 — polar sampling converts rotation to angular translation; test center error and circular padding before training

## 16. Recommendations and limitations
Only promote geometry on fixed practical and calibration/cost guards, capacity control and positive heterogeneous contribution. Strict baseline all folds independent of promotion. More expensive resolution, auxiliary supervision, deprojection, harmonic convolution, alternative teacher and augmentation integration are deferred absent evidence. Historical HP reference is not a fully strict retrained model. A single screening fold cannot establish generalization; report confirmation folds separately. AI assistance: GPT-6.2; Astra/Opus findings team-reported unless reproduced. No fold0 development evaluation, test inference, external data, upload, commits or pushes.

Current milestone diagnostics_verified. Incomplete training/analysis is explicitly pending until its final metadata and receipt exist.



### Wave 4 milestone — baseline

# X58 Wave 4 — Geometry-aware morphology

Milestone: baseline · generated 2026-11-26T19:02:23.150012+00:00.

## 1. Executive summary
The strict protocol keeps 2,104 clean rows / 2,097 conservative safety groups, with 278 historical clean development observations embargoed (130 locked-related). Geometry descriptors add +0.038231 weighted F1 to the legacy HGB in training-side rotating-fold diagnostics. The diagnostic gate passes; the selected neural intervention is a lightweight log-polar branch with a parameter-matched Cartesian branch control. Neither descriptor results nor transformation tests establish a neural or competition improvement.
## 2. Historical evidence
Shared C4 seed43 historical OOF 0.759982 vs seed42 0.736651; seed42+43 HP4 heterogeneous 0.811101. KD improved standalone fold4 by 0.014527 but decreased HP4 combination by 0.008435; no promotion. Historical resolution trials 192/256 were worse than 128 with seed42; do not rerun blindly. Team-supplied public scores .8274 and .8282 are recorded as context, never used to tune.
## 3. Data audit and strict protocol
Original Astra SHA256SUMS verified for 24 selected files. All four pilot memberships reconstructed independently; HP Wave5 strict membership independently hash-verified and identical. Strict fold sizes 515,531,533,525. 24 strong training-side links independently supported by >=3 native high-pass tiles (unmasked identity-only spot check, not a full independent census). Fold0 pixels not opened. Original clean, grey, blank, overlay labels unchanged. Astra estimates 2,982 clean source families, 14 potentially new nonblank source families outside clean, zero verified new labelled independent sources. No recovery/extra data.
Exact original manifest/split digests and current branch/revision in audit.json; strict manifest SHA256 918c88006814e67a772a391f253acd5955d401b88576d1f63755337099d0415a. Safety guard single-fold rule and removal of discordant clean pairs reproduce Astra; no fitting on embargoed families. Existing HP predictions restricted to strict IDs, but HP historically trained on extra embargoed observations; same fixed HP member in comparisons, not a strict retrained teacher.
## 4. Morphological error anatomy
| Model | Scope | Weighted F1 | Errors | 0↔7 | 6↔7 |
|---|---|---:|---:|---:|---:|
| hp4 | historical | 0.803721 | 461 | 70 | 79 |
| hp4 | strict_subset | 0.801719 | 411 | 64 | 68 |
| seed42 | historical | 0.736651 | 603 | 68 | 74 |
| seed42 | strict_subset | 0.733323 | 538 | 63 | 66 |
| seed43 | historical | 0.759982 | 545 | 67 | 66 |
| seed43 | strict_subset | 0.757632 | 485 | 62 | 55 |
| hp4_x58_42 | historical | 0.809445 | 443 | 73 | 71 |
| hp4_x58_42 | strict_subset | 0.805469 | 399 | 67 | 62 |
| hp4_x58_42_43 | historical | 0.811101 | 438 | 70 | 70 |
| hp4_x58_42_43 | strict_subset | 0.807353 | 394 | 64 | 61 |

The two confusions remain substantial on strict IDs. They are associated with overlapping morphology measurements; label ambiguity, low visibility, resolution and aggregation are plausible, not proven causal. No re-labelling. Historical OOF subset is not matched strict training.
## 5. Structural descriptor diagnostics
Folds 1–3 only, train on two and validate on third. HGB 150 iterations, LR .06, 31 leaves, L2=1, no early stopping, seed43. Reuse existing 36-ish scalar features (exclude HOG/PSD), add per-radius angular Fourier modes, radial moments, phase coherence and winding proxies; all features deterministic per image. Pair probes standardize on training rows only.
| Representation | Weighted F1 | Macro F1 | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| legacy_scalar | 0.577526 | 0.557334 | 1.292954 | 0.576816 | 0.164332 |
| geometry_only | 0.504759 | 0.458473 | 1.516912 | 0.653296 | 0.178353 |
| legacy_plus_geometry | 0.615757 | 0.581705 | 1.179782 | 0.524250 | 0.132379 |

| Pair probe | 0 vs 7 ROC AUC | 6 vs 7 ROC AUC |
|---|---:|---:|
| legacy_pitch | 0.602083 | 0.698667 |
| asymmetry | 0.640791 | 0.666302 |
| geometry | 0.728580 | 0.784218 |
| legacy_scalar | 0.685908 | 0.820181 |
| legacy_plus_geometry | 0.723899 | 0.788616 |

Asymmetry is highest on disturbed galaxies but overlaps loose spirals. Geometry package improves 0/7 pair discrimination over legacy scalars, but not 6/7. Ten-class HGB fusion improves on all three training-side folds; this supports complementary information rather than geometric replacement. Individual pitch proxy frequently saturates near the maximum (0 slope), so it is not accepted as physical pitch ground truth. Historical margin correlations are weak (absolute Spearman <.09).
## 6. Polar and log-polar analysis
r=a exp(bθ) implies log r=log a+bθ, pitch=arctan(|b|). For ideal m-arm pattern phase slope is m/b; estimate a proxy from maximum coherent angular phase score. Real inclination, bars, multiple nuclei and noise violate ideal assumptions. Log sampling 32×64, r=1.5…60 pixels at 128 resolution, angular circular padding. No deprojection; center estimated from smoothed positive noise-normalized intensity inside fixed central aperture, clipped to ±16. Original RGB branch preserves size, color and ellipticity.
| Ideal pitch | Resolution | Estimated pitch | Coherence |
|---:|---:|---:|---:|
| 10 | 128 | 9.8658 | 0.9847 |
| 10 | 256 | 9.8658 | 0.9936 |
| 20 | 128 | 19.9831 | 0.9998 |
| 20 | 256 | 19.9831 | 1.0000 |
| 35 | 128 | 33.6901 | 0.9947 |
| 35 | 256 | 33.6901 | 0.9951 |

## 7. Rotation, centering and corruption qualification
| Diagnostic | Median azimuthal residual correlation |
|---|---:|
| rotation_corr | 1.000000 |
| center_shift_corr | 0.780295 |
| fixed_center_corr | 0.609971 |
| native128_corr | 0.971510 |
| center_offset | 2.427471 |
| channel_permutation_corr | 1.000000 |
| gain_1_3_corr | 0.993362 |
| blur_sigma1_5_corr | 0.931187 |
| noise_sd5_corr | 0.997962 |
| native_high_vs_low | 0.971510 |
| native_high_vs_upsampled | 0.970806 |
| low_vs_upsampled | 0.998802 |
| rotation37_corr | 0.978176 |

Center displacement is the main identified vulnerability. Quarter-turn rotation gives angular cyclic shifts; arbitrary angles approximate this after interpolation. RGB channel reversal invariance is for grayscale structural map only, not the RGB CNN. Native256 versus upsampled 128 correlation ≈.971; no evidence to prioritize expensive high-resolution training yet. Actual stratified 10-class gallery `morphology_gallery.png` shows original, linear polar, log-polar and angular residual; all examples drawn from training-side eligible IDs.
## 8. Shared C4 representation and spatial information
Pinned SmallCNN blocks: 2×3×3 conv-BN-ReLU then 2×2 maxpool, widths 32,64,128,128. Final 8×8×128 feature map; theoretical receptive field after fourth pooling is 76×76 input pixels with stride16. GAP discards explicit location; nonlinear encoder can retain arrangement in channels but not guaranteed. Each C4 orientation uses shared weights; orbit mean gives invariant logits in eval, not layerwise equivariant maps. Probe final GAP vs four radial bins, quadrant bins, earlier-layer features, descriptor fusion; train embeddings in-sample from matched baseline, fold4 held out, screening association not causal proof.
## 9. Architecture and scientific motivation
Selected logpolar: preserve original 584,170-parameter encoder/head; extra grayscale log-polar branch conv channels 8→16→24, two maxpools, 4 radial regions ×24 channels, angular average, orbit mean, zero-initialized residual linear head. 589,906 parameters (+5,736, <1%). Cartesian control has identical parameters and widths, uses 32×64 grayscale resize and nonperiodic padding. Thus tested intervention is representation + boundary convention, not transform alone. Original schedule seed43, 80 epochs, AdamW .002, WD .0001, smoothing .1, warmup3 cosine, effective64 micro16 FP32; original D4 and ±8 cyclic translation. Branch transform computed on augmented input. No global augmentation change. Optional radial pooling family only if logpolar diagnostic fails and spatial probe qualifies.
## 10. Controlled results and 11. Compute / uncertainty / per-class evidence
Only completed metadata are summarized below. All new results use predetermined epoch80. Paired 2,000 bootstrap repeats seed20261126 stratified by fold and safety group, conditional on fitted models; not training-seed or selection-adjusted uncertainty.

- baseline_seed43_fold4: F1 0.739037, macro 0.712399, 584170 parameters, 1799.70s, allocated/reserved 1227.01/1522.00 MiB, updates 2000, exposures 126320, ordinary inference 283.79 img/s. Checkpoint `3f2a8c2448598afe9214dfe98b40acc6ada6085c21cf3983c2947256c1ef89cf`.

### diagnostic_replay.json
- legacy_scalar: weighted F1 0.577526, CI [0.5516522721409393, 0.6024721679311981].
- geometry_only: weighted F1 0.504759, CI [0.48145111942315255, 0.5292866442048688].
- legacy_plus_geometry: weighted F1 0.615757, CI [0.5914161124749925, 0.6402542763453484].
- hp4: weighted F1 0.799273, CI [0.7785728420066653, 0.8199385682068278].
- historical_seed43: weighted F1 0.757594, CI [0.7359843847516838, 0.7791911565699601].
- hp4_legacy_scalar: weighted F1 0.791961, CI [0.7693989599577935, 0.8121022261360404].
- hp4_geometry_fusion: weighted F1 0.787814, CI [0.7647996740431809, 0.8084582388795729].
- cnn_legacy_scalar: weighted F1 0.709705, CI [0.685893063857409, 0.7333806785477365].
- cnn_geometry_fusion: weighted F1 0.711745, CI [0.6870949415584228, 0.7354785462050365].
- legacy_plus_geometry_minus_legacy_scalar: delta +0.038231, paired CI [0.019081993841991194, 0.05859027532915296].
- hp4_geometry_fusion_minus_hp4: delta -0.011458, paired CI [-0.024817411780960082, 0.0023943518920958367].
- hp4_geometry_fusion_minus_hp4_legacy_scalar: delta -0.004147, paired CI [-0.01489860273875426, 0.00726414791647719].
- cnn_geometry_fusion_minus_historical_seed43: delta -0.045850, paired CI [-0.06616758251808219, -0.02611535843089913].
- cnn_geometry_fusion_minus_cnn_legacy_scalar: delta +0.002040, paired CI [-0.014331049954085769, 0.017999460595932992].

### spatial_probe.json
- stage2_gap: weighted F1 0.490316, pair AUC {'0_7': 0.7278745644599303, '6_7': 0.799869337979094}, HP4 blend 0.806904.
- stage3_gap: weighted F1 0.713340, pair AUC {'0_7': 0.8170731707317073, '6_7': 0.9372822299651569}, HP4 blend 0.822451.
- final_gap: weighted F1 0.727654, pair AUC {'0_7': 0.8543554006968641, '6_7': 0.9388066202090593}, HP4 blend 0.802228.
- final_radial: weighted F1 0.716263, pair AUC {'0_7': 0.8351916376306621, '6_7': 0.9133275261324043}, HP4 blend 0.773756.
- final_quadrant: weighted F1 0.714664, pair AUC {'0_7': 0.8156794425087108, '6_7': 0.9213850174216027}, HP4 blend 0.781893.
- gap_plus_legacy: weighted F1 0.739827, pair AUC {'0_7': 0.8881533101045296, '6_7': 0.92051393728223}, HP4 blend 0.801557.
- gap_plus_geometry: weighted F1 0.728723, pair AUC {'0_7': 0.8285714285714287, '6_7': 0.934233449477352}, HP4 blend 0.794807.
- gap_plus_stage2: weighted F1 0.721668, pair AUC {'0_7': 0.8554006968641116, '6_7': 0.9370644599303135}, HP4 blend 0.802066.

### baseline: 525 rows / 525 safety groups
| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE | 0↔7 | 6↔7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hp4 | 0.807461 | 0.793760 | 0.811429 | 0.791331 | 0.298615 | 0.112205 | 19 | 12 |
| historical_hp4_x58_42 | 0.813560 | 0.805748 | 0.820952 | 0.562805 | 0.272894 | 0.045508 | 20 | 9 |
| historical_hp4_x58_42_43 | 0.817116 | 0.808881 | 0.824762 | 0.563101 | 0.270947 | 0.055248 | 19 | 9 |
| baseline | 0.739037 | 0.712399 | 0.746667 | 0.745711 | 0.351058 | 0.060948 | 16 | 11 |
| hp4_baseline | 0.812296 | 0.797338 | 0.819048 | 0.566009 | 0.270844 | 0.053142 | 19 | 10 |

| Pair | Δ weighted F1 | Paired CI | Rescues | Harms |
|---|---:|---|---:|---:|
| hp4_baseline_minus_hp4 | +0.004835 | [-0.007260314857531464, 0.016699908587757762] | 8 | 4 |

Per-class F1, official order:
| Class | hp4 | historical_hp4_x58_42 | historical_hp4_x58_42_43 | baseline | hp4_baseline |
|---|---:|---:|---:|---:|---:|
| 0 disturbed | 0.3279 | 0.3273 | 0.3333 | 0.3137 | 0.3214 |
| 1 pair | 0.8085 | 0.8043 | 0.8298 | 0.7447 | 0.8085 |
| 2 round smooth | 0.8957 | 0.8916 | 0.8970 | 0.8743 | 0.8848 |
| 3 round-ish smooth | 0.9268 | 0.9355 | 0.9355 | 0.8960 | 0.9268 |
| 4 cigar | 0.8571 | 0.9333 | 0.9333 | 0.6250 | 0.8571 |
| 5 barred spiral | 0.8350 | 0.8302 | 0.8302 | 0.6731 | 0.8462 |
| 6 tight spiral | 0.8073 | 0.8148 | 0.8257 | 0.7706 | 0.8148 |
| 7 loose spiral | 0.7374 | 0.7486 | 0.7528 | 0.6452 | 0.7624 |
| 8 edge-on thin | 0.8605 | 0.8736 | 0.8605 | 0.8095 | 0.8605 |
| 9 edge-on bulge | 0.8814 | 0.8983 | 0.8908 | 0.7719 | 0.8908 |
- all: hp4=0.807461, historical_hp4_x58_42=0.813560, historical_hp4_x58_42_43=0.817116, baseline=0.739037, hp4_baseline=0.812296
- screening_4: hp4=0.807461, historical_hp4_x58_42=0.813560, historical_hp4_x58_42_43=0.817116, baseline=0.739037, hp4_baseline=0.812296

## 12. Heterogeneous ensemble and calibration
Fixed 50% HP4 + 50% new CNN. Both new CNN arms use exactly the strict membership. Historical HP4 and historical X58 ensembles are restricted comparators, not strict retraining. Use only aligned development predictions. See machine-readable analyses for precision, recall, normalized confusion matrices, error agreement/correlation, group CIs and individual predictions.
## 13. Corruption-aware integration dependency
No Dell augmentation incorporated. The observed preliminary permutation result has promising synthetic stress gain but no independently confirmed strict-protocol eligibility/promotion. Dell Wave7 finite-D4 comparison gate did not promote its tested alternative. Do not assume this is the same experiment. No competition distribution statistics used.
## 14. Negative findings and decisions
Asymmetry alone is weak, physical pitch proxy rejected, high-resolution neural search deferred; geometry-only HGB below legacy HGB, fusion useful; no blanket deprojection; no teacher imitation or new seed search. Diagnostic gate passed: True.

## 15. Reproduction and provenance
From isolated X58 worktree with approved input files and the original pinned environment: `export PATH=/home/andre/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv`. Commands: `uv run --locked --no-sync python src/x58/wave4/audit.py`; `... diagnose.py`; `... qualify_geometry.py`; `... diagnostic_replay.py`; `... train_strict.py baseline 4`; `... probe_spatial.py`; `... qualify_models.py cuda baseline cart_control logpolar`; `... train_strict.py cart_control 4`; `... train_strict.py logpolar 4`; `... evaluate.py screening baseline cart_control logpolar`; `... stress.py baseline cart_control logpolar`; then conditional folds as defined in pipeline.sh. Use a fresh isolated output directory/worktree to reproduce; existing runs never overwritten. Configs, exact memberships, final checkpoints, histories and probabilities under runs/. Source and artifact checksums in transfer manifests.
Literature (original research, no external datasets):
- Dieleman, Willett & Dambre 2015, Rotation-invariant convolutional neural networks for galaxy morphology prediction — https://arxiv.org/abs/1503.07077 — shared rotations exploit image symmetry; orientation averaging is already established in X58
- Lotz, Primack & Madau 2004, A New Non-Parametric Approach to Galaxy Morphological Classification — https://arxiv.org/abs/astro-ph/0311352 — Gini/M20 and concentration/asymmetry are useful but quality/segmentation dependent; reuse existing descriptor code
- Esteves et al. 2018, Polar Transformer Networks — https://arxiv.org/abs/1709.01889 — polar sampling converts rotation to angular translation; test center error and circular padding before training

## 16. Recommendations and limitations
Only promote geometry on fixed practical and calibration/cost guards, capacity control and positive heterogeneous contribution. Strict baseline all folds independent of promotion. More expensive resolution, auxiliary supervision, deprojection, harmonic convolution, alternative teacher and augmentation integration are deferred absent evidence. Historical HP reference is not a fully strict retrained model. A single screening fold cannot establish generalization; report confirmation folds separately. AI assistance: GPT-6.2; Astra/Opus findings team-reported unless reproduced. No fold0 development evaluation, test inference, external data, upload, commits or pushes.

Current milestone baseline. Incomplete training/analysis is explicitly pending until its final metadata and receipt exist.



### Wave 4 milestone — screening

# X58 Wave 4 — Geometry-aware morphology

Milestone: screening · generated 2026-11-26T20:06:47.416497+00:00.

## 1. Executive summary
The strict protocol keeps 2,104 clean rows / 2,097 conservative safety groups, with 278 historical clean development observations embargoed (130 locked-related). Geometry descriptors add +0.038231 weighted F1 to the legacy HGB in training-side rotating-fold diagnostics. The diagnostic gate passes; the selected neural intervention is a lightweight log-polar branch with a parameter-matched Cartesian branch control. Neither descriptor results nor transformation tests establish a neural or competition improvement.
## 2. Historical evidence
Shared C4 seed43 historical OOF 0.759982 vs seed42 0.736651; seed42+43 HP4 heterogeneous 0.811101. KD improved standalone fold4 by 0.014527 but decreased HP4 combination by 0.008435; no promotion. Historical resolution trials 192/256 were worse than 128 with seed42; do not rerun blindly. Team-supplied public scores .8274 and .8282 are recorded as context, never used to tune.
## 3. Data audit and strict protocol
Original Astra SHA256SUMS verified for 24 selected files. All four pilot memberships reconstructed independently; HP Wave5 strict membership independently hash-verified and identical. Strict fold sizes 515,531,533,525. 24 strong training-side links independently supported by >=3 native high-pass tiles (unmasked identity-only spot check, not a full independent census). Fold0 pixels not opened. Original clean, grey, blank, overlay labels unchanged. Astra estimates 2,982 clean source families, 14 potentially new nonblank source families outside clean, zero verified new labelled independent sources. No recovery/extra data.
Exact original manifest/split digests and current branch/revision in audit.json; strict manifest SHA256 918c88006814e67a772a391f253acd5955d401b88576d1f63755337099d0415a. Safety guard single-fold rule and removal of discordant clean pairs reproduce Astra; no fitting on embargoed families. Existing HP predictions restricted to strict IDs, but HP historically trained on extra embargoed observations; same fixed HP member in comparisons, not a strict retrained teacher.
## 4. Morphological error anatomy
| Model | Scope | Weighted F1 | Errors | 0↔7 | 6↔7 |
|---|---|---:|---:|---:|---:|
| hp4 | historical | 0.803721 | 461 | 70 | 79 |
| hp4 | strict_subset | 0.801719 | 411 | 64 | 68 |
| seed42 | historical | 0.736651 | 603 | 68 | 74 |
| seed42 | strict_subset | 0.733323 | 538 | 63 | 66 |
| seed43 | historical | 0.759982 | 545 | 67 | 66 |
| seed43 | strict_subset | 0.757632 | 485 | 62 | 55 |
| hp4_x58_42 | historical | 0.809445 | 443 | 73 | 71 |
| hp4_x58_42 | strict_subset | 0.805469 | 399 | 67 | 62 |
| hp4_x58_42_43 | historical | 0.811101 | 438 | 70 | 70 |
| hp4_x58_42_43 | strict_subset | 0.807353 | 394 | 64 | 61 |

The two confusions remain substantial on strict IDs. They are associated with overlapping morphology measurements; label ambiguity, low visibility, resolution and aggregation are plausible, not proven causal. No re-labelling. Historical OOF subset is not matched strict training.
## 5. Structural descriptor diagnostics
Folds 1–3 only, train on two and validate on third. HGB 150 iterations, LR .06, 31 leaves, L2=1, no early stopping, seed43. Reuse existing 36-ish scalar features (exclude HOG/PSD), add per-radius angular Fourier modes, radial moments, phase coherence and winding proxies; all features deterministic per image. Pair probes standardize on training rows only.
| Representation | Weighted F1 | Macro F1 | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| legacy_scalar | 0.577526 | 0.557334 | 1.292954 | 0.576816 | 0.164332 |
| geometry_only | 0.504759 | 0.458473 | 1.516912 | 0.653296 | 0.178353 |
| legacy_plus_geometry | 0.615757 | 0.581705 | 1.179782 | 0.524250 | 0.132379 |

| Pair probe | 0 vs 7 ROC AUC | 6 vs 7 ROC AUC |
|---|---:|---:|
| legacy_pitch | 0.602083 | 0.698667 |
| asymmetry | 0.640791 | 0.666302 |
| geometry | 0.728580 | 0.784218 |
| legacy_scalar | 0.685908 | 0.820181 |
| legacy_plus_geometry | 0.723899 | 0.788616 |

Asymmetry is highest on disturbed galaxies but overlaps loose spirals. Geometry package improves 0/7 pair discrimination over legacy scalars, but not 6/7. Ten-class HGB fusion improves on all three training-side folds; this supports complementary information rather than geometric replacement. Individual pitch proxy frequently saturates near the maximum (0 slope), so it is not accepted as physical pitch ground truth. Historical margin correlations are weak (absolute Spearman <.09).
## 6. Polar and log-polar analysis
r=a exp(bθ) implies log r=log a+bθ, pitch=arctan(|b|). For ideal m-arm pattern phase slope is m/b; estimate a proxy from maximum coherent angular phase score. Real inclination, bars, multiple nuclei and noise violate ideal assumptions. Log sampling 32×64, r=1.5…60 pixels at 128 resolution, angular circular padding. No deprojection; center estimated from smoothed positive noise-normalized intensity inside fixed central aperture, clipped to ±16. Original RGB branch preserves size, color and ellipticity.
| Ideal pitch | Resolution | Estimated pitch | Coherence |
|---:|---:|---:|---:|
| 10 | 128 | 9.8658 | 0.9847 |
| 10 | 256 | 9.8658 | 0.9936 |
| 20 | 128 | 19.9831 | 0.9998 |
| 20 | 256 | 19.9831 | 1.0000 |
| 35 | 128 | 33.6901 | 0.9947 |
| 35 | 256 | 33.6901 | 0.9951 |

## 7. Rotation, centering and corruption qualification
| Diagnostic | Median azimuthal residual correlation |
|---|---:|
| rotation_corr | 1.000000 |
| center_shift_corr | 0.780295 |
| fixed_center_corr | 0.609971 |
| native128_corr | 0.971510 |
| center_offset | 2.427471 |
| channel_permutation_corr | 1.000000 |
| gain_1_3_corr | 0.993362 |
| blur_sigma1_5_corr | 0.931187 |
| noise_sd5_corr | 0.997962 |
| native_high_vs_low | 0.971510 |
| native_high_vs_upsampled | 0.970806 |
| low_vs_upsampled | 0.998802 |
| rotation37_corr | 0.978176 |

Center displacement is the main identified vulnerability. Quarter-turn rotation gives angular cyclic shifts; arbitrary angles approximate this after interpolation. RGB channel reversal invariance is for grayscale structural map only, not the RGB CNN. Native256 versus upsampled 128 correlation ≈.971; no evidence to prioritize expensive high-resolution training yet. Actual stratified 10-class gallery `morphology_gallery.png` shows original, linear polar, log-polar and angular residual; all examples drawn from training-side eligible IDs.
## 8. Shared C4 representation and spatial information
Pinned SmallCNN blocks: 2×3×3 conv-BN-ReLU then 2×2 maxpool, widths 32,64,128,128. Final 8×8×128 feature map; theoretical receptive field after fourth pooling is 76×76 input pixels with stride16. GAP discards explicit location; nonlinear encoder can retain arrangement in channels but not guaranteed. Each C4 orientation uses shared weights; orbit mean gives invariant logits in eval, not layerwise equivariant maps. Probe final GAP vs four radial bins, quadrant bins, earlier-layer features, descriptor fusion; train embeddings in-sample from matched baseline, fold4 held out, screening association not causal proof.
## 9. Architecture and scientific motivation
Selected logpolar: preserve original 584,170-parameter encoder/head; extra grayscale log-polar branch conv channels 8→16→24, two maxpools, 4 radial regions ×24 channels, angular average, orbit mean, zero-initialized residual linear head. 589,906 parameters (+5,736, <1%). Cartesian control has identical parameters and widths, uses 32×64 grayscale resize and nonperiodic padding. Thus tested intervention is representation + boundary convention, not transform alone. Original schedule seed43, 80 epochs, AdamW .002, WD .0001, smoothing .1, warmup3 cosine, effective64 micro16 FP32; original D4 and ±8 cyclic translation. Branch transform computed on augmented input. No global augmentation change. Optional radial pooling family only if logpolar diagnostic fails and spatial probe qualifies.
## 10. Controlled results and 11. Compute / uncertainty / per-class evidence
Only completed metadata are summarized below. All new results use predetermined epoch80. Paired 2,000 bootstrap repeats seed20261126 stratified by fold and safety group, conditional on fitted models; not training-seed or selection-adjusted uncertainty.

- baseline_seed43_fold4: F1 0.739037, macro 0.712399, 584170 parameters, 1799.70s, allocated/reserved 1227.01/1522.00 MiB, updates 2000, exposures 126320, ordinary inference 283.79 img/s. Checkpoint `3f2a8c2448598afe9214dfe98b40acc6ada6085c21cf3983c2947256c1ef89cf`.

- cart_control_seed43_fold4: F1 0.732719, macro 0.710409, 589906 parameters, 1839.71s, allocated/reserved 1227.11/1514.00 MiB, updates 2000, exposures 126320, ordinary inference 277.18 img/s. Checkpoint `1771e663ce7904562820d59d38b98d765dfca6b3fb2acb5e84879df1bea6d451`.

- logpolar_seed43_fold4: F1 0.603532, macro 0.568053, 589906 parameters, 1871.82s, allocated/reserved 1227.11/1514.00 MiB, updates 2000, exposures 126320, ordinary inference 269.74 img/s. Checkpoint `d31c22c270bfca7bf8311f8bac3502fd02fb79c10d0a9715f57d8d8c8eddf4d5`.

### diagnostic_replay.json
- legacy_scalar: weighted F1 0.577526, CI [0.5516522721409393, 0.6024721679311981].
- geometry_only: weighted F1 0.504759, CI [0.48145111942315255, 0.5292866442048688].
- legacy_plus_geometry: weighted F1 0.615757, CI [0.5914161124749925, 0.6402542763453484].
- hp4: weighted F1 0.799273, CI [0.7785728420066653, 0.8199385682068278].
- historical_seed43: weighted F1 0.757594, CI [0.7359843847516838, 0.7791911565699601].
- hp4_legacy_scalar: weighted F1 0.791961, CI [0.7693989599577935, 0.8121022261360404].
- hp4_geometry_fusion: weighted F1 0.787814, CI [0.7647996740431809, 0.8084582388795729].
- cnn_legacy_scalar: weighted F1 0.709705, CI [0.685893063857409, 0.7333806785477365].
- cnn_geometry_fusion: weighted F1 0.711745, CI [0.6870949415584228, 0.7354785462050365].
- legacy_plus_geometry_minus_legacy_scalar: delta +0.038231, paired CI [0.019081993841991194, 0.05859027532915296].
- hp4_geometry_fusion_minus_hp4: delta -0.011458, paired CI [-0.024817411780960082, 0.0023943518920958367].
- hp4_geometry_fusion_minus_hp4_legacy_scalar: delta -0.004147, paired CI [-0.01489860273875426, 0.00726414791647719].
- cnn_geometry_fusion_minus_historical_seed43: delta -0.045850, paired CI [-0.06616758251808219, -0.02611535843089913].
- cnn_geometry_fusion_minus_cnn_legacy_scalar: delta +0.002040, paired CI [-0.014331049954085769, 0.017999460595932992].

### spatial_probe.json
- stage2_gap: weighted F1 0.490316, pair AUC {'0_7': 0.7278745644599303, '6_7': 0.799869337979094}, HP4 blend 0.806904.
- stage3_gap: weighted F1 0.713340, pair AUC {'0_7': 0.8170731707317073, '6_7': 0.9372822299651569}, HP4 blend 0.822451.
- final_gap: weighted F1 0.727654, pair AUC {'0_7': 0.8543554006968641, '6_7': 0.9388066202090593}, HP4 blend 0.802228.
- final_radial: weighted F1 0.716263, pair AUC {'0_7': 0.8351916376306621, '6_7': 0.9133275261324043}, HP4 blend 0.773756.
- final_quadrant: weighted F1 0.714664, pair AUC {'0_7': 0.8156794425087108, '6_7': 0.9213850174216027}, HP4 blend 0.781893.
- gap_plus_legacy: weighted F1 0.739827, pair AUC {'0_7': 0.8881533101045296, '6_7': 0.92051393728223}, HP4 blend 0.801557.
- gap_plus_geometry: weighted F1 0.728723, pair AUC {'0_7': 0.8285714285714287, '6_7': 0.934233449477352}, HP4 blend 0.794807.
- gap_plus_stage2: weighted F1 0.721668, pair AUC {'0_7': 0.8554006968641116, '6_7': 0.9370644599303135}, HP4 blend 0.802066.

### cuda_model_qualification.json
```json
{
  "status": "PASS",
  "arms": {
    "baseline": {
      "parameters": 584170,
      "conv_linear_macs_per_image": 2774533376,
      "post_update_rotation_max_abs": 1.4901161193847656e-08,
      "realistic_64_sample_optimizer_step_s": 1.117270913993707,
      "peak_allocated_mib": 1220.79443359375,
      "peak_reserved_mib": 1390.0,
      "finite_gradients": true,
      "nonzero_structural_head": false
    },
    "cart_control": {
      "parameters": 589906,
      "conv_linear_macs_per_image": 2779252928,
      "post_update_rotation_max_abs": 1.4901161193847656e-08,
      "realistic_64_sample_optimizer_step_s": 0.8376176439924166,
      "peak_allocated_mib": 1220.8486328125,
      "peak_reserved_mib": 1396.0,
      "finite_gradients": true,
      "nonzero_structural_head": true
    },
    "logpolar": {
      "parameters": 589906,
      "conv_linear_macs_per_image": 2779252928,
      "post_update_rotation_max_abs": 1.4901161193847656e-08,
      "realistic_64_sample_optimizer_step_s": 0.851885678988765,
      "peak_allocated_mib": 1220.8564453125,
      "peak_reserved_mib": 1396.0,
      "finite_gradients": true,
      "nonzero_structural_head": true
    }
  },
  "scope": "Conv/linear MAC estimates exclude BN, pool, grid construction and sampling; measured step includes optimizer."
}
```

### stress_results.json
- baseline: rotation90=0.73904, rotation180=0.73904, rotation270=0.73904, rotation37=0.66420, shift2=0.72908, BGR=0.53814, blur_sigma1_5=0.35411, noise_sd5=0.73793
- cart_control: rotation90=0.73272, rotation180=0.73272, rotation270=0.73272, rotation37=0.56160, shift2=0.73422, BGR=0.53857, blur_sigma1_5=0.33905, noise_sd5=0.72169
- logpolar: rotation90=0.60353, rotation180=0.60353, rotation270=0.60353, rotation37=0.57198, shift2=0.60312, BGR=0.41442, blur_sigma1_5=0.28000, noise_sd5=0.59845

### baseline: 525 rows / 525 safety groups
| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE | 0↔7 | 6↔7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hp4 | 0.807461 | 0.793760 | 0.811429 | 0.791331 | 0.298615 | 0.112205 | 19 | 12 |
| historical_hp4_x58_42 | 0.813560 | 0.805748 | 0.820952 | 0.562805 | 0.272894 | 0.045508 | 20 | 9 |
| historical_hp4_x58_42_43 | 0.817116 | 0.808881 | 0.824762 | 0.563101 | 0.270947 | 0.055248 | 19 | 9 |
| baseline | 0.739037 | 0.712399 | 0.746667 | 0.745711 | 0.351058 | 0.060948 | 16 | 11 |
| hp4_baseline | 0.812296 | 0.797338 | 0.819048 | 0.566009 | 0.270844 | 0.053142 | 19 | 10 |

| Pair | Δ weighted F1 | Paired CI | Rescues | Harms |
|---|---:|---|---:|---:|
| hp4_baseline_minus_hp4 | +0.004835 | [-0.007260314857531464, 0.016699908587757762] | 8 | 4 |

Per-class F1, official order:
| Class | hp4 | historical_hp4_x58_42 | historical_hp4_x58_42_43 | baseline | hp4_baseline |
|---|---:|---:|---:|---:|---:|
| 0 disturbed | 0.3279 | 0.3273 | 0.3333 | 0.3137 | 0.3214 |
| 1 pair | 0.8085 | 0.8043 | 0.8298 | 0.7447 | 0.8085 |
| 2 round smooth | 0.8957 | 0.8916 | 0.8970 | 0.8743 | 0.8848 |
| 3 round-ish smooth | 0.9268 | 0.9355 | 0.9355 | 0.8960 | 0.9268 |
| 4 cigar | 0.8571 | 0.9333 | 0.9333 | 0.6250 | 0.8571 |
| 5 barred spiral | 0.8350 | 0.8302 | 0.8302 | 0.6731 | 0.8462 |
| 6 tight spiral | 0.8073 | 0.8148 | 0.8257 | 0.7706 | 0.8148 |
| 7 loose spiral | 0.7374 | 0.7486 | 0.7528 | 0.6452 | 0.7624 |
| 8 edge-on thin | 0.8605 | 0.8736 | 0.8605 | 0.8095 | 0.8605 |
| 9 edge-on bulge | 0.8814 | 0.8983 | 0.8908 | 0.7719 | 0.8908 |
- all: hp4=0.807461, historical_hp4_x58_42=0.813560, historical_hp4_x58_42_43=0.817116, baseline=0.739037, hp4_baseline=0.812296
- screening_4: hp4=0.807461, historical_hp4_x58_42=0.813560, historical_hp4_x58_42_43=0.817116, baseline=0.739037, hp4_baseline=0.812296

### screening: 525 rows / 525 safety groups
| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE | 0↔7 | 6↔7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hp4 | 0.807461 | 0.793760 | 0.811429 | 0.791331 | 0.298615 | 0.112205 | 19 | 12 |
| historical_hp4_x58_42 | 0.813560 | 0.805748 | 0.820952 | 0.562805 | 0.272894 | 0.045508 | 20 | 9 |
| historical_hp4_x58_42_43 | 0.817116 | 0.808881 | 0.824762 | 0.563101 | 0.270947 | 0.055248 | 19 | 9 |
| baseline | 0.739037 | 0.712399 | 0.746667 | 0.745711 | 0.351058 | 0.060948 | 16 | 11 |
| hp4_baseline | 0.812296 | 0.797338 | 0.819048 | 0.566009 | 0.270844 | 0.053142 | 19 | 10 |
| cart_control | 0.732719 | 0.710409 | 0.740952 | 0.780610 | 0.366914 | 0.055351 | 12 | 13 |
| hp4_cart_control | 0.801507 | 0.786781 | 0.809524 | 0.579116 | 0.275375 | 0.048511 | 19 | 11 |
| logpolar | 0.603532 | 0.568053 | 0.617143 | 1.090413 | 0.514913 | 0.080131 | 17 | 17 |
| hp4_logpolar | 0.809378 | 0.796737 | 0.815238 | 0.686421 | 0.311289 | 0.129244 | 18 | 12 |

| Pair | Δ weighted F1 | Paired CI | Rescues | Harms |
|---|---:|---|---:|---:|
| hp4_baseline_minus_hp4 | +0.004835 | [-0.007260314857531464, 0.016699908587757762] | 8 | 4 |
| hp4_cart_control_minus_hp4 | -0.005954 | [-0.020985451922637077, 0.008502315136730833] | 8 | 9 |
| hp4_logpolar_minus_hp4 | +0.001917 | [-0.01097580051563515, 0.014452503321885567] | 7 | 5 |
| cart_control_minus_baseline | -0.006318 | [-0.031353223925916766, 0.016818715720140723] | 17 | 20 |
| hp4_cart_control_minus_hp4_baseline | -0.010790 | [-0.020844885521868722, -0.002204316160073282] | 0 | 5 |
| hp4_cart_control_minus_historical_hp4_x58_42_43 | -0.015609 | [-0.02831765552655718, -0.004978442903380364] | 1 | 9 |
| logpolar_minus_baseline | -0.135505 | [-0.17360971129375977, -0.0972223638668982] | 24 | 92 |
| hp4_logpolar_minus_hp4_baseline | -0.002918 | [-0.014907809019658358, 0.009331108913746786] | 4 | 6 |
| hp4_logpolar_minus_historical_hp4_x58_42_43 | -0.007738 | [-0.022851760512077733, 0.007747490092113405] | 6 | 11 |
| logpolar_minus_cart_control | -0.129187 | [-0.1702053107048948, -0.08900765439481852] | 29 | 94 |
| hp4_logpolar_minus_hp4_cart_control | +0.007872 | [-0.005536537936564928, 0.022817680937288316] | 8 | 5 |

Per-class F1, official order:
| Class | hp4 | historical_hp4_x58_42 | historical_hp4_x58_42_43 | baseline | hp4_baseline | cart_control | hp4_cart_control | logpolar | hp4_logpolar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 disturbed | 0.3279 | 0.3273 | 0.3333 | 0.3137 | 0.3214 | 0.3462 | 0.2909 | 0.2128 | 0.3509 |
| 1 pair | 0.8085 | 0.8043 | 0.8298 | 0.7447 | 0.8085 | 0.7368 | 0.7957 | 0.5843 | 0.8085 |
| 2 round smooth | 0.8957 | 0.8916 | 0.8970 | 0.8743 | 0.8848 | 0.8571 | 0.8795 | 0.7166 | 0.8848 |
| 3 round-ish smooth | 0.9268 | 0.9355 | 0.9355 | 0.8960 | 0.9268 | 0.9048 | 0.9194 | 0.6929 | 0.9268 |
| 4 cigar | 0.8571 | 0.9333 | 0.9333 | 0.6250 | 0.8571 | 0.6667 | 0.8571 | 0.3333 | 0.8571 |
| 5 barred spiral | 0.8350 | 0.8302 | 0.8302 | 0.6731 | 0.8462 | 0.6792 | 0.8381 | 0.4902 | 0.8462 |
| 6 tight spiral | 0.8073 | 0.8148 | 0.8257 | 0.7706 | 0.8148 | 0.7027 | 0.8000 | 0.6226 | 0.7818 |
| 7 loose spiral | 0.7374 | 0.7486 | 0.7528 | 0.6452 | 0.7624 | 0.6591 | 0.7458 | 0.5085 | 0.7416 |
| 8 edge-on thin | 0.8605 | 0.8736 | 0.8605 | 0.8095 | 0.8605 | 0.7727 | 0.8506 | 0.7835 | 0.8636 |
| 9 edge-on bulge | 0.8814 | 0.8983 | 0.8908 | 0.7719 | 0.8908 | 0.7788 | 0.8908 | 0.7358 | 0.9060 |
- all: hp4=0.807461, historical_hp4_x58_42=0.813560, historical_hp4_x58_42_43=0.817116, baseline=0.739037, hp4_baseline=0.812296, cart_control=0.732719, hp4_cart_control=0.801507, logpolar=0.603532, hp4_logpolar=0.809378
- screening_4: hp4=0.807461, historical_hp4_x58_42=0.813560, historical_hp4_x58_42_43=0.817116, baseline=0.739037, hp4_baseline=0.812296, cart_control=0.732719, hp4_cart_control=0.801507, logpolar=0.603532, hp4_logpolar=0.809378

## 12. Heterogeneous ensemble and calibration
Fixed 50% HP4 + 50% new CNN. Both new CNN arms use exactly the strict membership. Historical HP4 and historical X58 ensembles are restricted comparators, not strict retraining. Use only aligned development predictions. See machine-readable analyses for precision, recall, normalized confusion matrices, error agreement/correlation, group CIs and individual predictions.
## 13. Corruption-aware integration dependency
No Dell augmentation incorporated. The observed preliminary permutation result has promising synthetic stress gain but no independently confirmed strict-protocol eligibility/promotion. Dell Wave7 finite-D4 comparison gate did not promote its tested alternative. Do not assume this is the same experiment. No competition distribution statistics used.
## 14. Negative findings and decisions
Asymmetry alone is weak, physical pitch proxy rejected, high-resolution neural search deferred; geometry-only HGB below legacy HGB, fusion useful; no blanket deprojection; no teacher imitation or new seed search. Diagnostic gate passed: True.

### screen_gate.json
```json
{
  "promote": false,
  "candidate": "logpolar",
  "control": "cart_control",
  "checks": {
    "practical_gain": false,
    "positive_ensemble": false,
    "macro": false,
    "ensemble_macro": true,
    "unrelated_classes": false,
    "calibration": false,
    "runtime": true,
    "capacity": true
  },
  "standalone_delta": -0.13550541549252826,
  "heterogeneous_delta": -0.0029182133733535176,
  "macro_delta": -0.14434656325707917,
  "heterogeneous_macro_delta": -0.0006008066142211277,
  "capacity_delta": -0.12918746128156977,
  "capacity_heterogeneous_delta": 0.007871536062446283,
  "other_class_deltas": {
    "1": -0.16041118814248145,
    "2": -0.15767395689903618,
    "3": -0.20308661417322837,
    "5": -0.1828808446455506,
    "8": -0.026018654884634285,
    "9": -0.03608076795762993
  },
  "runtime_ratio": 1.0400709245160022,
  "nll_delta": 0.3447027077690181,
  "ece_delta": 0.019183344152380925,
  "paired_ci95": [
    -0.17360971129375977,
    -0.0972223638668982
  ],
  "heterogeneous_ci95": [
    -0.014907809019658358,
    0.009331108913746786
  ]
}
```

## 15. Reproduction and provenance
From isolated X58 worktree with approved input files and the original pinned environment: `export PATH=/home/andre/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv`. Commands: `uv run --locked --no-sync python src/x58/wave4/audit.py`; `... diagnose.py`; `... qualify_geometry.py`; `... diagnostic_replay.py`; `... train_strict.py baseline 4`; `... probe_spatial.py`; `... qualify_models.py cuda baseline cart_control logpolar`; `... train_strict.py cart_control 4`; `... train_strict.py logpolar 4`; `... evaluate.py screening baseline cart_control logpolar`; `... stress.py baseline cart_control logpolar`; then conditional folds as defined in pipeline.sh. Use a fresh isolated output directory/worktree to reproduce; existing runs never overwritten. Configs, exact memberships, final checkpoints, histories and probabilities under runs/. Source and artifact checksums in transfer manifests.
Literature (original research, no external datasets):
- Dieleman, Willett & Dambre 2015, Rotation-invariant convolutional neural networks for galaxy morphology prediction — https://arxiv.org/abs/1503.07077 — shared rotations exploit image symmetry; orientation averaging is already established in X58
- Lotz, Primack & Madau 2004, A New Non-Parametric Approach to Galaxy Morphological Classification — https://arxiv.org/abs/astro-ph/0311352 — Gini/M20 and concentration/asymmetry are useful but quality/segmentation dependent; reuse existing descriptor code
- Esteves et al. 2018, Polar Transformer Networks — https://arxiv.org/abs/1709.01889 — polar sampling converts rotation to angular translation; test center error and circular padding before training

## 16. Recommendations and limitations
Only promote geometry on fixed practical and calibration/cost guards, capacity control and positive heterogeneous contribution. Strict baseline all folds independent of promotion. More expensive resolution, auxiliary supervision, deprojection, harmonic convolution, alternative teacher and augmentation integration are deferred absent evidence. Historical HP reference is not a fully strict retrained model. A single screening fold cannot establish generalization; report confirmation folds separately. AI assistance: GPT-6.2; Astra/Opus findings team-reported unless reproduced. No fold0 development evaluation, test inference, external data, upload, commits or pushes.

Current milestone screening. Incomplete training/analysis is explicitly pending until its final metadata and receipt exist.



### Wave 4 milestone — final

# X58 Wave 4 — Geometry-aware morphology

Milestone: final · generated 2026-11-26T21:38:00.989938+00:00.

## 1. Executive summary
The strict protocol keeps 2,104 clean rows / 2,097 conservative safety groups, with 278 historical clean development observations embargoed (130 locked-related). Geometry descriptors add +0.038231 weighted F1 to the legacy HGB in training-side rotating-fold diagnostics. The diagnostic gate passes; the selected neural intervention is a lightweight log-polar branch with a parameter-matched Cartesian branch control. Neither descriptor results nor transformation tests establish a neural or competition improvement.
## 2. Historical evidence
Shared C4 seed43 historical OOF 0.759982 vs seed42 0.736651; seed42+43 HP4 heterogeneous 0.811101. KD improved standalone fold4 by 0.014527 but decreased HP4 combination by 0.008435; no promotion. Historical resolution trials 192/256 were worse than 128 with seed42; do not rerun blindly. Team-supplied public scores .8274 and .8282 are recorded as context, never used to tune.
## 3. Data audit and strict protocol
Original Astra SHA256SUMS verified for 24 selected files. All four pilot memberships reconstructed independently; HP Wave5 strict membership independently hash-verified and identical. Strict fold sizes 515,531,533,525. 24 strong training-side links independently supported by >=3 native high-pass tiles (unmasked identity-only spot check, not a full independent census). Fold0 pixels not opened. Original clean, grey, blank, overlay labels unchanged. Astra estimates 2,982 clean source families, 14 potentially new nonblank source families outside clean, zero verified new labelled independent sources. No recovery/extra data.
Exact original manifest/split digests and current branch/revision in audit.json; strict manifest SHA256 918c88006814e67a772a391f253acd5955d401b88576d1f63755337099d0415a. Safety guard single-fold rule and removal of discordant clean pairs reproduce Astra; no fitting on embargoed families. Existing HP predictions restricted to strict IDs, but HP historically trained on extra embargoed observations; same fixed HP member in comparisons, not a strict retrained teacher.
## 4. Morphological error anatomy
| Model | Scope | Weighted F1 | Errors | 0↔7 | 6↔7 |
|---|---|---:|---:|---:|---:|
| hp4 | historical | 0.803721 | 461 | 70 | 79 |
| hp4 | strict_subset | 0.801719 | 411 | 64 | 68 |
| seed42 | historical | 0.736651 | 603 | 68 | 74 |
| seed42 | strict_subset | 0.733323 | 538 | 63 | 66 |
| seed43 | historical | 0.759982 | 545 | 67 | 66 |
| seed43 | strict_subset | 0.757632 | 485 | 62 | 55 |
| hp4_x58_42 | historical | 0.809445 | 443 | 73 | 71 |
| hp4_x58_42 | strict_subset | 0.805469 | 399 | 67 | 62 |
| hp4_x58_42_43 | historical | 0.811101 | 438 | 70 | 70 |
| hp4_x58_42_43 | strict_subset | 0.807353 | 394 | 64 | 61 |

The two confusions remain substantial on strict IDs. They are associated with overlapping morphology measurements; label ambiguity, low visibility, resolution and aggregation are plausible, not proven causal. No re-labelling. Historical OOF subset is not matched strict training.
## 5. Structural descriptor diagnostics
Folds 1–3 only, train on two and validate on third. HGB 150 iterations, LR .06, 31 leaves, L2=1, no early stopping, seed43. Reuse existing 36-ish scalar features (exclude HOG/PSD), add per-radius angular Fourier modes, radial moments, phase coherence and winding proxies; all features deterministic per image. Pair probes standardize on training rows only.
| Representation | Weighted F1 | Macro F1 | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| legacy_scalar | 0.577526 | 0.557334 | 1.292954 | 0.576816 | 0.164332 |
| geometry_only | 0.504759 | 0.458473 | 1.516912 | 0.653296 | 0.178353 |
| legacy_plus_geometry | 0.615757 | 0.581705 | 1.179782 | 0.524250 | 0.132379 |

| Pair probe | 0 vs 7 ROC AUC | 6 vs 7 ROC AUC |
|---|---:|---:|
| legacy_pitch | 0.602083 | 0.698667 |
| asymmetry | 0.640791 | 0.666302 |
| geometry | 0.728580 | 0.784218 |
| legacy_scalar | 0.685908 | 0.820181 |
| legacy_plus_geometry | 0.723899 | 0.788616 |

Asymmetry is highest on disturbed galaxies but overlaps loose spirals. Geometry package improves 0/7 pair discrimination over legacy scalars, but not 6/7. Ten-class HGB fusion improves on all three training-side folds; this supports complementary information rather than geometric replacement. Individual pitch proxy frequently saturates near the maximum (0 slope), so it is not accepted as physical pitch ground truth. Historical margin correlations are weak (absolute Spearman <.09).
## 6. Polar and log-polar analysis
r=a exp(bθ) implies log r=log a+bθ, pitch=arctan(|b|). For ideal m-arm pattern phase slope is m/b; estimate a proxy from maximum coherent angular phase score. Real inclination, bars, multiple nuclei and noise violate ideal assumptions. Log sampling 32×64, r=1.5…60 pixels at 128 resolution, angular circular padding. No deprojection; center estimated from smoothed positive noise-normalized intensity inside fixed central aperture, clipped to ±16. Original RGB branch preserves size, color and ellipticity.
| Ideal pitch | Resolution | Estimated pitch | Coherence |
|---:|---:|---:|---:|
| 10 | 128 | 9.8658 | 0.9847 |
| 10 | 256 | 9.8658 | 0.9936 |
| 20 | 128 | 19.9831 | 0.9998 |
| 20 | 256 | 19.9831 | 1.0000 |
| 35 | 128 | 33.6901 | 0.9947 |
| 35 | 256 | 33.6901 | 0.9951 |

## 7. Rotation, centering and corruption qualification
| Diagnostic | Median azimuthal residual correlation |
|---|---:|
| rotation_corr | 1.000000 |
| center_shift_corr | 0.780295 |
| fixed_center_corr | 0.609971 |
| native128_corr | 0.971510 |
| center_offset | 2.427471 |
| channel_permutation_corr | 1.000000 |
| gain_1_3_corr | 0.993362 |
| blur_sigma1_5_corr | 0.931187 |
| noise_sd5_corr | 0.997962 |
| native_high_vs_low | 0.971510 |
| native_high_vs_upsampled | 0.970806 |
| low_vs_upsampled | 0.998802 |
| rotation37_corr | 0.978176 |

Center displacement is the main identified vulnerability. Quarter-turn rotation gives angular cyclic shifts; arbitrary angles approximate this after interpolation. RGB channel reversal invariance is for grayscale structural map only, not the RGB CNN. Native256 versus upsampled 128 correlation ≈.971; no evidence to prioritize expensive high-resolution training yet. Actual stratified 10-class gallery `morphology_gallery.png` shows original, linear polar, log-polar and angular residual; all examples drawn from training-side eligible IDs.
## 8. Shared C4 representation and spatial information
Pinned SmallCNN blocks: 2×3×3 conv-BN-ReLU then 2×2 maxpool, widths 32,64,128,128. Final 8×8×128 feature map; theoretical receptive field after fourth pooling is 76×76 input pixels with stride16. GAP discards explicit location; nonlinear encoder can retain arrangement in channels but not guaranteed. Each C4 orientation uses shared weights; orbit mean gives invariant logits in eval, not layerwise equivariant maps. Probe final GAP vs four radial bins, quadrant bins, earlier-layer features, descriptor fusion; train embeddings in-sample from matched baseline, fold4 held out, screening association not causal proof.
## 9. Architecture and scientific motivation
Selected logpolar: preserve original 584,170-parameter encoder/head; extra grayscale log-polar branch conv channels 8→16→24, two maxpools, 4 radial regions ×24 channels, angular average, orbit mean, zero-initialized residual linear head. 589,906 parameters (+5,736, <1%). Cartesian control has identical parameters and widths, uses 32×64 grayscale resize and nonperiodic padding. Thus tested intervention is representation + boundary convention, not transform alone. Original schedule seed43, 80 epochs, AdamW .002, WD .0001, smoothing .1, warmup3 cosine, effective64 micro16 FP32; original D4 and ±8 cyclic translation. Branch transform computed on augmented input. No global augmentation change. Optional radial pooling family only if logpolar diagnostic fails and spatial probe qualifies.
## 10. Controlled results and 11. Compute / uncertainty / per-class evidence
Only completed metadata are summarized below. All new results use predetermined epoch80. Paired 2,000 bootstrap repeats seed20261126 stratified by fold and safety group, conditional on fitted models; not training-seed or selection-adjusted uncertainty.

- baseline_seed43_fold1: F1 0.718828, macro 0.691758, 584170 parameters, 1808.03s, allocated/reserved 1227.01/1526.00 MiB, updates 2000, exposures 127120, ordinary inference 283.91 img/s. Checkpoint `159274ca0a5cec265f0cf7463ee5694efbc415a046feb5c3cc7995d8a007590f`.

- baseline_seed43_fold2: F1 0.730033, macro 0.725202, 584170 parameters, 1795.95s, allocated/reserved 1227.01/1526.00 MiB, updates 2000, exposures 125840, ordinary inference 283.81 img/s. Checkpoint `ad0003a121cc2be4701eac8b8f8c5424da7f9fcff1aa2389b558cae97ca6e851`.

- baseline_seed43_fold3: F1 0.735943, macro 0.691637, 584170 parameters, 1795.47s, allocated/reserved 1227.01/1528.00 MiB, updates 2000, exposures 125680, ordinary inference 283.61 img/s. Checkpoint `f308cde3f886204214c1e786e65f57c278929aec08273ce29d2b97ee35493bdb`.

- baseline_seed43_fold4: F1 0.739037, macro 0.712399, 584170 parameters, 1799.70s, allocated/reserved 1227.01/1522.00 MiB, updates 2000, exposures 126320, ordinary inference 283.79 img/s. Checkpoint `3f2a8c2448598afe9214dfe98b40acc6ada6085c21cf3983c2947256c1ef89cf`.

- cart_control_seed43_fold4: F1 0.732719, macro 0.710409, 589906 parameters, 1839.71s, allocated/reserved 1227.11/1514.00 MiB, updates 2000, exposures 126320, ordinary inference 277.18 img/s. Checkpoint `1771e663ce7904562820d59d38b98d765dfca6b3fb2acb5e84879df1bea6d451`.

- logpolar_seed43_fold4: F1 0.603532, macro 0.568053, 589906 parameters, 1871.82s, allocated/reserved 1227.11/1514.00 MiB, updates 2000, exposures 126320, ordinary inference 269.74 img/s. Checkpoint `d31c22c270bfca7bf8311f8bac3502fd02fb79c10d0a9715f57d8d8c8eddf4d5`.

### diagnostic_replay.json
- legacy_scalar: weighted F1 0.577526, CI [0.5516522721409393, 0.6024721679311981].
- geometry_only: weighted F1 0.504759, CI [0.48145111942315255, 0.5292866442048688].
- legacy_plus_geometry: weighted F1 0.615757, CI [0.5914161124749925, 0.6402542763453484].
- hp4: weighted F1 0.799273, CI [0.7785728420066653, 0.8199385682068278].
- historical_seed43: weighted F1 0.757594, CI [0.7359843847516838, 0.7791911565699601].
- hp4_legacy_scalar: weighted F1 0.791961, CI [0.7693989599577935, 0.8121022261360404].
- hp4_geometry_fusion: weighted F1 0.787814, CI [0.7647996740431809, 0.8084582388795729].
- cnn_legacy_scalar: weighted F1 0.709705, CI [0.685893063857409, 0.7333806785477365].
- cnn_geometry_fusion: weighted F1 0.711745, CI [0.6870949415584228, 0.7354785462050365].
- legacy_plus_geometry_minus_legacy_scalar: delta +0.038231, paired CI [0.019081993841991194, 0.05859027532915296].
- hp4_geometry_fusion_minus_hp4: delta -0.011458, paired CI [-0.024817411780960082, 0.0023943518920958367].
- hp4_geometry_fusion_minus_hp4_legacy_scalar: delta -0.004147, paired CI [-0.01489860273875426, 0.00726414791647719].
- cnn_geometry_fusion_minus_historical_seed43: delta -0.045850, paired CI [-0.06616758251808219, -0.02611535843089913].
- cnn_geometry_fusion_minus_cnn_legacy_scalar: delta +0.002040, paired CI [-0.014331049954085769, 0.017999460595932992].

### spatial_probe.json
- stage2_gap: weighted F1 0.490316, pair AUC {'0_7': 0.7278745644599303, '6_7': 0.799869337979094}, HP4 blend 0.806904.
- stage3_gap: weighted F1 0.713340, pair AUC {'0_7': 0.8170731707317073, '6_7': 0.9372822299651569}, HP4 blend 0.822451.
- final_gap: weighted F1 0.727654, pair AUC {'0_7': 0.8543554006968641, '6_7': 0.9388066202090593}, HP4 blend 0.802228.
- final_radial: weighted F1 0.716263, pair AUC {'0_7': 0.8351916376306621, '6_7': 0.9133275261324043}, HP4 blend 0.773756.
- final_quadrant: weighted F1 0.714664, pair AUC {'0_7': 0.8156794425087108, '6_7': 0.9213850174216027}, HP4 blend 0.781893.
- gap_plus_legacy: weighted F1 0.739827, pair AUC {'0_7': 0.8881533101045296, '6_7': 0.92051393728223}, HP4 blend 0.801557.
- gap_plus_geometry: weighted F1 0.728723, pair AUC {'0_7': 0.8285714285714287, '6_7': 0.934233449477352}, HP4 blend 0.794807.
- gap_plus_stage2: weighted F1 0.721668, pair AUC {'0_7': 0.8554006968641116, '6_7': 0.9370644599303135}, HP4 blend 0.802066.

### cuda_model_qualification.json
```json
{
  "status": "PASS",
  "arms": {
    "baseline": {
      "parameters": 584170,
      "conv_linear_macs_per_image": 2774533376,
      "post_update_rotation_max_abs": 1.4901161193847656e-08,
      "realistic_64_sample_optimizer_step_s": 1.117270913993707,
      "peak_allocated_mib": 1220.79443359375,
      "peak_reserved_mib": 1390.0,
      "finite_gradients": true,
      "nonzero_structural_head": false
    },
    "cart_control": {
      "parameters": 589906,
      "conv_linear_macs_per_image": 2779252928,
      "post_update_rotation_max_abs": 1.4901161193847656e-08,
      "realistic_64_sample_optimizer_step_s": 0.8376176439924166,
      "peak_allocated_mib": 1220.8486328125,
      "peak_reserved_mib": 1396.0,
      "finite_gradients": true,
      "nonzero_structural_head": true
    },
    "logpolar": {
      "parameters": 589906,
      "conv_linear_macs_per_image": 2779252928,
      "post_update_rotation_max_abs": 1.4901161193847656e-08,
      "realistic_64_sample_optimizer_step_s": 0.851885678988765,
      "peak_allocated_mib": 1220.8564453125,
      "peak_reserved_mib": 1396.0,
      "finite_gradients": true,
      "nonzero_structural_head": true
    }
  },
  "scope": "Conv/linear MAC estimates exclude BN, pool, grid construction and sampling; measured step includes optimizer."
}
```

### stress_results.json
- baseline: rotation90=0.73904, rotation180=0.73904, rotation270=0.73904, rotation37=0.66420, shift2=0.72908, BGR=0.53814, blur_sigma1_5=0.35411, noise_sd5=0.73793
- cart_control: rotation90=0.73272, rotation180=0.73272, rotation270=0.73272, rotation37=0.56160, shift2=0.73422, BGR=0.53857, blur_sigma1_5=0.33905, noise_sd5=0.72169
- logpolar: rotation90=0.60353, rotation180=0.60353, rotation270=0.60353, rotation37=0.57198, shift2=0.60312, BGR=0.41442, blur_sigma1_5=0.28000, noise_sd5=0.59845

### baseline: 525 rows / 525 safety groups
| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE | 0↔7 | 6↔7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hp4 | 0.807461 | 0.793760 | 0.811429 | 0.791331 | 0.298615 | 0.112205 | 19 | 12 |
| historical_hp4_x58_42 | 0.813560 | 0.805748 | 0.820952 | 0.562805 | 0.272894 | 0.045508 | 20 | 9 |
| historical_hp4_x58_42_43 | 0.817116 | 0.808881 | 0.824762 | 0.563101 | 0.270947 | 0.055248 | 19 | 9 |
| baseline | 0.739037 | 0.712399 | 0.746667 | 0.745711 | 0.351058 | 0.060948 | 16 | 11 |
| hp4_baseline | 0.812296 | 0.797338 | 0.819048 | 0.566009 | 0.270844 | 0.053142 | 19 | 10 |

| Pair | Δ weighted F1 | Paired CI | Rescues | Harms |
|---|---:|---|---:|---:|
| hp4_baseline_minus_hp4 | +0.004835 | [-0.007260314857531464, 0.016699908587757762] | 8 | 4 |

Per-class F1, official order:
| Class | hp4 | historical_hp4_x58_42 | historical_hp4_x58_42_43 | baseline | hp4_baseline |
|---|---:|---:|---:|---:|---:|
| 0 disturbed | 0.3279 | 0.3273 | 0.3333 | 0.3137 | 0.3214 |
| 1 pair | 0.8085 | 0.8043 | 0.8298 | 0.7447 | 0.8085 |
| 2 round smooth | 0.8957 | 0.8916 | 0.8970 | 0.8743 | 0.8848 |
| 3 round-ish smooth | 0.9268 | 0.9355 | 0.9355 | 0.8960 | 0.9268 |
| 4 cigar | 0.8571 | 0.9333 | 0.9333 | 0.6250 | 0.8571 |
| 5 barred spiral | 0.8350 | 0.8302 | 0.8302 | 0.6731 | 0.8462 |
| 6 tight spiral | 0.8073 | 0.8148 | 0.8257 | 0.7706 | 0.8148 |
| 7 loose spiral | 0.7374 | 0.7486 | 0.7528 | 0.6452 | 0.7624 |
| 8 edge-on thin | 0.8605 | 0.8736 | 0.8605 | 0.8095 | 0.8605 |
| 9 edge-on bulge | 0.8814 | 0.8983 | 0.8908 | 0.7719 | 0.8908 |
- all: hp4=0.807461, historical_hp4_x58_42=0.813560, historical_hp4_x58_42_43=0.817116, baseline=0.739037, hp4_baseline=0.812296
- screening_4: hp4=0.807461, historical_hp4_x58_42=0.813560, historical_hp4_x58_42_43=0.817116, baseline=0.739037, hp4_baseline=0.812296

### baseline_oof: 2104 rows / 2097 safety groups
| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE | 0↔7 | 6↔7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hp4 | 0.801719 | 0.791738 | 0.804658 | 0.877036 | 0.314181 | 0.111827 | 64 | 68 |
| historical_hp4_x58_42 | 0.805469 | 0.793205 | 0.810361 | 0.596912 | 0.281424 | 0.047124 | 67 | 62 |
| historical_hp4_x58_42_43 | 0.807353 | 0.795334 | 0.812738 | 0.590868 | 0.278016 | 0.041748 | 64 | 61 |
| baseline | 0.731748 | 0.707276 | 0.741920 | 0.786030 | 0.368213 | 0.056251 | 65 | 73 |
| hp4_baseline | 0.804230 | 0.788936 | 0.808935 | 0.598499 | 0.282708 | 0.044498 | 63 | 68 |

| Pair | Δ weighted F1 | Paired CI | Rescues | Harms |
|---|---:|---|---:|---:|
| hp4_baseline_minus_hp4 | +0.002511 | [-0.0049906837983305806, 0.010120579751417395] | 39 | 30 |

Per-class F1, official order:
| Class | hp4 | historical_hp4_x58_42 | historical_hp4_x58_42_43 | baseline | hp4_baseline |
|---|---:|---:|---:|---:|---:|
| 0 disturbed | 0.4050 | 0.3805 | 0.3767 | 0.2408 | 0.3911 |
| 1 pair | 0.8565 | 0.8552 | 0.8604 | 0.7564 | 0.8546 |
| 2 round smooth | 0.9011 | 0.9010 | 0.9059 | 0.8830 | 0.9071 |
| 3 round-ish smooth | 0.8818 | 0.8919 | 0.8880 | 0.8577 | 0.8911 |
| 4 cigar | 0.8267 | 0.8219 | 0.8333 | 0.6667 | 0.7887 |
| 5 barred spiral | 0.8235 | 0.8178 | 0.8168 | 0.7478 | 0.8205 |
| 6 tight spiral | 0.7255 | 0.7397 | 0.7494 | 0.7007 | 0.7348 |
| 7 loose spiral | 0.6646 | 0.6798 | 0.6860 | 0.6020 | 0.6847 |
| 8 edge-on thin | 0.9075 | 0.9054 | 0.9023 | 0.8012 | 0.8934 |
| 9 edge-on bulge | 0.9252 | 0.9388 | 0.9345 | 0.8164 | 0.9234 |
- all: hp4=0.801719, historical_hp4_x58_42=0.805469, historical_hp4_x58_42_43=0.807353, baseline=0.731748, hp4_baseline=0.804230
- confirmation_1_3: hp4=0.799273, historical_hp4_x58_42=0.802315, historical_hp4_x58_42_43=0.803719, baseline=0.729186, hp4_baseline=0.801101
- screening_4: hp4=0.807461, historical_hp4_x58_42=0.813560, historical_hp4_x58_42_43=0.817116, baseline=0.739037, hp4_baseline=0.812296

### screening: 525 rows / 525 safety groups
| Model | Weighted F1 | Macro F1 | Accuracy | NLL | Brier | ECE | 0↔7 | 6↔7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hp4 | 0.807461 | 0.793760 | 0.811429 | 0.791331 | 0.298615 | 0.112205 | 19 | 12 |
| historical_hp4_x58_42 | 0.813560 | 0.805748 | 0.820952 | 0.562805 | 0.272894 | 0.045508 | 20 | 9 |
| historical_hp4_x58_42_43 | 0.817116 | 0.808881 | 0.824762 | 0.563101 | 0.270947 | 0.055248 | 19 | 9 |
| baseline | 0.739037 | 0.712399 | 0.746667 | 0.745711 | 0.351058 | 0.060948 | 16 | 11 |
| hp4_baseline | 0.812296 | 0.797338 | 0.819048 | 0.566009 | 0.270844 | 0.053142 | 19 | 10 |
| cart_control | 0.732719 | 0.710409 | 0.740952 | 0.780610 | 0.366914 | 0.055351 | 12 | 13 |
| hp4_cart_control | 0.801507 | 0.786781 | 0.809524 | 0.579116 | 0.275375 | 0.048511 | 19 | 11 |
| logpolar | 0.603532 | 0.568053 | 0.617143 | 1.090413 | 0.514913 | 0.080131 | 17 | 17 |
| hp4_logpolar | 0.809378 | 0.796737 | 0.815238 | 0.686421 | 0.311289 | 0.129244 | 18 | 12 |

| Pair | Δ weighted F1 | Paired CI | Rescues | Harms |
|---|---:|---|---:|---:|
| hp4_baseline_minus_hp4 | +0.004835 | [-0.007260314857531464, 0.016699908587757762] | 8 | 4 |
| hp4_cart_control_minus_hp4 | -0.005954 | [-0.020985451922637077, 0.008502315136730833] | 8 | 9 |
| hp4_logpolar_minus_hp4 | +0.001917 | [-0.01097580051563515, 0.014452503321885567] | 7 | 5 |
| cart_control_minus_baseline | -0.006318 | [-0.031353223925916766, 0.016818715720140723] | 17 | 20 |
| hp4_cart_control_minus_hp4_baseline | -0.010790 | [-0.020844885521868722, -0.002204316160073282] | 0 | 5 |
| hp4_cart_control_minus_historical_hp4_x58_42_43 | -0.015609 | [-0.02831765552655718, -0.004978442903380364] | 1 | 9 |
| logpolar_minus_baseline | -0.135505 | [-0.17360971129375977, -0.0972223638668982] | 24 | 92 |
| hp4_logpolar_minus_hp4_baseline | -0.002918 | [-0.014907809019658358, 0.009331108913746786] | 4 | 6 |
| hp4_logpolar_minus_historical_hp4_x58_42_43 | -0.007738 | [-0.022851760512077733, 0.007747490092113405] | 6 | 11 |
| logpolar_minus_cart_control | -0.129187 | [-0.1702053107048948, -0.08900765439481852] | 29 | 94 |
| hp4_logpolar_minus_hp4_cart_control | +0.007872 | [-0.005536537936564928, 0.022817680937288316] | 8 | 5 |

Per-class F1, official order:
| Class | hp4 | historical_hp4_x58_42 | historical_hp4_x58_42_43 | baseline | hp4_baseline | cart_control | hp4_cart_control | logpolar | hp4_logpolar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 disturbed | 0.3279 | 0.3273 | 0.3333 | 0.3137 | 0.3214 | 0.3462 | 0.2909 | 0.2128 | 0.3509 |
| 1 pair | 0.8085 | 0.8043 | 0.8298 | 0.7447 | 0.8085 | 0.7368 | 0.7957 | 0.5843 | 0.8085 |
| 2 round smooth | 0.8957 | 0.8916 | 0.8970 | 0.8743 | 0.8848 | 0.8571 | 0.8795 | 0.7166 | 0.8848 |
| 3 round-ish smooth | 0.9268 | 0.9355 | 0.9355 | 0.8960 | 0.9268 | 0.9048 | 0.9194 | 0.6929 | 0.9268 |
| 4 cigar | 0.8571 | 0.9333 | 0.9333 | 0.6250 | 0.8571 | 0.6667 | 0.8571 | 0.3333 | 0.8571 |
| 5 barred spiral | 0.8350 | 0.8302 | 0.8302 | 0.6731 | 0.8462 | 0.6792 | 0.8381 | 0.4902 | 0.8462 |
| 6 tight spiral | 0.8073 | 0.8148 | 0.8257 | 0.7706 | 0.8148 | 0.7027 | 0.8000 | 0.6226 | 0.7818 |
| 7 loose spiral | 0.7374 | 0.7486 | 0.7528 | 0.6452 | 0.7624 | 0.6591 | 0.7458 | 0.5085 | 0.7416 |
| 8 edge-on thin | 0.8605 | 0.8736 | 0.8605 | 0.8095 | 0.8605 | 0.7727 | 0.8506 | 0.7835 | 0.8636 |
| 9 edge-on bulge | 0.8814 | 0.8983 | 0.8908 | 0.7719 | 0.8908 | 0.7788 | 0.8908 | 0.7358 | 0.9060 |
- all: hp4=0.807461, historical_hp4_x58_42=0.813560, historical_hp4_x58_42_43=0.817116, baseline=0.739037, hp4_baseline=0.812296, cart_control=0.732719, hp4_cart_control=0.801507, logpolar=0.603532, hp4_logpolar=0.809378
- screening_4: hp4=0.807461, historical_hp4_x58_42=0.813560, historical_hp4_x58_42_43=0.817116, baseline=0.739037, hp4_baseline=0.812296, cart_control=0.732719, hp4_cart_control=0.801507, logpolar=0.603532, hp4_logpolar=0.809378

## 12. Heterogeneous ensemble and calibration
Fixed 50% HP4 + 50% new CNN. Both new CNN arms use exactly the strict membership. Historical HP4 and historical X58 ensembles are restricted comparators, not strict retraining. Use only aligned development predictions. See machine-readable analyses for precision, recall, normalized confusion matrices, error agreement/correlation, group CIs and individual predictions.
## 13. Corruption-aware integration dependency
No Dell augmentation incorporated. The observed preliminary permutation result has promising synthetic stress gain but no independently confirmed strict-protocol eligibility/promotion. Dell Wave7 finite-D4 comparison gate did not promote its tested alternative. Do not assume this is the same experiment. No competition distribution statistics used.
## 14. Negative findings and decisions
Asymmetry alone is weak, physical pitch proxy rejected, high-resolution neural search deferred; geometry-only HGB below legacy HGB, fusion useful; no blanket deprojection; no teacher imitation or new seed search. Diagnostic gate passed: True.

### screen_gate.json
```json
{
  "promote": false,
  "candidate": "logpolar",
  "control": "cart_control",
  "checks": {
    "practical_gain": false,
    "positive_ensemble": false,
    "macro": false,
    "ensemble_macro": true,
    "unrelated_classes": false,
    "calibration": false,
    "runtime": true,
    "capacity": true
  },
  "standalone_delta": -0.13550541549252826,
  "heterogeneous_delta": -0.0029182133733535176,
  "macro_delta": -0.14434656325707917,
  "heterogeneous_macro_delta": -0.0006008066142211277,
  "capacity_delta": -0.12918746128156977,
  "capacity_heterogeneous_delta": 0.007871536062446283,
  "other_class_deltas": {
    "1": -0.16041118814248145,
    "2": -0.15767395689903618,
    "3": -0.20308661417322837,
    "5": -0.1828808446455506,
    "8": -0.026018654884634285,
    "9": -0.03608076795762993
  },
  "runtime_ratio": 1.0400709245160022,
  "nll_delta": 0.3447027077690181,
  "ece_delta": 0.019183344152380925,
  "paired_ci95": [
    -0.17360971129375977,
    -0.0972223638668982
  ],
  "heterogeneous_ci95": [
    -0.014907809019658358,
    0.009331108913746786
  ]
}
```

## 15. Reproduction and provenance
From isolated X58 worktree with approved input files and the original pinned environment: `export PATH=/home/andre/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv`. Commands: `uv run --locked --no-sync python src/x58/wave4/audit.py`; `... diagnose.py`; `... qualify_geometry.py`; `... diagnostic_replay.py`; `... train_strict.py baseline 4`; `... probe_spatial.py`; `... qualify_models.py cuda baseline cart_control logpolar`; `... train_strict.py cart_control 4`; `... train_strict.py logpolar 4`; `... evaluate.py screening baseline cart_control logpolar`; `... stress.py baseline cart_control logpolar`; then conditional folds as defined in pipeline.sh. Use a fresh isolated output directory/worktree to reproduce; existing runs never overwritten. Configs, exact memberships, final checkpoints, histories and probabilities under runs/. Source and artifact checksums in transfer manifests.
Literature (original research, no external datasets):
- Dieleman, Willett & Dambre 2015, Rotation-invariant convolutional neural networks for galaxy morphology prediction — https://arxiv.org/abs/1503.07077 — shared rotations exploit image symmetry; orientation averaging is already established in X58
- Lotz, Primack & Madau 2004, A New Non-Parametric Approach to Galaxy Morphological Classification — https://arxiv.org/abs/astro-ph/0311352 — Gini/M20 and concentration/asymmetry are useful but quality/segmentation dependent; reuse existing descriptor code
- Esteves et al. 2018, Polar Transformer Networks — https://arxiv.org/abs/1709.01889 — polar sampling converts rotation to angular translation; test center error and circular padding before training

## 16. Recommendations and limitations
Only promote geometry on fixed practical and calibration/cost guards, capacity control and positive heterogeneous contribution. Strict baseline all folds independent of promotion. More expensive resolution, auxiliary supervision, deprojection, harmonic convolution, alternative teacher and augmentation integration are deferred absent evidence. Historical HP reference is not a fully strict retrained model. A single screening fold cannot establish generalization; report confirmation folds separately. AI assistance: GPT-6.2; Astra/Opus findings team-reported unless reproduced. No fold0 development evaluation, test inference, external data, upload, commits or pushes.

Current milestone final. Incomplete training/analysis is explicitly pending until its final metadata and receipt exist.



### Wave 5 overnight — qualified (2026-11-27)

# X58 Wave 5 — Corruption-resistant Shared C4

Stage: qualified; generated 2026-11-26T21:39:39.975135+00:00; deadline 2026-11-27T06:30:00Z.

## Executive summary and competition context
Team-reported historical public F1 .8274 (HP4/X58-42), .8282 (HP4/X58-42+43); never used for policy selection. Wave4 logpolar failed strict fold4 (.603532 vs .739037 baseline; paired delta −.135505, CI [−.173610,−.097222]); no additional geometry branch fits. Strict historical Wave4 baseline stress: strong native blur .35411, BGR .53814, clean .73904.

## Dataset and common protocol
Astra found 2985 clean training images representing 2982 inferred clean source families; zero verified additional independent labelled sources. Revised strict development 2104 rows / 2097 safety groups, fold sizes 515,531,533,525; 278 embargoed including 130 locked-related. Common HP strict manifest semantic alignment verified against SHA256 2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8. No locked pixels, competition data, unapproved corrupted labels, final fit, upload, commits/push.

## Opus training-side evidence and eligibility
Eight source files verified against Dell SHA256SUMS. Dell EfficientNetV2-S historical clean-fold experiments: permutation improved mixture robustness across four runs/two folds; fold3 +.043 CI [.014,.070]. Native blur before resize sigma .5–1.5. Permutation+blur showed potential minority harm. Training transformations selected from prespecified training-side evidence, no test-derived parameter fitting, no channel canonicalizer or adaptation. Official locally archived rules allow competition-only training data and generic pretrained models; no new external data. No claim of new instructor clarification.

## Baseline and exact augmentation
584170 parameters; existing Shared C4, 128px, noise normalization/asinh and 2×2 box mean, random D4 and ±8 cyclic translation; AdamW .002, WD .0001, smoothing .1, effective64/micro16, warmup3 cosine, FP32, fixed 80 epochs. Reuse verified strict Wave4 seed43 control. Each photometric exposure replaces original, independent ID/epoch/seed PCG64 stream, shared permutation choices between arms. Native 256px uint8 Gaussian filter exactly reused from Opus. Permutation-only normalized-cache shortcut proved exact on qualification sample.

## Qualification
CPU PASS: permutation 0.49960, blur 0.30154; exact cache shortcut max delta 0, native rotation/blur rounding discrepancy 1. Exact Dell mixture/noise replay. High-pass energy retention at σ=.5,1,1.5 approximately .765,.474,.371; this is not physical label validation. Gallery and per-class proxy saved. GPU qualification: PASS.

## Execution and resources
Controller status: {'utc': '2026-11-26T21:39:36.410478+00:00', 'phase': 'report_qualified', 'deadline': '2026-11-27T06:30:00Z', 'training_stop': '2026-11-27T06:05:00Z', 'elapsed_s': 1145.656320810318, 'resources': {'utc': '2026-11-26T21:39:36.758649+00:00', 'gpu_util': 0, 'gpu_mib': 0, 'gpu_total_mib': 4096, 'gpu_temp': 44, 'free_gib': 308.46300888061523, 'load': [0.69873046875, 1.04638671875, 1.1220703125], 'host_mem_available_kib': 9746748}, 'active': 'report_qualified'}.
| Run | status | epoch | clean F1 | macro | train seconds | allocated / reserved MiB |
|---|---|---:|---:|---:|---:|---:|
| baseline Wave4 seed43 fold1 | verified reused | 80 | 0.718828 | 0.691758 | 1808.0 | 1227.0/1526.0 |
| baseline Wave4 seed43 fold2 | verified reused | 80 | 0.730033 | 0.725202 | 1795.9 | 1227.0/1526.0 |
| baseline Wave4 seed43 fold3 | verified reused | 80 | 0.735943 | 0.691637 | 1795.5 | 1227.0/1528.0 |
| baseline Wave4 seed43 fold4 | verified reused | 80 | 0.739037 | 0.712399 | 1799.7 | 1227.0/1522.0 |

## Clean and corruption results / cross-fold confirmation
All results below use completed checkpoints and exact source-family alignment. Mean permutation F1 is mean of five conditions, not pooled corrupted examples. 2000 paired safety-group bootstrap replicates (seed 20261127, fold-stratified), conditional on fitted models, not training-seed uncertainty.

## Heterogeneous ensemble and dependencies
Only exact strict training/evaluation memberships, class order and four-view replay qualify. Fixed 50/50 combinations; no historical HP predictions as substitutes. Corrupted HP/Dell matrices require exact same per-ID benchmark; missing means deferred.

## Promotion and stopping decisions

### decision.json
```json
{"candidate":"logpolar","capacity_control":"cart_control","runner":"train_strict","selection":"predeclared training-side gate, spatial fallback only if primary gate fails"}

```

## Independent AI review and technical failures
Reviews are bounded read-only; availability is noncritical. Exact prompts, CLI, exits and output in reviews/. Technical failures/retry/skip records in decision_log.jsonl and experiment_registry.json. Source and epoch checkpoint integrity is rechecked before reporting completion.

## Recommendations, limitations and final-training recipe
Only a complete strict OOF policy passing frozen confirmation and compatible ensemble safeguards can be recommended for separate final-fit authorization. If dependencies missing, standalone conclusions remain valid but heterogeneous readiness pending. No final training or competition inference. If a policy fails, keep its negative evidence; no broad grid or logpolar revisit. No claims that robustness benchmarks reproduce real competition distribution. Single seed42 exploratory comparison does not establish seed variance reduction. Morphology and calibration checks are descriptive; class support matters.

## Reproduction
From X58 project root, use PATH=/home/andre/.local/bin:$PATH and UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv; uv run --locked --no-sync python <wave5>/src/qualify.py; robust_fit.py qualify; robust_fit.py <policy> <fold> <seed>; bench.py bench <fold> <seed> <policies>; bench.py analyze <tag> <comma folds> <seed> <policies>; ensemble.py <tag> <comma folds> <seed> <policies>; controller.py. Outputs immutable once complete; resume from last atomic epoch only; existing Wave4 paths verified, no modification.

## Artifacts and review record
/home/andre/AN2DL-X58/outputs/runs/x58/wave5_overnight_robustness_20261126
Full per-condition metrics, probability CSVs, training membership, checkpoint hashes and provenance under runs/ and metrics/. Exact protocol in configs/protocol.json; source hashes in transfer manifests. Model assistance GPT-6.2; actual independent CLI reviewer identity recorded only if available.



### Wave 5 overnight — final (2026-11-27)

# X58 Wave 5 — Corruption-resistant Shared C4

Stage: final; generated 2026-11-26T23:26:17.274545+00:00; deadline 2026-11-27T06:30:00Z.

## Executive summary and competition context
Team-reported historical public F1 .8274 (HP4/X58-42), .8282 (HP4/X58-42+43); never used for policy selection. Wave4 logpolar failed strict fold4 (.603532 vs .739037 baseline; paired delta −.135505, CI [−.173610,−.097222]); no additional geometry branch fits. Strict historical Wave4 baseline stress: strong native blur .35411, BGR .53814, clean .73904.

## Dataset and common protocol
Astra found 2985 clean training images representing 2982 inferred clean source families; zero verified additional independent labelled sources. Revised strict development 2104 rows / 2097 safety groups, fold sizes 515,531,533,525; 278 embargoed including 130 locked-related. Common HP strict manifest semantic alignment verified against SHA256 2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8. No locked pixels, competition data, unapproved corrupted labels, final fit, upload, commits/push.

## Opus training-side evidence and eligibility
Eight source files verified against Dell SHA256SUMS. Dell EfficientNetV2-S historical clean-fold experiments: permutation improved mixture robustness across four runs/two folds; fold3 +.043 CI [.014,.070]. Native blur before resize sigma .5–1.5. Permutation+blur showed potential minority harm. Training transformations selected from prespecified training-side evidence, no test-derived parameter fitting, no channel canonicalizer or adaptation. Official locally archived rules allow competition-only training data and generic pretrained models; no new external data. No claim of new instructor clarification.

## Baseline and exact augmentation
584170 parameters; existing Shared C4, 128px, noise normalization/asinh and 2×2 box mean, random D4 and ±8 cyclic translation; AdamW .002, WD .0001, smoothing .1, effective64/micro16, warmup3 cosine, FP32, fixed 80 epochs. Reuse verified strict Wave4 seed43 control. Each photometric exposure replaces original, independent ID/epoch/seed PCG64 stream, shared permutation choices between arms. Native 256px uint8 Gaussian filter exactly reused from Opus. Permutation-only normalized-cache shortcut proved exact on qualification sample.

## Qualification
CPU PASS: permutation 0.49960, blur 0.30154; exact cache shortcut max delta 0, native rotation/blur rounding discrepancy 1. Exact Dell mixture/noise replay. High-pass energy retention at σ=.5,1,1.5 approximately .765,.474,.371; this is not physical label validation. Gallery and per-class proxy saved. GPU qualification: PASS.

## Execution and resources
Controller status: {'utc': '2026-11-26T23:26:13.733547+00:00', 'phase': 'report_final', 'deadline': '2026-11-27T06:30:00Z', 'training_stop': '2026-11-27T06:05:00Z', 'elapsed_s': 7542.97938990593, 'resources': {'utc': '2026-11-26T23:26:14.083901+00:00', 'gpu_util': 0, 'gpu_mib': 0, 'gpu_total_mib': 4096, 'gpu_temp': 42, 'free_gib': 308.3147392272949, 'load': [0.4638671875, 1.205078125, 1.2900390625], 'host_mem_available_kib': 9775360}, 'active': 'report_final'}.
| Run | status | epoch | clean F1 | macro | train seconds | allocated / reserved MiB |
|---|---|---:|---:|---:|---:|---:|
| baseline Wave4 seed43 fold1 | verified reused | 80 | 0.718828 | 0.691758 | 1808.0 | 1227.0/1526.0 |
| baseline Wave4 seed43 fold2 | verified reused | 80 | 0.730033 | 0.725202 | 1795.9 | 1227.0/1526.0 |
| baseline Wave4 seed43 fold3 | verified reused | 80 | 0.735943 | 0.691637 | 1795.5 | 1227.0/1528.0 |
| baseline Wave4 seed43 fold4 | verified reused | 80 | 0.739037 | 0.712399 | 1799.7 | 1227.0/1522.0 |
| mild_seed43_fold4 | completed | 80 | 0.729800 | 0.696705 | 1982.6 | 1224.0/1522.0 |
| perm_seed43_fold4 | completed | 80 | 0.722172 | 0.678770 | 1826.5 | 1224.0/1522.0 |
| permblur_seed43_fold4 | completed | 80 | 0.706510 | 0.666263 | 2039.8 | 1224.0/1522.0 |

## Clean and corruption results / cross-fold confirmation
All results below use completed checkpoints and exact source-family alignment. Mean permutation F1 is mean of five conditions, not pooled corrupted examples. 2000 paired safety-group bootstrap replicates (seed 20261127, fold-stratified), conditional on fitted models, not training-seed uncertainty.

### baseline_oof · 2104 rows, 2097 groups, folds [1, 2, 3, 4], seed 43
| Policy | Clean | Macro | Mean perm | Worst perm | Mild blur | Strong blur | Mixture | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.731748 | 0.707276 | 0.571157 | 0.508033 | 0.659024 | 0.420041 | 0.580955 | 0.786030 | 0.368213 | 0.056251 |

| Policy | Class support and F1 (official 0–9) | Confusions 0↔7 / 6↔7 | Fold scores |
|---|---|---|---|
| baseline | 0: 0.241 (n=133), 1: 0.756 (n=222), 2: 0.883 (n=304), 3: 0.858 (n=242), 4: 0.667 (n=38), 5: 0.748 (n=238), 6: 0.701 (n=211), 7: 0.602 (n=324), 8: 0.801 (n=171), 9: 0.816 (n=221) | 65/73 | 1=0.71883, 2=0.73003, 3=0.73594, 4=0.73904 |

| Paired contrast | Clean delta [CI] | Mean perm delta [CI] | Strong blur delta [CI] | Mix delta [CI] |
|---|---|---|---|---|

### mild_screen · 525 rows, 525 groups, folds [4], seed 43
| Policy | Clean | Macro | Mean perm | Worst perm | Mild blur | Strong blur | Mixture | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.739037 | 0.712399 | 0.602611 | 0.538145 | 0.699776 | 0.352394 | 0.578540 | 0.745711 | 0.351058 | 0.060948 |
| perm | 0.722172 | 0.678770 | 0.724779 | 0.724143 | 0.709109 | 0.457032 | 0.659195 | 0.763560 | 0.357294 | 0.081199 |
| permblur | 0.706510 | 0.666263 | 0.705598 | 0.695115 | 0.708161 | 0.704508 | 0.678264 | 0.791131 | 0.374859 | 0.084677 |
| mild | 0.729800 | 0.696705 | 0.720426 | 0.716355 | 0.724799 | 0.710522 | 0.704886 | 0.760062 | 0.354943 | 0.092207 |

| Policy | Class support and F1 (official 0–9) | Confusions 0↔7 / 6↔7 | Fold scores |
|---|---|---|---|
| baseline | 0: 0.314 (n=35), 1: 0.745 (n=51), 2: 0.874 (n=77), 3: 0.896 (n=61), 4: 0.625 (n=8), 5: 0.673 (n=54), 6: 0.771 (n=56), 7: 0.645 (n=82), 8: 0.810 (n=45), 9: 0.772 (n=56) | 16/11 | 4=0.73904 |
| perm | 0: 0.049 (n=35), 1: 0.727 (n=51), 2: 0.890 (n=77), 3: 0.873 (n=61), 4: 0.533 (n=8), 5: 0.731 (n=54), 6: 0.743 (n=56), 7: 0.638 (n=82), 8: 0.810 (n=45), 9: 0.793 (n=56) | 21/12 | 4=0.72217 |
| permblur | 0: 0.000 (n=35), 1: 0.716 (n=51), 2: 0.873 (n=77), 3: 0.868 (n=61), 4: 0.571 (n=8), 5: 0.685 (n=54), 6: 0.761 (n=56), 7: 0.628 (n=82), 8: 0.800 (n=45), 9: 0.761 (n=56) | 22/11 | 4=0.70651 |
| mild | 0: 0.000 (n=35), 1: 0.740 (n=51), 2: 0.876 (n=77), 3: 0.929 (n=61), 4: 0.667 (n=8), 5: 0.724 (n=54), 6: 0.743 (n=56), 7: 0.634 (n=82), 8: 0.854 (n=45), 9: 0.800 (n=56) | 21/12 | 4=0.72980 |

| Paired contrast | Clean delta [CI] | Mean perm delta [CI] | Strong blur delta [CI] | Mix delta [CI] |
|---|---|---|---|---|
| baseline_minus_perm | +0.01687 [-0.01258,+0.04645] | -0.12217 [-0.1554364489426599, -0.08916435466508853] | -0.10464 [-0.14980,-0.05882] | -0.08065 [-0.12186,-0.04303] |
| baseline_minus_permblur | +0.03253 [+0.00191,+0.06344] | -0.10299 [-0.13587625394256717, -0.07107501864069883] | -0.35211 [-0.40685,-0.30051] | -0.09972 [-0.14208,-0.05705] |
| baseline_minus_mild | +0.00924 [-0.02212,+0.03888] | -0.11781 [-0.15033841997101882, -0.08575433255888028] | -0.35813 [-0.41236,-0.30465] | -0.12635 [-0.17153,-0.08086] |
| perm_minus_baseline | -0.01687 [-0.04645,+0.01258] | +0.12217 [0.08916435466508851, 0.15543644894265987] | +0.10464 [+0.05882,+0.14980] | +0.08065 [+0.04303,+0.12186] |
| perm_minus_permblur | +0.01566 [-0.00842,+0.04081] | +0.01918 [-0.002218651180123843, 0.042384284235573486] | -0.24748 [-0.29469,-0.19858] | -0.01907 [-0.05196,+0.01491] |
| perm_minus_mild | -0.00763 [-0.03208,+0.01555] | +0.00435 [-0.014433983397909775, 0.023673896558053072] | -0.25349 [-0.29943,-0.20686] | -0.04569 [-0.07697,-0.01335] |
| permblur_minus_baseline | -0.03253 [-0.06344,-0.00191] | +0.10299 [0.07107501864069882, 0.13587625394256717] | +0.35211 [+0.30051,+0.40685] | +0.09972 [+0.05705,+0.14208] |
| permblur_minus_perm | -0.01566 [-0.04081,+0.00842] | -0.01918 [-0.04238428423557349, 0.0022186511801238237] | +0.24748 [+0.19858,+0.29469] | +0.01907 [-0.01491,+0.05196] |
| permblur_minus_mild | -0.02329 [-0.04617,-0.00106] | -0.01483 [-0.03452525780653107, 0.002857534137684569] | -0.00601 [-0.02973,+0.01881] | -0.02662 [-0.05290,+0.00004] |
| mild_minus_baseline | -0.00924 [-0.03888,+0.02212] | +0.11781 [0.08575433255888022, 0.15033841997101882] | +0.35813 [+0.30465,+0.41236] | +0.12635 [+0.08086,+0.17153] |
| mild_minus_perm | +0.00763 [-0.01555,+0.03208] | -0.00435 [-0.02367389655805311, 0.014433983397909762] | +0.25349 [+0.20686,+0.29943] | +0.04569 [+0.01335,+0.07697] |
| mild_minus_permblur | +0.02329 [+0.00106,+0.04617] | +0.01483 [-0.002857534137684574, 0.03452525780653104] | +0.00601 [-0.01881,+0.02973] | +0.02662 [-0.00004,+0.05290] |

### screening · 525 rows, 525 groups, folds [4], seed 43
| Policy | Clean | Macro | Mean perm | Worst perm | Mild blur | Strong blur | Mixture | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.739037 | 0.712399 | 0.602611 | 0.538145 | 0.699776 | 0.352394 | 0.578540 | 0.745711 | 0.351058 | 0.060948 |
| perm | 0.722172 | 0.678770 | 0.724779 | 0.724143 | 0.709109 | 0.457032 | 0.659195 | 0.763560 | 0.357294 | 0.081199 |
| permblur | 0.706510 | 0.666263 | 0.705598 | 0.695115 | 0.708161 | 0.704508 | 0.678264 | 0.791131 | 0.374859 | 0.084677 |

| Policy | Class support and F1 (official 0–9) | Confusions 0↔7 / 6↔7 | Fold scores |
|---|---|---|---|
| baseline | 0: 0.314 (n=35), 1: 0.745 (n=51), 2: 0.874 (n=77), 3: 0.896 (n=61), 4: 0.625 (n=8), 5: 0.673 (n=54), 6: 0.771 (n=56), 7: 0.645 (n=82), 8: 0.810 (n=45), 9: 0.772 (n=56) | 16/11 | 4=0.73904 |
| perm | 0: 0.049 (n=35), 1: 0.727 (n=51), 2: 0.890 (n=77), 3: 0.873 (n=61), 4: 0.533 (n=8), 5: 0.731 (n=54), 6: 0.743 (n=56), 7: 0.638 (n=82), 8: 0.810 (n=45), 9: 0.793 (n=56) | 21/12 | 4=0.72217 |
| permblur | 0: 0.000 (n=35), 1: 0.716 (n=51), 2: 0.873 (n=77), 3: 0.868 (n=61), 4: 0.571 (n=8), 5: 0.685 (n=54), 6: 0.761 (n=56), 7: 0.628 (n=82), 8: 0.800 (n=45), 9: 0.761 (n=56) | 22/11 | 4=0.70651 |

| Paired contrast | Clean delta [CI] | Mean perm delta [CI] | Strong blur delta [CI] | Mix delta [CI] |
|---|---|---|---|---|
| baseline_minus_perm | +0.01687 [-0.01258,+0.04645] | -0.12217 [-0.1554364489426599, -0.08916435466508853] | -0.10464 [-0.14980,-0.05882] | -0.08065 [-0.12186,-0.04303] |
| baseline_minus_permblur | +0.03253 [+0.00191,+0.06344] | -0.10299 [-0.13587625394256717, -0.07107501864069883] | -0.35211 [-0.40685,-0.30051] | -0.09972 [-0.14208,-0.05705] |
| perm_minus_baseline | -0.01687 [-0.04645,+0.01258] | +0.12217 [0.08916435466508851, 0.15543644894265987] | +0.10464 [+0.05882,+0.14980] | +0.08065 [+0.04303,+0.12186] |
| perm_minus_permblur | +0.01566 [-0.00842,+0.04081] | +0.01918 [-0.002218651180123843, 0.042384284235573486] | -0.24748 [-0.29469,-0.19858] | -0.01907 [-0.05196,+0.01491] |
| permblur_minus_baseline | -0.03253 [-0.06344,-0.00191] | +0.10299 [0.07107501864069882, 0.13587625394256717] | +0.35211 [+0.30051,+0.40685] | +0.09972 [+0.05705,+0.14208] |
| permblur_minus_perm | -0.01566 [-0.04081,+0.00842] | -0.01918 [-0.04238428423557349, 0.0022186511801238237] | +0.24748 [+0.19858,+0.29469] | +0.01907 [-0.01491,+0.05196] |

## Heterogeneous ensemble and dependencies
Only exact strict training/evaluation memberships, class order and four-view replay qualify. Fixed 50/50 combinations; no historical HP predictions as substitutes. Corrupted HP/Dell matrices require exact same per-ID benchmark; missing means deferred.

### baseline_oof
- hp4_control: hp=0.789585, baseline=0.731748, hp_baseline=0.798789; paired comparisons {'hp_baseline_minus_hp': {'delta': 0.009204001087991576, 'ci95': [0.0010550724856905809, 0.01780254102481402], 'rescued': 51, 'harmed': 27, 'agreement': 0.9529467680608364, 'error_correlation': 0.8853839820131377}}
- six_block: {'status': 'missing', 'available_folds': [1, 4]}

### mild_screen
- hp4_control: hp=0.792098, baseline=0.739037, hp_baseline=0.809674, perm=0.722172, hp_perm=0.802882, permblur=0.706510, hp_permblur=0.800871, mild=0.729800, hp_mild=0.801739; paired comparisons {'hp_baseline_minus_hp': {'delta': 0.017576220831555522, 'ci95': [-0.0020516652709521494, 0.03538027862508331], 'rescued': 17, 'harmed': 7, 'agreement': 0.940952380952381, 'error_correlation': 0.8556519317217394}, 'hp_perm_minus_hp': {'delta': 0.010784414119462182, 'ci95': [-0.007622917405353038, 0.02924519351185369], 'rescued': 15, 'harmed': 7, 'agreement': 0.9447619047619048, 'error_correlation': 0.8681995459439188}, 'hp_perm_minus_hp_baseline': {'delta': -0.00679180671209334, 'ci95': [-0.025303384715689263, 0.011464207683334051], 'rescued': 9, 'harmed': 11, 'agreement': 0.96, 'error_correlation': 0.8746118103069562}, 'hp_permblur_minus_hp': {'delta': 0.008773800145481236, 'ci95': [-0.00872925361621509, 0.02566670947848902], 'rescued': 14, 'harmed': 6, 'agreement': 0.9485714285714286, 'error_correlation': 0.8802876134544753}, 'hp_permblur_minus_hp_baseline': {'delta': -0.008802420686074286, 'ci95': [-0.024882931529272834, 0.007727122978718713], 'rescued': 7, 'harmed': 9, 'agreement': 0.9638095238095238, 'error_correlation': 0.8997051895681605}, 'hp_mild_minus_hp': {'delta': 0.009641415245282836, 'ci95': [-0.009144894301867146, 0.02731150698803878], 'rescued': 15, 'harmed': 7, 'agreement': 0.9466666666666667, 'error_correlation': 0.8681995459439188}, 'hp_mild_minus_hp_baseline': {'delta': -0.007934805586272686, 'ci95': [-0.02490412977766704, 0.00890100891800108], 'rescued': 8, 'harmed': 10, 'agreement': 0.96, 'error_correlation': 0.8871584999375584}}
- six_block: hp=0.833884, baseline=0.739037, hp_baseline=0.842643, perm=0.722172, hp_perm=0.834342, permblur=0.706510, hp_permblur=0.836152, mild=0.729800, hp_mild=0.836351; paired comparisons {'hp_baseline_minus_hp': {'delta': 0.008758143766421811, 'ci95': [-0.007483390643763149, 0.025786605607079], 'rescued': 14, 'harmed': 8, 'agreement': 0.9561904761904761, 'error_correlation': 0.8418536007802465}, 'hp_perm_minus_hp': {'delta': 0.0004573839668844393, 'ci95': [-0.014847078804197476, 0.016109759761774808], 'rescued': 10, 'harmed': 8, 'agreement': 0.9619047619047619, 'error_correlation': 0.8725400494562504}, 'hp_perm_minus_hp_baseline': {'delta': -0.008300759799537372, 'ci95': [-0.02058070640386003, 0.003350355330329751], 'rescued': 3, 'harmed': 7, 'agreement': 0.979047619047619, 'error_correlation': 0.9274137201538439}, 'hp_permblur_minus_hp': {'delta': 0.0022676053580230615, 'ci95': [-0.014681258226076705, 0.019146787690108635], 'rescued': 12, 'harmed': 9, 'agreement': 0.9580952380952381, 'error_correlation': 0.8506721499172207}, 'hp_permblur_minus_hp_baseline': {'delta': -0.006490538408398749, 'ci95': [-0.016410984734846118, 0.0019021397540024906], 'rescued': 1, 'harmed': 4, 'agreement': 0.9904761904761905, 'error_correlation': 0.9635554601985977}, 'hp_mild_minus_hp': {'delta': 0.0024665014663792784, 'ci95': [-0.013028266879016407, 0.01887147291931973], 'rescued': 11, 'harmed': 8, 'agreement': 0.9619047619047619, 'error_correlation': 0.864915584096986}, 'hp_mild_minus_hp_baseline': {'delta': -0.0062916423000425326, 'ci95': [-0.018319274365736722, 0.0048425087258755235], 'rescued': 3, 'harmed': 6, 'agreement': 0.9828571428571429, 'error_correlation': 0.9342060394162665}}

### screening
- hp4_control: hp=0.792098, baseline=0.739037, hp_baseline=0.809674, perm=0.722172, hp_perm=0.802882, permblur=0.706510, hp_permblur=0.800871; paired comparisons {'hp_baseline_minus_hp': {'delta': 0.017576220831555522, 'ci95': [-0.0020516652709521494, 0.03538027862508331], 'rescued': 17, 'harmed': 7, 'agreement': 0.940952380952381, 'error_correlation': 0.8556519317217394}, 'hp_perm_minus_hp': {'delta': 0.010784414119462182, 'ci95': [-0.007622917405353038, 0.02924519351185369], 'rescued': 15, 'harmed': 7, 'agreement': 0.9447619047619048, 'error_correlation': 0.8681995459439188}, 'hp_perm_minus_hp_baseline': {'delta': -0.00679180671209334, 'ci95': [-0.025303384715689263, 0.011464207683334051], 'rescued': 9, 'harmed': 11, 'agreement': 0.96, 'error_correlation': 0.8746118103069562}, 'hp_permblur_minus_hp': {'delta': 0.008773800145481236, 'ci95': [-0.00872925361621509, 0.02566670947848902], 'rescued': 14, 'harmed': 6, 'agreement': 0.9485714285714286, 'error_correlation': 0.8802876134544753}, 'hp_permblur_minus_hp_baseline': {'delta': -0.008802420686074286, 'ci95': [-0.024882931529272834, 0.007727122978718713], 'rescued': 7, 'harmed': 9, 'agreement': 0.9638095238095238, 'error_correlation': 0.8997051895681605}}
- six_block: hp=0.833884, baseline=0.739037, hp_baseline=0.842643, perm=0.722172, hp_perm=0.834342, permblur=0.706510, hp_permblur=0.836152; paired comparisons {'hp_baseline_minus_hp': {'delta': 0.008758143766421811, 'ci95': [-0.007483390643763149, 0.025786605607079], 'rescued': 14, 'harmed': 8, 'agreement': 0.9561904761904761, 'error_correlation': 0.8418536007802465}, 'hp_perm_minus_hp': {'delta': 0.0004573839668844393, 'ci95': [-0.014847078804197476, 0.016109759761774808], 'rescued': 10, 'harmed': 8, 'agreement': 0.9619047619047619, 'error_correlation': 0.8725400494562504}, 'hp_perm_minus_hp_baseline': {'delta': -0.008300759799537372, 'ci95': [-0.02058070640386003, 0.003350355330329751], 'rescued': 3, 'harmed': 7, 'agreement': 0.979047619047619, 'error_correlation': 0.9274137201538439}, 'hp_permblur_minus_hp': {'delta': 0.0022676053580230615, 'ci95': [-0.014681258226076705, 0.019146787690108635], 'rescued': 12, 'harmed': 9, 'agreement': 0.9580952380952381, 'error_correlation': 0.8506721499172207}, 'hp_permblur_minus_hp_baseline': {'delta': -0.006490538408398749, 'ci95': [-0.016410984734846118, 0.0019021397540024906], 'rescued': 1, 'harmed': 4, 'agreement': 0.9904761904761905, 'error_correlation': 0.9635554601985977}}

## Promotion and stopping decisions

### decision.json
```json
{"candidate":"logpolar","capacity_control":"cart_control","runner":"train_strict","selection":"predeclared training-side gate, spatial fallback only if primary gate fails"}

```

### mild_gate.json
```json
{
  "selected": null,
  "arms": {
    "perm": {
      "promote": false,
      "checks": {
        "clean": false,
        "macro": false,
        "minority": false,
        "nll": true,
        "ece": true,
        "runtime": true,
        "mix": true,
        "perm": true,
        "compatible_hp": false
      },
      "class_deltas": {
        "0": -0.2649450023912004,
        "1": -0.01740812379110246,
        "2": 0.015992405433036372,
        "3": -0.022984126984126996,
        "5": 0.0576923076923076,
        "6": -0.027279369976455303,
        "7": -0.006863417982155062,
        "8": 0.0,
        "9": 0.021173623714458634
      },
      "hp_deltas": {
        "hp4_control": -0.00679180671209334,
        "six_block": -0.008300759799537372
      }
    },
    "permblur": {
      "promote": false,
      "checks": {
        "clean": false,
        "macro": false,
        "minority": true,
        "nll": true,
        "ece": true,
        "runtime": true,
        "strong": true,
        "perm": false,
        "mix": true,
        "absolute_mix": true,
        "absolute_perm": true,
        "absolute_clean": false,
        "absolute_macro": false,
        "compatible_hp": false
      },
      "class_deltas": {
        "0": -0.04878048780487805,
        "1": -0.011483253588516762,
        "2": -0.01751662971175172,
        "3": -0.0047988187523071435,
        "5": -0.04608454608454604,
        "6": 0.017699115044247704,
        "7": -0.010638297872340496,
        "8": -0.00952380952380949,
        "9": -0.03204150137320727
      },
      "hp_deltas": {
        "hp4_control": -0.008802420686074286,
        "six_block": -0.006490538408398749
      }
    },
    "mild": {
      "promote": false,
      "checks": {
        "clean": true,
        "macro": true,
        "minority": true,
        "nll": true,
        "ece": true,
        "runtime": true,
        "strong": true,
        "perm": true,
        "mix": true,
        "absolute_mix": true,
        "absolute_perm": true,
        "absolute_clean": false,
        "absolute_macro": false,
        "compatible_hp": false
      },
      "class_deltas": {
        "0": -0.04878048780487805,
        "1": 0.012727272727272698,
        "2": -0.014504257468610171,
        "3": 0.05611798525184353,
        "5": -0.006959706959706935,
        "6": 0.0,
        "7": -0.003889270189887939,
        "8": 0.04440877474585336,
        "9": 0.006896551724137945
      },
      "hp_deltas": {
        "hp4_control": -0.007934805586272686,
        "six_block": -0.0062916423000425326
      }
    }
  },
  "mild_trigger": true,
  "scope": "fold4 exploratory; optional HP guard only when compatible files present; no CI-based equivalence claim"
}
```

### screen_gate.json
```json
{
  "selected": null,
  "arms": {
    "perm": {
      "promote": false,
      "checks": {
        "clean": false,
        "macro": false,
        "minority": false,
        "nll": true,
        "ece": true,
        "runtime": true,
        "mix": true,
        "perm": true,
        "compatible_hp": false
      },
      "class_deltas": {
        "0": -0.2649450023912004,
        "1": -0.01740812379110246,
        "2": 0.015992405433036372,
        "3": -0.022984126984126996,
        "5": 0.0576923076923076,
        "6": -0.027279369976455303,
        "7": -0.006863417982155062,
        "8": 0.0,
        "9": 0.021173623714458634
      },
      "hp_deltas": {
        "hp4_control": -0.00679180671209334,
        "six_block": -0.008300759799537372
      }
    },
    "permblur": {
      "promote": false,
      "checks": {
        "clean": false,
        "macro": false,
        "minority": true,
        "nll": true,
        "ece": true,
        "runtime": true,
        "strong": true,
        "perm": false,
        "mix": true,
        "absolute_mix": true,
        "absolute_perm": true,
        "absolute_clean": false,
        "absolute_macro": false,
        "compatible_hp": false
      },
      "class_deltas": {
        "0": -0.04878048780487805,
        "1": -0.011483253588516762,
        "2": -0.01751662971175172,
        "3": -0.0047988187523071435,
        "5": -0.04608454608454604,
        "6": 0.017699115044247704,
        "7": -0.010638297872340496,
        "8": -0.00952380952380949,
        "9": -0.03204150137320727
      },
      "hp_deltas": {
        "hp4_control": -0.008802420686074286,
        "six_block": -0.006490538408398749
      }
    }
  },
  "mild_trigger": true,
  "scope": "fold4 exploratory; optional HP guard only when compatible files present; no CI-based equivalence claim"
}
```

## Independent AI review and technical failures
Reviews are bounded read-only; availability is noncritical. Exact prompts, CLI, exits and output in reviews/. Technical failures/retry/skip records in decision_log.jsonl and experiment_registry.json. Source and epoch checkpoint integrity is rechecked before reporting completion.

## Recommendations, limitations and final-training recipe
Only a complete strict OOF policy passing frozen confirmation and compatible ensemble safeguards can be recommended for separate final-fit authorization. If dependencies missing, standalone conclusions remain valid but heterogeneous readiness pending. No final training or competition inference. If a policy fails, keep its negative evidence; no broad grid or logpolar revisit. No claims that robustness benchmarks reproduce real competition distribution. Single seed42 exploratory comparison does not establish seed variance reduction. Morphology and calibration checks are descriptive; class support matters.

## Reproduction
From X58 project root, use PATH=/home/andre/.local/bin:$PATH and UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv; uv run --locked --no-sync python <wave5>/src/qualify.py; robust_fit.py qualify; robust_fit.py <policy> <fold> <seed>; bench.py bench <fold> <seed> <policies>; bench.py analyze <tag> <comma folds> <seed> <policies>; ensemble.py <tag> <comma folds> <seed> <policies>; controller.py. Outputs immutable once complete; resume from last atomic epoch only; existing Wave4 paths verified, no modification.

## Artifacts and review record
/home/andre/AN2DL-X58/outputs/runs/x58/wave5_overnight_robustness_20261126
Full per-condition metrics, probability CSVs, training membership, checkpoint hashes and provenance under runs/ and metrics/. Exact protocol in configs/protocol.json; source hashes in transfer manifests. Model assistance GPT-6.2; actual independent CLI reviewer identity recorded only if available.



### Wave 6 morphology recovery — 2026-11-27

# X58 Wave 6 — Morphological failure and complementary recovery

Milestone final · 2026-11-27T08:04:44.806611+00:00

## Executive summary and prior evidence
Wave5 corruption policies strongly improved robustness but collapsed class0. Wave3 KD and Wave4 logpolar remain rejected. All four Wave5 checkpoints and all frozen benchmark conditions verified, strict 2104 images / 2097 groups, fold0 locked. The primary 50/50 original/mild dual CNN passes exploratory fold4 recovery screening. This is not promotion of the mild model as a standalone classifier.

## Baseline audit and output failure
Matched architecture 584170 parameters, seed43, 80 epochs, 2000 optimizer updates, 126320 fold4 exposures. Native 256px blur then permutation/noise normalization/asinh/box resize; cached permutation shortcut qualified in Wave5. Original training histories retain only aggregate metrics and final checkpoints, so onset of collapse not established.
| Arm | Clean F1 | Class0 F1 | Class0 predicted n | Recall | Mean p0 | Rank | Top3 | Absorbed by class7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.739037 | 0.313725 | 16 | 0.22857 | 0.22279 | 2.543 | 30 | 15 |
| perm | 0.722172 | 0.048780 | 6 | 0.02857 | 0.14929 | 2.829 | 28 | 18 |
| permblur | 0.706510 | 0.000000 | 2 | 0.00000 | 0.13682 | 3.057 | 26 | 21 |
| mild | 0.729800 | 0.000000 | 1 | 0.00000 | 0.15278 | 2.829 | 29 | 21 |

## Fixed clean/robust mixtures
| Candidate | Clean | Macro | Class0 | Perm mean | Strong blur | Mixed | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| mild_0.00 | 0.739037 | 0.712399 | 0.313725 | 0.602611 | 0.352394 | 0.578540 | 0.060948 |
| mild_0.25 | 0.739526 | 0.715596 | 0.280000 | 0.659260 | 0.450223 | 0.616708 | 0.081769 |
| mild_0.50 | 0.738761 | 0.716169 | 0.291667 | 0.710487 | 0.651952 | 0.698313 | 0.088491 |
| mild_0.75 | 0.730409 | 0.702469 | 0.102564 | 0.721900 | 0.708345 | 0.704536 | 0.099348 |
| mild_1.00 | 0.729800 | 0.696705 | 0.000000 | 0.720426 | 0.710522 | 0.704886 | 0.092207 |

Only predeclared primary equal dual candidate is promoted to confirmation, all other weights descriptive. Both backbones use 584170 parameters; dual doubles encoder compute/storage, not an efficiency improvement. Paired CI conditional on fitted models; no equivalence inference.
## HP6 complementarity
HP6 strict OOF 0.816131; original X58 0.731748; fixed HP6/original equal OOF 0.824357. HP6 final public .8250 team-reported, not used for decisions.
Astra independently reports 60/20/20 HP6/original X58/Dell perm OOF .823290. Astra found p0 suppression on blue disturbed examples and partial ranking degradation; legitimate astrophysical versus acquisition colour dependence unresolved. Dell Wave9 permutation benefited pretrained model; architecture/initialization/capacity confounded, no causal conclusion.
- hp6 fold4: 0.833884
- hp6_original fold4: 0.842643
- hp6_robust fold4: 0.836351
- hp6_dual fold4: 0.838927
- hp6_60_dual fold4: 0.840986

## Frozen representations and classification head
Matched training-side fitted standardizer + unweighted multinomial LR; binary 0/7 probe restricted to those two classes (diagnostic, not deployable correction). Training features in-sample; fold4 exploratory.
- baseline: {'6': {'pair_auc': 0.69199, 'weighted_f1': 0.33825, 'class0_f1': 0.0}, '13': {'pair_auc': 0.72787, 'weighted_f1': 0.49032, 'class0_f1': 0.21739}, '20': {'pair_auc': 0.81707, 'weighted_f1': 0.71334, 'class0_f1': 0.37288}, '27': {'pair_auc': 0.85436, 'weighted_f1': 0.72765, 'class0_f1': 0.34667}}
- perm: {'6': {'pair_auc': 0.65889, 'weighted_f1': 0.33294, 'class0_f1': 0.10811}, '13': {'pair_auc': 0.68362, 'weighted_f1': 0.45814, 'class0_f1': 0.14286}, '20': {'pair_auc': 0.74634, 'weighted_f1': 0.67269, 'class0_f1': 0.19355}, '27': {'pair_auc': 0.83659, 'weighted_f1': 0.73026, 'class0_f1': 0.23529}}
- permblur: {'6': {'pair_auc': 0.66272, 'weighted_f1': 0.31939, 'class0_f1': 0.05405}, '13': {'pair_auc': 0.72787, 'weighted_f1': 0.44181, 'class0_f1': 0.09756}, '20': {'pair_auc': 0.7446, 'weighted_f1': 0.68704, 'class0_f1': 0.04167}, '27': {'pair_auc': 0.80697, 'weighted_f1': 0.72256, 'class0_f1': 0.2069}}
- mild: {'6': {'pair_auc': 0.70418, 'weighted_f1': 0.30991, 'class0_f1': 0.05556}, '13': {'pair_auc': 0.70592, 'weighted_f1': 0.4735, 'class0_f1': 0.04878}, '20': {'pair_auc': 0.79024, 'weighted_f1': 0.69663, 'class0_f1': 0.21053}, '27': {'pair_auc': 0.81812, 'weighted_f1': 0.75026, 'class0_f1': 0.22857}}

## Colour and structural proxies
{'probes': {'colour': {'pair_auc': 0.6641086186540732, 'pair_ap': 0.44542077636297683}, 'structure': {'pair_auc': 0.6589644122111655, 'pair_ap': 0.41894718215048943}, 'combined': {'pair_auc': 0.6794147411030527, 'pair_ap': 0.42870344853202624}}, 'blur_medians': {'0': {'energy075': 1.0961103233633784, 'energy15': 1.048763346212651, 'asym075': -0.04588046831152032, 'asym15': -0.0911799209641957}, '1': {'energy075': 1.118247073839553, 'energy15': 1.0614218307638765, 'asym075': -0.04616867038128225, 'asym15': -0.09474548959637552}, '2': {'energy075': 1.109698469100455, 'energy15': 1.064225557239118, 'asym075': -0.06645469861454312, 'asym15': -0.13373233928793304}, '3': {'energy075': 1.0870324436330796, 'energy15': 1.0427496045795734, 'asym075': -0.0502888761126401, 'asym15': -0.11037716559810729}, '4': {'energy075': 1.0884221394049245, 'energy15': 1.0460131154285053, 'asym075': -0.03265170520495764, 'asym15': -0.06620027517456106}, '5': {'energy075': 1.0923304620878407, 'energy15': 1.0666464794801962, 'asym075': -0.05007816321219777, 'asym15': -0.09570036858580028}, '6': {'energy075': 1.1042611674254388, 'energy15': 1.0701934123097097, 'asym075': -0.047185389673711, 'asym15': -0.09208913091260551}, '7': {'energy075': 1.0933743761217305, 'energy15': 1.050021422352508, 'asym075': -0.04893396930054833, 'asym15': -0.09781004805005389}, '8': {'energy075': 1.072913355958867, 'energy15': 1.0275234280006171, 'asym075': -0.0495890240430622, 'asym15': -0.09963790156487212}, '9': {'energy075': 1.1281178257500613, 'energy15': 1.0907925460308465, 'asym075': -0.04515438314228515, 'asym15': -0.0926625153408519}}, 'scope': 'strict training-side folds1–3; descriptive proxies, not physical morphology labels'}
No physical flux/PSF calibration; proxies do not establish causality.

## Independent raw signal and optimization audit
{'baseline': {'identity': {'auc': 0.8551603498542275, 'ap': 0.3556809734016966, 'p0_positive': 0.22278725800000002, 'p0_negative': 0.0604208792106245, 'true_positive': 8}, 'perm_BGR': {'auc': 0.577667638483965, 'ap': 0.0851975908800747, 'p0_positive': 0.10909394031428572, 'p0_negative': 0.0932437606482245, 'true_positive': 2}, 'grayscale': {'auc': 0.6460641399416909, 'ap': 0.1002868689108523, 'p0_positive': 0.045548702298857144, 'p0_negative': 0.043699405009959176, 'true_positive': 0}, 'blur_1.5': {'auc': 0.700466472303207, 'ap': 0.19070544883697946, 'p0_positive': 0.13984837131714287, 'p0_negative': 0.06784380021180816, 'true_positive': 2}, 'color_assoc': {'rho': -0.5890756302521009, 'p0_blue_half': 0.26745079416666667, 'p0_red_half': 0.175496455}}, 'perm': {'identity': {'auc': 0.8172011661807581, 'ap': 0.25840645825873626, 'p0_positive': 0.14928962754285713, 'p0_negative': 0.06058518371536734, 'true_positive': 1}, 'perm_BGR': {'auc': 0.8095626822157436, 'ap': 0.22482769850027137, 'p0_positive': 0.13854232922857143, 'p0_negative': 0.05883600847693878, 'true_positive': 1}, 'grayscale': {'auc': 0.7546355685131195, 'ap': 0.16790375321037443, 'p0_positive': 0.11571111979999998, 'p0_negative': 0.055863626989163265, 'true_positive': 3}, 'blur_1.5': {'auc': 0.6984256559766764, 'ap': 0.14976435905110844, 'p0_positive': 0.10818792549714287, 'p0_negative': 0.06094352770459592, 'true_positive': 0}, 'color_assoc': {'rho': -0.37366946778711485, 'p0_blue_half': 0.16073466633333333, 'p0_red_half': 0.13717135117647059}}, 'permblur': {'identity': {'auc': 0.8089212827988338, 'ap': 0.25063856811606633, 'p0_positive': 0.136819677, 'p0_negative': 0.06044230512989796, 'true_positive': 0}, 'perm_BGR': {'auc': 0.8077551020408162, 'ap': 0.24994352803970832, 'p0_positive': 0.13276907722857145, 'p0_negative': 0.06043849194632652, 'true_positive': 0}, 'grayscale': {'auc': 0.7617492711370263, 'ap': 0.18799925621693664, 'p0_positive': 0.12448080374285712, 'p0_negative': 0.06041351455102041, 'true_positive': 1}, 'blur_1.5': {'auc': 0.7997084548104957, 'ap': 0.2752218928045507, 'p0_positive': 0.12654013320000002, 'p0_negative': 0.05508055608497959, 'true_positive': 0}, 'color_assoc': {'rho': -0.3633053221288516, 'p0_blue_half': 0.15363933166666668, 'p0_red_half': 0.11901063088235295}}, 'mild': {'identity': {'auc': 0.8282215743440233, 'ap': 0.2918790056407617, 'p0_positive': 0.15277875071428576, 'p0_negative': 0.059658856280816325, 'true_positive': 0}, 'perm_BGR': {'auc': 0.8137026239067056, 'ap': 0.24717996685464944, 'p0_positive': 0.14463838905714282, 'p0_negative': 0.05983006870448979, 'true_positive': 0}, 'grayscale': {'auc': 0.745131195335277, 'ap': 0.1400521181695508, 'p0_positive': 0.09170751483714286, 'p0_negative': 0.050160006035510206, 'true_positive': 0}, 'blur_1.5': {'auc': 0.7856559766763848, 'ap': 0.29809980004974435, 'p0_positive': 0.11123916342857143, 'p0_negative': 0.04682353361316326, 'true_positive': 0}, 'color_assoc': {'rho': -0.4492997198879552, 'p0_blue_half': 0.17094268755555556, 'p0_red_half': 0.133546347}}}
Training raw medians (class-wise): {'0': {'raw_red_minus_blue': 1.254241943359375, 'raw_energy_retention_0.75': 0.5588981259341976, 'raw_highpass_corr_0.75': 0.8387888123800741, 'raw_energy_retention_1.5': 0.3614048852928189, 'raw_highpass_corr_1.5': 0.5627848252652617}, '1': {'raw_red_minus_blue': 3.5261688232421875, 'raw_energy_retention_0.75': 0.5472890903732166, 'raw_highpass_corr_0.75': 0.8263263141188374, 'raw_energy_retention_1.5': 0.3709416091583418, 'raw_highpass_corr_1.5': 0.5425389713545179}, '2': {'raw_red_minus_blue': 3.4986572265625, 'raw_energy_retention_0.75': 0.5564989124351765, 'raw_highpass_corr_0.75': 0.8302892048207777, 'raw_energy_retention_1.5': 0.3562143072755881, 'raw_highpass_corr_1.5': 0.5513169113507655}, '3': {'raw_red_minus_blue': 2.574432373046875, 'raw_energy_retention_0.75': 0.5764421906525807, 'raw_highpass_corr_0.75': 0.8591411249018532, 'raw_energy_retention_1.5': 0.3657540152969337, 'raw_highpass_corr_1.5': 0.5830378337998736}, '4': {'raw_red_minus_blue': 2.0974960327148438, 'raw_energy_retention_0.75': 0.5998392923986101, 'raw_highpass_corr_0.75': 0.8689940018503607, 'raw_energy_retention_1.5': 0.3854651400469789, 'raw_highpass_corr_1.5': 0.5997484272141792}, '5': {'raw_red_minus_blue': 1.8746261596679688, 'raw_energy_retention_0.75': 0.5874760230704228, 'raw_highpass_corr_0.75': 0.8649198339822552, 'raw_energy_retention_1.5': 0.3716456615496705, 'raw_highpass_corr_1.5': 0.593255191971638}, '6': {'raw_red_minus_blue': 1.1756744384765625, 'raw_energy_retention_0.75': 0.5664586313998835, 'raw_highpass_corr_0.75': 0.8373226269519666, 'raw_energy_retention_1.5': 0.36523920780618385, 'raw_highpass_corr_1.5': 0.5681260975234748}, '7': {'raw_red_minus_blue': 0.8330612182617188, 'raw_energy_retention_0.75': 0.5712368632091589, 'raw_highpass_corr_0.75': 0.846170633293097, 'raw_energy_retention_1.5': 0.3657527148413004, 'raw_highpass_corr_1.5': 0.5735871310812573}, '8': {'raw_red_minus_blue': 0.5816497802734375, 'raw_energy_retention_0.75': 0.5951662505464503, 'raw_highpass_corr_0.75': 0.8549675874566544, 'raw_energy_retention_1.5': 0.39529214440088156, 'raw_highpass_corr_1.5': 0.59097791577661}, '9': {'raw_red_minus_blue': 3.5235443115234375, 'raw_energy_retention_0.75': 0.5669786218306861, 'raw_highpass_corr_0.75': 0.828273979803899, 'raw_energy_retention_1.5': 0.3908516034494559, 'raw_highpass_corr_1.5': 0.5582690873316869}}
Training histories preserve aggregate loss/F1, not historical per-class trajectories; no claim of exact collapse onset. Raw high-pass retention separates image-space loss from noise normalization rescaling.

## Dell fixed corruption complementarity
| Condition | Dell + original | Dell + dual | Δ | paired CI |
|---|---:|---:|---:|---|
| identity | 0.780653 | 0.775890 | -0.004762 | [-0.018670094267659768, 0.00903547083648194] |
| perm_RBG | 0.749797 | 0.752184 | +0.002387 | [-0.01209574346555399, 0.017619954266591773] |
| perm_GRB | 0.766929 | 0.766352 | -0.000577 | [-0.013768052480321858, 0.012788756470401107] |
| perm_GBR | 0.712776 | 0.731258 | +0.018482 | [0.0022636907847916, 0.035353906893689814] |
| perm_BRG | 0.754638 | 0.765080 | +0.010442 | [-0.0053945612859043505, 0.02588262505476253] |
| perm_BGR | 0.707494 | 0.730840 | +0.023345 | [0.001927216165442439, 0.04480957800922798] |
| blur_1.5 | 0.643639 | 0.695882 | +0.052242 | [0.022762858658429537, 0.08152256473989342] |
| mixture_A | 0.718695 | 0.741244 | +0.022549 | [0.005787566091446367, 0.04148137954940501] |

## Per-image complementarity
{'identity': {'mild': {'agreement': 0.8457142857142858, 'rescued': 32, 'harmed': 28, 'error_correlation': 0.6950176905293368, 'class0_recall_delta_ci95': [-0.37142857142857144, -0.11428571428571428], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 8}, '1': {'support': 51, 'rescued': 5, 'harmed': 3}, '2': {'support': 77, 'rescued': 2, 'harmed': 1}, '3': {'support': 61, 'rescued': 3, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 6, 'harmed': 3}, '6': {'support': 56, 'rescued': 3, 'harmed': 3}, '7': {'support': 82, 'rescued': 6, 'harmed': 7}, '8': {'support': 45, 'rescued': 6, 'harmed': 2}, '9': {'support': 56, 'rescued': 1, 'harmed': 1}}}, 'dual': {'agreement': 0.9428571428571428, 'rescued': 13, 'harmed': 12, 'error_correlation': 0.8738249813559775, 'class0_recall_delta_ci95': [-0.08571428571428572, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 1}, '1': {'support': 51, 'rescued': 2, 'harmed': 2}, '2': {'support': 77, 'rescued': 2, 'harmed': 0}, '3': {'support': 61, 'rescued': 1, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 3, 'harmed': 2}, '6': {'support': 56, 'rescued': 1, 'harmed': 2}, '7': {'support': 82, 'rescued': 2, 'harmed': 4}, '8': {'support': 45, 'rescued': 2, 'harmed': 1}, '9': {'support': 56, 'rescued': 0, 'harmed': 0}}}}, 'perm_RBG': {'mild': {'agreement': 0.7238095238095238, 'rescued': 83, 'harmed': 32, 'error_correlation': 0.5027105781692313, 'class0_recall_delta_ci95': [-0.34285714285714286, -0.08571428571428572], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 7}, '1': {'support': 51, 'rescued': 10, 'harmed': 2}, '2': {'support': 77, 'rescued': 4, 'harmed': 1}, '3': {'support': 61, 'rescued': 7, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 1}, '5': {'support': 54, 'rescued': 9, 'harmed': 1}, '6': {'support': 56, 'rescued': 25, 'harmed': 2}, '7': {'support': 82, 'rescued': 6, 'harmed': 14}, '8': {'support': 45, 'rescued': 0, 'harmed': 4}, '9': {'support': 56, 'rescued': 22, 'harmed': 0}}}, 'dual': {'agreement': 0.8266666666666667, 'rescued': 61, 'harmed': 16, 'error_correlation': 0.6743008533036562, 'class0_recall_delta_ci95': [-0.3142857142857143, -0.05714285714285714], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 6}, '1': {'support': 51, 'rescued': 9, 'harmed': 2}, '2': {'support': 77, 'rescued': 5, 'harmed': 1}, '3': {'support': 61, 'rescued': 7, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 1}, '5': {'support': 54, 'rescued': 6, 'harmed': 1}, '6': {'support': 56, 'rescued': 18, 'harmed': 1}, '7': {'support': 82, 'rescued': 3, 'harmed': 3}, '8': {'support': 45, 'rescued': 0, 'harmed': 1}, '9': {'support': 56, 'rescued': 13, 'harmed': 0}}}}, 'perm_GRB': {'mild': {'agreement': 0.8095238095238095, 'rescued': 38, 'harmed': 38, 'error_correlation': 0.6154291001619246, 'class0_recall_delta_ci95': [-0.4857142857142857, -0.17142857142857143], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 11}, '1': {'support': 51, 'rescued': 3, 'harmed': 2}, '2': {'support': 77, 'rescued': 1, 'harmed': 1}, '3': {'support': 61, 'rescued': 2, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 4, 'harmed': 9}, '6': {'support': 56, 'rescued': 15, 'harmed': 0}, '7': {'support': 82, 'rescued': 7, 'harmed': 8}, '8': {'support': 45, 'rescued': 5, 'harmed': 3}, '9': {'support': 56, 'rescued': 1, 'harmed': 4}}}, 'dual': {'agreement': 0.8838095238095238, 'rescued': 27, 'harmed': 20, 'error_correlation': 0.758403361849352, 'class0_recall_delta_ci95': [-0.2857142857142857, -0.05714285714285714], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 6}, '1': {'support': 51, 'rescued': 3, 'harmed': 2}, '2': {'support': 77, 'rescued': 1, 'harmed': 0}, '3': {'support': 61, 'rescued': 0, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 3, 'harmed': 5}, '6': {'support': 56, 'rescued': 10, 'harmed': 0}, '7': {'support': 82, 'rescued': 6, 'harmed': 3}, '8': {'support': 45, 'rescued': 4, 'harmed': 1}, '9': {'support': 56, 'rescued': 0, 'harmed': 3}}}}, 'perm_GBR': {'mild': {'agreement': 0.6571428571428571, 'rescued': 119, 'harmed': 25, 'error_correlation': 0.4449304996695551, 'class0_recall_delta_ci95': [-0.08571428571428572, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 1}, '1': {'support': 51, 'rescued': 2, 'harmed': 7}, '2': {'support': 77, 'rescued': 4, 'harmed': 1}, '3': {'support': 61, 'rescued': 9, 'harmed': 0}, '4': {'support': 8, 'rescued': 1, 'harmed': 0}, '5': {'support': 54, 'rescued': 9, 'harmed': 3}, '6': {'support': 56, 'rescued': 36, 'harmed': 0}, '7': {'support': 82, 'rescued': 16, 'harmed': 7}, '8': {'support': 45, 'rescued': 27, 'harmed': 3}, '9': {'support': 56, 'rescued': 15, 'harmed': 3}}}, 'dual': {'agreement': 0.758095238095238, 'rescued': 89, 'harmed': 12, 'error_correlation': 0.6216786073051804, 'class0_recall_delta_ci95': [-0.08571428571428572, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 1}, '1': {'support': 51, 'rescued': 2, 'harmed': 3}, '2': {'support': 77, 'rescued': 2, 'harmed': 1}, '3': {'support': 61, 'rescued': 8, 'harmed': 0}, '4': {'support': 8, 'rescued': 1, 'harmed': 0}, '5': {'support': 54, 'rescued': 7, 'harmed': 2}, '6': {'support': 56, 'rescued': 25, 'harmed': 0}, '7': {'support': 82, 'rescued': 10, 'harmed': 3}, '8': {'support': 45, 'rescued': 21, 'harmed': 1}, '9': {'support': 56, 'rescued': 13, 'harmed': 1}}}}, 'perm_BRG': {'mild': {'agreement': 0.6533333333333333, 'rescued': 114, 'harmed': 31, 'error_correlation': 0.42714276256617356, 'class0_recall_delta_ci95': [-0.34285714285714286, -0.08571428571428572], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 7}, '1': {'support': 51, 'rescued': 10, 'harmed': 5}, '2': {'support': 77, 'rescued': 4, 'harmed': 0}, '3': {'support': 61, 'rescued': 5, 'harmed': 0}, '4': {'support': 8, 'rescued': 1, 'harmed': 2}, '5': {'support': 54, 'rescued': 13, 'harmed': 4}, '6': {'support': 56, 'rescued': 33, 'harmed': 0}, '7': {'support': 82, 'rescued': 13, 'harmed': 8}, '8': {'support': 45, 'rescued': 3, 'harmed': 4}, '9': {'support': 56, 'rescued': 32, 'harmed': 1}}}, 'dual': {'agreement': 0.7428571428571429, 'rescued': 90, 'harmed': 17, 'error_correlation': 0.5880978311249012, 'class0_recall_delta_ci95': [-0.2857142857142857, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 1, 'harmed': 6}, '1': {'support': 51, 'rescued': 7, 'harmed': 2}, '2': {'support': 77, 'rescued': 4, 'harmed': 0}, '3': {'support': 61, 'rescued': 3, 'harmed': 0}, '4': {'support': 8, 'rescued': 1, 'harmed': 1}, '5': {'support': 54, 'rescued': 9, 'harmed': 3}, '6': {'support': 56, 'rescued': 27, 'harmed': 0}, '7': {'support': 82, 'rescued': 10, 'harmed': 2}, '8': {'support': 45, 'rescued': 3, 'harmed': 2}, '9': {'support': 56, 'rescued': 25, 'harmed': 1}}}}, 'perm_BGR': {'mild': {'agreement': 0.6457142857142857, 'rescued': 118, 'harmed': 27, 'error_correlation': 0.440519103320696, 'class0_recall_delta_ci95': [-0.14285714285714285, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 2}, '1': {'support': 51, 'rescued': 3, 'harmed': 6}, '2': {'support': 77, 'rescued': 1, 'harmed': 1}, '3': {'support': 61, 'rescued': 6, 'harmed': 0}, '4': {'support': 8, 'rescued': 1, 'harmed': 0}, '5': {'support': 54, 'rescued': 9, 'harmed': 5}, '6': {'support': 56, 'rescued': 33, 'harmed': 2}, '7': {'support': 82, 'rescued': 22, 'harmed': 8}, '8': {'support': 45, 'rescued': 27, 'harmed': 1}, '9': {'support': 56, 'rescued': 16, 'harmed': 2}}}, 'dual': {'agreement': 0.7752380952380953, 'rescued': 85, 'harmed': 9, 'error_correlation': 0.6515813523617403, 'class0_recall_delta_ci95': [-0.14285714285714285, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 2}, '1': {'support': 51, 'rescued': 1, 'harmed': 1}, '2': {'support': 77, 'rescued': 1, 'harmed': 1}, '3': {'support': 61, 'rescued': 4, 'harmed': 0}, '4': {'support': 8, 'rescued': 1, 'harmed': 0}, '5': {'support': 54, 'rescued': 7, 'harmed': 2}, '6': {'support': 56, 'rescued': 26, 'harmed': 0}, '7': {'support': 82, 'rescued': 14, 'harmed': 3}, '8': {'support': 45, 'rescued': 19, 'harmed': 0}, '9': {'support': 56, 'rescued': 12, 'harmed': 0}}}}, 'blur_0.7': {'mild': {'agreement': 0.780952380952381, 'rescued': 58, 'harmed': 36, 'error_correlation': 0.5543070104556705, 'class0_recall_delta_ci95': [-0.2571428571428571, -0.02857142857142857], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 5}, '1': {'support': 51, 'rescued': 2, 'harmed': 5}, '2': {'support': 77, 'rescued': 15, 'harmed': 0}, '3': {'support': 61, 'rescued': 12, 'harmed': 0}, '4': {'support': 8, 'rescued': 3, 'harmed': 1}, '5': {'support': 54, 'rescued': 5, 'harmed': 2}, '6': {'support': 56, 'rescued': 3, 'harmed': 4}, '7': {'support': 82, 'rescued': 2, 'harmed': 11}, '8': {'support': 45, 'rescued': 1, 'harmed': 5}, '9': {'support': 56, 'rescued': 15, 'harmed': 3}}}, 'dual': {'agreement': 0.88, 'rescued': 36, 'harmed': 16, 'error_correlation': 0.7561450774864505, 'class0_recall_delta_ci95': [-0.17142857142857143, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 3}, '1': {'support': 51, 'rescued': 1, 'harmed': 2}, '2': {'support': 77, 'rescued': 11, 'harmed': 0}, '3': {'support': 61, 'rescued': 6, 'harmed': 0}, '4': {'support': 8, 'rescued': 3, 'harmed': 0}, '5': {'support': 54, 'rescued': 1, 'harmed': 2}, '6': {'support': 56, 'rescued': 2, 'harmed': 3}, '7': {'support': 82, 'rescued': 1, 'harmed': 3}, '8': {'support': 45, 'rescued': 1, 'harmed': 2}, '9': {'support': 56, 'rescued': 10, 'harmed': 1}}}}, 'blur_1.0': {'mild': {'agreement': 0.6095238095238096, 'rescued': 145, 'harmed': 31, 'error_correlation': 0.34594705348018273, 'class0_recall_delta_ci95': [-0.17142857142857143, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 3}, '1': {'support': 51, 'rescued': 4, 'harmed': 3}, '2': {'support': 77, 'rescued': 47, 'harmed': 0}, '3': {'support': 61, 'rescued': 34, 'harmed': 0}, '4': {'support': 8, 'rescued': 4, 'harmed': 1}, '5': {'support': 54, 'rescued': 8, 'harmed': 2}, '6': {'support': 56, 'rescued': 5, 'harmed': 4}, '7': {'support': 82, 'rescued': 3, 'harmed': 11}, '8': {'support': 45, 'rescued': 2, 'harmed': 6}, '9': {'support': 56, 'rescued': 38, 'harmed': 1}}}, 'dual': {'agreement': 0.7390476190476191, 'rescued': 109, 'harmed': 11, 'error_correlation': 0.5747315717072695, 'class0_recall_delta_ci95': [-0.14285714285714285, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 2}, '1': {'support': 51, 'rescued': 2, 'harmed': 1}, '2': {'support': 77, 'rescued': 40, 'harmed': 0}, '3': {'support': 61, 'rescued': 28, 'harmed': 0}, '4': {'support': 8, 'rescued': 3, 'harmed': 0}, '5': {'support': 54, 'rescued': 3, 'harmed': 2}, '6': {'support': 56, 'rescued': 4, 'harmed': 0}, '7': {'support': 82, 'rescued': 1, 'harmed': 3}, '8': {'support': 45, 'rescued': 2, 'harmed': 3}, '9': {'support': 56, 'rescued': 26, 'harmed': 0}}}}, 'blur_1.5': {'mild': {'agreement': 0.5257142857142857, 'rescued': 183, 'harmed': 30, 'error_correlation': 0.27739395149209567, 'class0_recall_delta_ci95': [-0.14285714285714285, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 2}, '1': {'support': 51, 'rescued': 5, 'harmed': 3}, '2': {'support': 77, 'rescued': 65, 'harmed': 0}, '3': {'support': 61, 'rescued': 42, 'harmed': 0}, '4': {'support': 8, 'rescued': 5, 'harmed': 0}, '5': {'support': 54, 'rescued': 7, 'harmed': 3}, '6': {'support': 56, 'rescued': 5, 'harmed': 4}, '7': {'support': 82, 'rescued': 9, 'harmed': 14}, '8': {'support': 45, 'rescued': 2, 'harmed': 4}, '9': {'support': 56, 'rescued': 43, 'harmed': 0}}}, 'dual': {'agreement': 0.6971428571428572, 'rescued': 130, 'harmed': 9, 'error_correlation': 0.5479453083873268, 'class0_recall_delta_ci95': [-0.14285714285714285, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 2}, '1': {'support': 51, 'rescued': 3, 'harmed': 1}, '2': {'support': 77, 'rescued': 52, 'harmed': 0}, '3': {'support': 61, 'rescued': 32, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 5, 'harmed': 1}, '6': {'support': 56, 'rescued': 3, 'harmed': 2}, '7': {'support': 82, 'rescued': 4, 'harmed': 2}, '8': {'support': 45, 'rescued': 1, 'harmed': 1}, '9': {'support': 56, 'rescued': 30, 'harmed': 0}}}}, 'mixture_A': {'mild': {'agreement': 0.6723809523809524, 'rescued': 109, 'harmed': 34, 'error_correlation': 0.43518484532033425, 'class0_recall_delta_ci95': [-0.2857142857142857, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 1, 'harmed': 6}, '1': {'support': 51, 'rescued': 5, 'harmed': 5}, '2': {'support': 77, 'rescued': 17, 'harmed': 1}, '3': {'support': 61, 'rescued': 15, 'harmed': 0}, '4': {'support': 8, 'rescued': 4, 'harmed': 1}, '5': {'support': 54, 'rescued': 5, 'harmed': 4}, '6': {'support': 56, 'rescued': 20, 'harmed': 3}, '7': {'support': 82, 'rescued': 11, 'harmed': 7}, '8': {'support': 45, 'rescued': 8, 'harmed': 4}, '9': {'support': 56, 'rescued': 23, 'harmed': 3}}}, 'dual': {'agreement': 0.7961904761904762, 'rescued': 80, 'harmed': 12, 'error_correlation': 0.6502877304748659, 'class0_recall_delta_ci95': [-0.2, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 3}, '1': {'support': 51, 'rescued': 4, 'harmed': 2}, '2': {'support': 77, 'rescued': 13, 'harmed': 1}, '3': {'support': 61, 'rescued': 12, 'harmed': 0}, '4': {'support': 8, 'rescued': 2, 'harmed': 0}, '5': {'support': 54, 'rescued': 4, 'harmed': 2}, '6': {'support': 56, 'rescued': 16, 'harmed': 0}, '7': {'support': 82, 'rescued': 9, 'harmed': 1}, '8': {'support': 45, 'rescued': 4, 'harmed': 1}, '9': {'support': 56, 'rescued': 16, 'harmed': 2}}}}, 'gain_0.6': {'mild': {'agreement': 0.8590476190476191, 'rescued': 30, 'harmed': 24, 'error_correlation': 0.7257509484003867, 'class0_recall_delta_ci95': [-0.37142857142857144, -0.11428571428571428], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 8}, '1': {'support': 51, 'rescued': 4, 'harmed': 1}, '2': {'support': 77, 'rescued': 2, 'harmed': 1}, '3': {'support': 61, 'rescued': 3, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 1}, '5': {'support': 54, 'rescued': 4, 'harmed': 2}, '6': {'support': 56, 'rescued': 4, 'harmed': 1}, '7': {'support': 82, 'rescued': 6, 'harmed': 7}, '8': {'support': 45, 'rescued': 4, 'harmed': 2}, '9': {'support': 56, 'rescued': 3, 'harmed': 1}}}, 'dual': {'agreement': 0.9428571428571428, 'rescued': 8, 'harmed': 15, 'error_correlation': 0.8872397922399426, 'class0_recall_delta_ci95': [-0.2571428571428571, -0.02857142857142857], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 5}, '1': {'support': 51, 'rescued': 1, 'harmed': 1}, '2': {'support': 77, 'rescued': 2, 'harmed': 0}, '3': {'support': 61, 'rescued': 1, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 0, 'harmed': 1}, '6': {'support': 56, 'rescued': 2, 'harmed': 1}, '7': {'support': 82, 'rescued': 0, 'harmed': 4}, '8': {'support': 45, 'rescued': 1, 'harmed': 2}, '9': {'support': 56, 'rescued': 1, 'harmed': 1}}}}, 'gain_1.5': {'mild': {'agreement': 0.6761904761904762, 'rescued': 82, 'harmed': 45, 'error_correlation': 0.5190687327681646, 'class0_recall_delta_ci95': [-0.2857142857142857, -0.05714285714285714], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 6}, '1': {'support': 51, 'rescued': 5, 'harmed': 7}, '2': {'support': 77, 'rescued': 18, 'harmed': 3}, '3': {'support': 61, 'rescued': 17, 'harmed': 4}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 2, 'harmed': 7}, '6': {'support': 56, 'rescued': 21, 'harmed': 0}, '7': {'support': 82, 'rescued': 8, 'harmed': 9}, '8': {'support': 45, 'rescued': 2, 'harmed': 5}, '9': {'support': 56, 'rescued': 9, 'harmed': 4}}}, 'dual': {'agreement': 0.8438095238095238, 'rescued': 44, 'harmed': 21, 'error_correlation': 0.7544772636765957, 'class0_recall_delta_ci95': [-0.2571428571428571, -0.02857142857142857], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 5}, '1': {'support': 51, 'rescued': 1, 'harmed': 3}, '2': {'support': 77, 'rescued': 13, 'harmed': 1}, '3': {'support': 61, 'rescued': 6, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 1, 'harmed': 4}, '6': {'support': 56, 'rescued': 12, 'harmed': 0}, '7': {'support': 82, 'rescued': 4, 'harmed': 5}, '8': {'support': 45, 'rescued': 2, 'harmed': 2}, '9': {'support': 56, 'rescued': 5, 'harmed': 1}}}}, 'noise_8': {'mild': {'agreement': 0.8590476190476191, 'rescued': 28, 'harmed': 26, 'error_correlation': 0.7281570625304189, 'class0_recall_delta_ci95': [-0.34285714285714286, -0.08571428571428572], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 7}, '1': {'support': 51, 'rescued': 4, 'harmed': 3}, '2': {'support': 77, 'rescued': 2, 'harmed': 1}, '3': {'support': 61, 'rescued': 4, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 1}, '5': {'support': 54, 'rescued': 3, 'harmed': 4}, '6': {'support': 56, 'rescued': 4, 'harmed': 1}, '7': {'support': 82, 'rescued': 6, 'harmed': 6}, '8': {'support': 45, 'rescued': 4, 'harmed': 2}, '9': {'support': 56, 'rescued': 1, 'harmed': 1}}}, 'dual': {'agreement': 0.9295238095238095, 'rescued': 16, 'harmed': 11, 'error_correlation': 0.8633251422128478, 'class0_recall_delta_ci95': [-0.2, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 3}, '1': {'support': 51, 'rescued': 1, 'harmed': 1}, '2': {'support': 77, 'rescued': 2, 'harmed': 0}, '3': {'support': 61, 'rescued': 3, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 3, 'harmed': 4}, '6': {'support': 56, 'rescued': 2, 'harmed': 0}, '7': {'support': 82, 'rescued': 3, 'harmed': 2}, '8': {'support': 45, 'rescued': 1, 'harmed': 0}, '9': {'support': 56, 'rescued': 1, 'harmed': 1}}}}, 'grayscale': {'mild': {'agreement': 0.5904761904761905, 'rescued': 102, 'harmed': 57, 'error_correlation': 0.3882274246561149, 'class0_recall_delta_ci95': [0.0, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 0}, '1': {'support': 51, 'rescued': 8, 'harmed': 3}, '2': {'support': 77, 'rescued': 8, 'harmed': 3}, '3': {'support': 61, 'rescued': 24, 'harmed': 1}, '4': {'support': 8, 'rescued': 2, 'harmed': 0}, '5': {'support': 54, 'rescued': 13, 'harmed': 2}, '6': {'support': 56, 'rescued': 9, 'harmed': 2}, '7': {'support': 82, 'rescued': 2, 'harmed': 41}, '8': {'support': 45, 'rescued': 10, 'harmed': 5}, '9': {'support': 56, 'rescued': 26, 'harmed': 0}}}, 'dual': {'agreement': 0.7828571428571428, 'rescued': 66, 'harmed': 22, 'error_correlation': 0.6680307592279889, 'class0_recall_delta_ci95': [0.0, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 0}, '1': {'support': 51, 'rescued': 2, 'harmed': 2}, '2': {'support': 77, 'rescued': 7, 'harmed': 2}, '3': {'support': 61, 'rescued': 13, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 10, 'harmed': 1}, '6': {'support': 56, 'rescued': 6, 'harmed': 0}, '7': {'support': 82, 'rescued': 0, 'harmed': 15}, '8': {'support': 45, 'rescued': 7, 'harmed': 2}, '9': {'support': 56, 'rescued': 21, 'harmed': 0}}}}, 'rotation90': {'mild': {'agreement': 0.8457142857142858, 'rescued': 32, 'harmed': 28, 'error_correlation': 0.6950176905293368, 'class0_recall_delta_ci95': [-0.37142857142857144, -0.11428571428571428], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 8}, '1': {'support': 51, 'rescued': 5, 'harmed': 3}, '2': {'support': 77, 'rescued': 2, 'harmed': 1}, '3': {'support': 61, 'rescued': 3, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 6, 'harmed': 3}, '6': {'support': 56, 'rescued': 3, 'harmed': 3}, '7': {'support': 82, 'rescued': 6, 'harmed': 7}, '8': {'support': 45, 'rescued': 6, 'harmed': 2}, '9': {'support': 56, 'rescued': 1, 'harmed': 1}}}, 'dual': {'agreement': 0.9428571428571428, 'rescued': 13, 'harmed': 12, 'error_correlation': 0.8738249813559775, 'class0_recall_delta_ci95': [-0.08571428571428572, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 1}, '1': {'support': 51, 'rescued': 2, 'harmed': 2}, '2': {'support': 77, 'rescued': 2, 'harmed': 0}, '3': {'support': 61, 'rescued': 1, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 3, 'harmed': 2}, '6': {'support': 56, 'rescued': 1, 'harmed': 2}, '7': {'support': 82, 'rescued': 2, 'harmed': 4}, '8': {'support': 45, 'rescued': 2, 'harmed': 1}, '9': {'support': 56, 'rescued': 0, 'harmed': 0}}}}, 'rotation180': {'mild': {'agreement': 0.8457142857142858, 'rescued': 32, 'harmed': 28, 'error_correlation': 0.6950176905293368, 'class0_recall_delta_ci95': [-0.37142857142857144, -0.11428571428571428], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 8}, '1': {'support': 51, 'rescued': 5, 'harmed': 3}, '2': {'support': 77, 'rescued': 2, 'harmed': 1}, '3': {'support': 61, 'rescued': 3, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 6, 'harmed': 3}, '6': {'support': 56, 'rescued': 3, 'harmed': 3}, '7': {'support': 82, 'rescued': 6, 'harmed': 7}, '8': {'support': 45, 'rescued': 6, 'harmed': 2}, '9': {'support': 56, 'rescued': 1, 'harmed': 1}}}, 'dual': {'agreement': 0.9428571428571428, 'rescued': 13, 'harmed': 12, 'error_correlation': 0.8738249813559775, 'class0_recall_delta_ci95': [-0.08571428571428572, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 1}, '1': {'support': 51, 'rescued': 2, 'harmed': 2}, '2': {'support': 77, 'rescued': 2, 'harmed': 0}, '3': {'support': 61, 'rescued': 1, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 3, 'harmed': 2}, '6': {'support': 56, 'rescued': 1, 'harmed': 2}, '7': {'support': 82, 'rescued': 2, 'harmed': 4}, '8': {'support': 45, 'rescued': 2, 'harmed': 1}, '9': {'support': 56, 'rescued': 0, 'harmed': 0}}}}, 'rotation270': {'mild': {'agreement': 0.8457142857142858, 'rescued': 32, 'harmed': 28, 'error_correlation': 0.6950176905293368, 'class0_recall_delta_ci95': [-0.37142857142857144, -0.11428571428571428], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 8}, '1': {'support': 51, 'rescued': 5, 'harmed': 3}, '2': {'support': 77, 'rescued': 2, 'harmed': 1}, '3': {'support': 61, 'rescued': 3, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 6, 'harmed': 3}, '6': {'support': 56, 'rescued': 3, 'harmed': 3}, '7': {'support': 82, 'rescued': 6, 'harmed': 7}, '8': {'support': 45, 'rescued': 6, 'harmed': 2}, '9': {'support': 56, 'rescued': 1, 'harmed': 1}}}, 'dual': {'agreement': 0.9428571428571428, 'rescued': 13, 'harmed': 12, 'error_correlation': 0.8738249813559775, 'class0_recall_delta_ci95': [-0.08571428571428572, 0.0], 'per_class': {'0': {'support': 35, 'rescued': 0, 'harmed': 1}, '1': {'support': 51, 'rescued': 2, 'harmed': 2}, '2': {'support': 77, 'rescued': 2, 'harmed': 0}, '3': {'support': 61, 'rescued': 1, 'harmed': 0}, '4': {'support': 8, 'rescued': 0, 'harmed': 0}, '5': {'support': 54, 'rescued': 3, 'harmed': 2}, '6': {'support': 56, 'rescued': 1, 'harmed': 2}, '7': {'support': 82, 'rescued': 2, 'harmed': 4}, '8': {'support': 45, 'rescued': 2, 'harmed': 1}, '9': {'support': 56, 'rescued': 0, 'harmed': 0}}}}}

## Matched head refit screening
{'promote': False, 'checks': {'clean': True, 'macro': True, 'class0_f1': False, 'class0_recall': True, 'minority': True, 'mixed': True, 'blur': True, 'nll': False, 'ece': False, 'hp': False}, 'hp_delta': -0.006244968428466224, 'paired': {'identity': {'delta_ci95': [-0.020874808556422337, 0.04342339649235696], 'class0_delta_ci95': [-0.23244578607535787, 0.0678007509358618]}, 'mixture_A': {'delta_ci95': [0.06756160869056163, 0.15626625583843048], 'class0_delta_ci95': [-0.11388472430451443, 0.20709869224925856]}, 'blur_1.5': {'delta_ci95': [0.26772089194689414, 0.3826699490489353], 'class0_delta_ci95': [-0.16666666666666666, 0.19047619047619047]}}}

## Technical issues and independent evidence
Wave5 supplemental process imported the historical Wave3 report.py because of sys.path precedence. Historical files untouched. Wave6 uses explicit unique w6_report.py and generates independent report from saved artifacts; no training rerun to fix reporting. Initial Wave6 NumPy bool JSON error fixed by converting gate booleans to Python bool. Initial packaging mistakenly filtered the absolute outputs/runs prefix; preserved but not delivered, corrected relative-path filter in initial_verified bundle. Astra report and selected source hashes preserved in cross_machine/.
## Reproduction and limitations
Use existing pinned uv environment: export PATH=/home/andre/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=/home/andre/AN2DL-Challenge-2026/.venv; uv run --locked --no-sync python <wave6>/src/w6_audit.py; w6_hp.py; w6_features.py; w6_colour.py; w6_confirm.py fit <fold> <stop_epoch_seconds>; w6_confirm.py <tag> <folds>; w6_report.py <stage>. Wrapper redirects original Wave5 output and cutoff only; copied recipe, sources and qualification preserved. No competition fit/inference, external data, label edits, fold0, upload, commit or push. Strict clean HP corruption matrices not available; only clean HP ensembles. No new class weighting or broad augmentation search.
## Status
{'utc': '2026-11-27T08:04:41.237158+00:00', 'phase': 'report_final', 'deadline_epoch': 1795781691.1128128, 'resources': {'utc': '2026-11-27T08:04:41.583472+00:00', 'gpu_util': 0, 'gpu_mib': 0, 'gpu_total_mib': 4096, 'gpu_temp': 42, 'free_gib': 308.0358467102051, 'load': [0.48388671875, 1.06201171875, 1.19482421875], 'host_mem_available_kib': 10130948}, 'active': 'report_final'}


### Wave 6 corrected pooled analysis — 2026-11-27

Replayed all completed fold predictions with the correct CLI arguments; no training or inference repeated. The original final milestone is retained, and corrected_oof contains the repaired report and matrices. The previous controller exit code zero masked five failed analysis steps; the tracked controller now supplies the correct arguments and requires the pooled result.

| Candidate | Clean weighted F1 | Macro F1 | Class 0 F1 | Strong blur F1 | Mixed F1 |
|---|---:|---:|---:|---:|---:|
| baseline | 0.731748 | 0.707276 | 0.240838 | 0.420041 | 0.580955 |
| mild | 0.733733 | 0.707957 | 0.102564 | 0.698384 | 0.696575 |
| dual | 0.745910 | 0.725519 | 0.208092 | 0.655712 | 0.688223 |
| hp6 | 0.816131 | 0.803430 | 0.427984 | — | — |
| hp6_original | 0.824357 | 0.808180 | 0.438596 | — | — |
| hp6_mild | 0.821965 | 0.806054 | 0.417778 | — | — |
| hp6_dual | 0.821834 | 0.808693 | 0.429825 | — | — |
| hp6_60_dual | 0.825146 | 0.812359 | 0.429825 | — | — |

All frozen pooled promotion checks passed for equal original/mild probabilities. Confirmation folds 1–3 only: 0.748209 versus 0.729186.
Paired group-bootstrap intervals for dual minus original: clean [0.003338958522627655, 0.02473541768627806], strong blur [0.21555627687388185, 0.2558298723138181], mixed [0.09026911422095306, 0.12455367846479366].
Class 0 remains weaker than baseline (18/133 versus 23/133 correct); aggregate gate passing does not establish equivalence. HP6 equal-family mixture loses 0.002523 clean F1 relative to original; 60/20/20 is exploratory and not proven superior. HP corrupted predictions unavailable. Two CNN evaluations, not a compute saving. Binary probe was unweighted despite the protocol wording. No matched two-original-seed strict control. No final fit or competition inference authorized.

Sources and frozen policies: src/x58/wave5 and src/x58/wave6. Large artifacts remain in the private research output directories. Wave 4 notebook Git copy omits the embedded raw-image gallery; complete executed gallery remains in the local research bundle. AI assistance: GPT-6.2, independent Codex/Sol reviews and Astra evidence as recorded in the private reports.


### Wave 7 — final dual CNN models and low-dose permutation — 2026-11-27

- **Final fits (user-authorised):**
  - Original and mild-blur Shared C4, seed 43, 80 epochs, on HP6's 2,979-image manifest (sha dd19cf…, byte-identical, six conflict images excluded, fold 0 training-only).
  - Code: `src/x58/independent_v2_dual/run.py`, which imports the Wave 5 loop and policies unchanged.
  - Outputs in `outputs/runs/x58/independent_submission_v2_dual_20261127/`, all 14,736-row matrices validated:
    - original: submission 9c4ebccd…
    - mild: submission f8119cd0…
    - dual (0.5/0.5): submission 43823f28…
  - Deterministic reruns, max Δ 0. The independent verifier `verify_artifacts.py` reported PASS. Nothing uploaded.
- **Dell:** 43/43 hashes OK. Fixed candidates X1–X4 are built in `received_independent_submission_v2_dual_20261127/competition_candidates` (X4 exploratory). S1–S3 unchanged.
- **Low-dose study (dev only):** p=0.125 permutation, strict fold-4 screen in `outputs/runs/x58/wave7_low_dose_robustness_20261127/`. Gate frozen beforehand. **FAIL.**
  - Losses: clean −0.0126, macro −0.0228, class-0 F1 0.314→0.186, HP6 ensemble −0.0058.
  - Gain: permutation +0.087.
  - Class-0 vs class-7 AUROC 0.835 vs 0.853. Class-0 recall was highest at the epoch-40 snapshot (11/35), then 7 images drifted 0→7 by epoch 60.
  - The Codex read-only review confirmed the gate. No confirmation runs; permutation exploration stopped.
- **Next (not run):** a second mild seed; a matched original-control snapshot run to test whether the epoch-40 class-0 peak is generic.
- **AI assistance:** Claude Opus 5.5 (execution), Codex gpt-6.2-sol (independent read-only review).


### Wave 8 — acquisition-invariant residual C4-equivariant CNN — 2026-11-27/28

- **Scope:** development only (strict folds 1–4, fold 0 locked, no test, no Kaggle), seed 43, random init, Wave 4 `train_strict` recipe replicated.
  - Directory: `outputs/runs/x58/wave8_acquisition_invariant_equivariance_20261127/`; full write-up in its `REPORT.md`.
  - Protocol frozen 22:08 UTC before any outcome. Two labelled addenda were frozen after the fold-4 screen but before any fold 1–3 data.
- **Reproduction:** a same-recipe rerun of the archived Shared C4/N0 fold-4 baseline gave 0.7274 vs 0.7390 (CUDA nondeterminism, argmax agreement 0.92). Archived controls were not reused; A was retrained on folds 1–3.
- **Stage A:** new N2 normaliser = white-equivalent low-frequency noise (8×8 block-difference MAD in the border ring).
  - Blur σ0.7 denominator ratio: N2 .93 vs N0 .63; N1 (imgform k̂) .98.
  - N2 is mode-uniform (A/B/C .94/.93/.93) and colour-preserving (class-0 |ΔR−B| .012 vs .075).
  - Inference-only N1 on N0 checkpoints is a partial but not uniformly safe fix (fold 3, σ1.0: −.154). N2 needs retraining.
- **New architecture:** ResGC4 (`src/gcnn.py`), 602,074 parameters.
  - Built on the existing `LiftC4`/`GroupConvC4`/`GroupBN`; adds 1×1 group-conv skips, residual blocks, and anti-aliased C4-exact downsampling (max3 s1 → [1,3,3,1]² blur s2).
  - FP64 equivariance ≤1e-15; 90% of Shared C4 training speed.
- **Fold-4 factorial screen (frozen gates): B, C, D all FAIL.**
  - B (Shared C4/N2): no blur benefit (+.004).
  - C (ResGC4/N0): class-0 −.075; very blur/texture-sensitive (σ0.7 −.131, grayscale .27).
  - D (ResGC4/N2): class-0 recall −.086 (3/35) and ECE +.041, despite clean +.024, σ0.7 +.048, HP6 blend +.0097 and best class-0/7 AUROC/AP (.865/.761).
- **Strong interaction:** normalisation alone does not remove the blur shortcut once retrained (the net relearns sky texture). Only ResGC4 + N2 removes it, including the mode-B→C sky confusion.
- **Drift:** not reproduced in the original control in any of 4 folds. Wave 7's late class-0→7 collapse is permutation-specific.
- **Addendum H_D (PASS):**
  - Folds 1–3: HP6 + D .8203 vs HP6 + A .8131 (+.0072 [−.0008, +.0155]); vs the archived second Shared C4 realisation +.0025.
  - Standalone D vs A on folds 1–3: clean +.034 [+.014, +.053], class-0 F1 +.023, σ0.7 +.060, sky +.086; all original safety checks pass descriptively.
  - Pooled 4-fold HP6 + D .8284 (+.0040 vs 0.824357).
- **Addendum H_div (PASS), folds 1–3:**
  - HP6 50 / A 25 / C 25: .8175 vs HP6 + A .8131 (+.0043) and vs the matched two-Shared-C4 blend .8154 (+.0021).
  - HP6 + C equal blend: .8237 (+.0105 [+.0030, +.0189]).
  - Standalone C (ResGC4/N0) vs A: clean +.041 [+.024, +.059] on folds 1–3; but blur-fragile (pooled σ0.7 .661 vs D .724).
  - Conclusion: the architecture carries the clean/ensemble gain; N2 carries the robustness.
- **Not run:** the anti-aliasing ablation E′ (05:15 cutoff) and Stage D background consistency (trigger not met).
- **Recommendation:** multi-seed full confirmation of D vs ≥2 Shared C4 realisations. No competition fit or upload done.
- **AI assistance:** Claude Opus 5.5 (design, code, execution, report). No external review this wave.
