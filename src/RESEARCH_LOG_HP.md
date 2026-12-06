# HP foundation-model research log

Workstream: general-purpose vision foundation models, frozen and parameter-efficient transfer, not custom CNNs or the Dell's handcrafted feature fusion. Initial wave conducted 2026-11-25 on hostname andre, i7-8750H, 15 GiB usable RAM, GTX 1050 Pascal 4 GiB, driver 580.178.04, PyTorch 2.14.1+cu126, Python 3.12.3. Worktree `exp/hp-foundation-models`, base commit `8974d6869cd7fb2311c159a487bcf09aaf72e73a`. Source files and notebook are local, uncommitted. The original integration branch and virtual environment were preserved; no package installs in the root project, no submission or Git push. After the user freed disk space, 87 GiB was available. The dataset is symlinked, not duplicated.

## HP-W1 — protocol, provenance, literature

- Kaggle rules retrieved using the official CLI on 2026-11-25: only challenge data, general-purpose pretrained models allowed, space-specific models forbidden, no inter-team code sharing. Instructor logbook checked the same day; AI assistance must support learning and be explainable at the oral examination.
- DINOv2: Oquab et al., [Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193). Official [implementation](https://github.com/facebookresearch/dinov2) at `7764ea0f912e53c92e82eb78a2a1631e92725fc8`; model card and README identify Apache-2.0 for both code and general-purpose DINOv2 weights. DINOv2 uses self-supervised teacher/student training; smaller variants distill a larger frozen teacher. [ViT](https://arxiv.org/abs/2010.11929) motivates patch embeddings, attention and positional embeddings. [LoRA](https://arxiv.org/abs/2106.09685) is a future adaptation option, not a result. [DINOv3](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) uses a custom licence; defer pending eligibility verification. No astronomy-specific weights, labels, metadata or external images used.
- Course retrieval ran successfully (hybrid search with neural reranking; job 45b2d25e). Relevant source: `knowledge/course-materials/lab/Lecture 7/Transfer Learning and Fine-Tuning.ipynb`, cells 14 (augmentation and loader setup) and 16 (replace classifier, freeze stages, preserve frozen evaluation mode). Course knowledge base consulted locally.
- Approved split/manifest transferred from Dell via short-lived private Tailscale endpoint restricted to the HP; exact SHA-256:
  - split: `bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db`
  - manifest: `99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9`
- Original automatic clean rule, copied from notebooks 07/08: not grey, not blank, overlay_decision == clean. 2,985 clean samples; folds 0–4: 603, 586, 600, 593, 603. No group crosses folds. Train folds 1–3 (1,779), development fold 4 (603), and 4-fold CV on folds 1–4 (2,382). Fold 0 never used for development selection. Outer scores, if produced, are locked once for a single selected configuration.
- Dataset integrity job 5ed998c0 verified all 19,064 extracted PNGs against local official ZIP member CRC/size, PNG integrity, RGB mode and 256×256 dimensions; 4,328 training and 14,736 test. Ordered file-content SHA-256 train `d9f0e24490370f41bec1b34e3d8b04e758a1a4c57624740f25e4bd2dd9702895`, test `fe7c9d48f7690839b0fc3a186d89863bfd762cf85b314c9d935aa65f93743483`. Labels align with manifest. Test images inspected programmatically only for file integrity; no test embeddings, manual annotation, predictions or submission.
- Source: official `https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth`, SHA-256 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`; ViT-B equivalent URL `https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth`, SHA-256 `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`. Strict weights-only load; no torchvision, xFormers, BF16 or FlashAttention dependency; official default ImageNet normalization and bicubic resize, deliberate departure from standard center crop to preserve full geometry. Model code and weights cached in ignored outputs.
- Exact source and script hash stored in per-cache metadata. Reproduction: `uv run --locked --no-sync python -u src/hp_foundation.py features --benchmark --batch 16`; then `... python -u src/hp_foundation.py probes`. See notebook `hp_01_foundation_model_wave1.ipynb` for full commands. All classifier scalers fit only on the appropriate training fold. Output probabilities ordered 0–9.

## HP-W1a — hardware qualification and DINOv2-S (completed)

Basic CUDA matrix forward/backward produced finite gradients. Official ViT-S/14 strict load and real CUDA forward produced CLS (B,384) and patch (B,256,384) tokens. Total parameters 22,056,576; frozen extraction has zero trainable parameters. Precision comparison used synthetic data and synchronized CUDA timings with three repeated forwards after warm-up; peak is PyTorch allocated memory, not whole-device VRAM. Batch 16 FP32 64.46 img/s, 174.4 MiB; autocast FP16 14.75 img/s, 150.3 MiB. Batch 32 FP32 57.82 img/s, 255.2 MiB. FP16 finite, batch-1 CLS cosine to FP32 0.9999971, but clearly slower. Actual last transformer block/head AdamW backward and parameter update succeeded at batches 1, 4, 8; batch 8 0.135 s/step, 183.3 MiB allocated. This is a short synthetic step, not sustained fine-tuning. The original checkpoint was reloaded after qualification.

Single-view features at 224: normalized CLS, patch mean, patch max, radial means (3×384), intermediate CLS layers 6 and 9 (2×384). Extracted 2,985 clean images in 55.20 s (54.08 img/s, 217.17 MiB peak), 33 MiB compressed cache. Cache `outputs/runs/hp/cache_small_224_1view/embeddings.npz`, SHA-256 `577efdb35f68b475028492832c64e22b8c93b70c0407ba6532a26cb98fe787ce`. Exact row IDs, labels, folds, groups, dtype, dimensions and metadata retained. Radial pooling removes the explicit angle of patch position, not backbone orientation dependence.

### Development fold 4 screening (seed 42; CPU classifiers)

| ID | Representation / classifier | Trainable params | Weighted F1 | Macro F1 | Fit + prediction s |
|---|---|---:|---:|---:|---:|
| HP-001 | CLS / standardized logistic regression | 3,850 | .5875 | .5578 | .43 |
| HP-002 | CLS / linear PyTorch | 3,850 | .5873 | .5478 | 1.86 |
| HP-003 | CLS / MLP | 51,338 | .5914 | .5772 | 1.86 |
| HP-004 | patch mean / logreg | 3,850 | .5513 | .5041 | .32 |
| HP-005 | CLS + mean / logreg | 7,690 | .5891 | .5649 | .54 |
| HP-006 | CLS / RBF SVM | n/a | .5905 | .5657 | 2.73 |
| HP-008 | intermediate CLS / logreg | 7,690 | .5465 | .5334 | .60 |
| HP-009 | 3 radial rings / logreg | 11,530 | .5919 | .5598 | .75 |
| HP-009b | patch max / logreg | 3,850 | .5267 | .4823 | .18 |
| HP-001b | CLS / L2-normalized logreg, C=1 | 3,850 | .4493 | .3934 | .06 |

MLP: LayerNorm, 128 hidden, GELU, dropout .3, 10 logits, standardization, AdamW LR .002, weight decay .01, cosine decay 60 epochs, batch 64, fixed epoch count, no held-out fold checkpoint selection. SVM C=3 with scikit-learn internal probability calibration; internal calibration is not group-aware but uses training groups only. Its class predictions are from calibrated probability argmax, not necessarily SVC.predict. L2 result only establishes that the tested normalization/C combination underperforms, not all L2 strategies. Gradient boosting HP-007 deferred (Dell has tree-based baseline; no need to duplicate before stronger probes).

### Four development folds (seed 42 unless specified)

| Representation | Mean weighted F1 ± sample SD | Mean macro F1 | Pooled OOF group bootstrap 95% CI |
|---|---:|---:|---|
| CLS logreg | .5739 ± .0193 | .5449 | [.5549,.5947] |
| CLS + mean logreg | .5769 ± .0120 | .5490 | [.5578,.5975] |
| CLS SVM | .5830 ± .0056 | .5551 | [.5636,.6036] |
| CLS MLP seed 42 | .5920 ± .0098 | .5709 | [.5729,.6128] |
| CLS MLP seed 43 | .5978 ± .0138 | .5725 | [.5784,.6184] |
| CLS MLP seed 44 | .6030 ± .0118 | .5795 | [.5838,.6236] |
| Radial logreg | .5979 ± .0090 | .5632 | [.5781,.6175] |

The MLP averages .5976 over the three seeds, almost identical to radial pooling; no evidence of a substantial advantage. Prior Dell scalar HGB development CV was .611 ± .015 (different classifier, same overall development protocol; no paired predictions available). CNN outer-validation results .736 ± .013 single seed and .7454 ensemble are not directly comparable to development CV. Local mean and max alone underperform CLS; radial pooling restores some useful structural information. The generic features are not yet competitive with the existing trained CNN. The most informative next experiment is adapting the pretrained feature extractor to the domain, or controlled rotation averaging/preprocessing before fine-tuning. Do not tune against outer fold 0.

Jobs: 0bea29f9 (S qualification/extraction/screen), 4700cc0e (CV and seed repeats), 603ec4de (OOF audit/summary). All completed exit 0. Each probe has metrics JSON, probability CSV and CPU portable classifier under `outputs/runs/hp/`; PyTorch history contains training loss, not held-out selection metrics. Summary script recomputes weighted F1 from probability CSVs, validates ID alignment, and resamples groups (2,000 draws) for pooled OOF intervals.

## HP-W1b — ViT-B/14 capacity comparison (completed)

Same data, resolution, normalization, classifier and folds as ViT-S. ViT-B has 86,580,480 parameters, 768 dimensions, 256 patches. FP32 inference batch 8: 15.51 img/s, 415.6 MiB allocated; FP16 autocast 8.96 img/s, 391.9 MiB. Batch 32 FP32 14.86 img/s, 646.2 MiB. Finite last-block/head FP32 training steps at batches 1/4/8; batch 8 0.571 s, 504.4 MiB. Actual extraction: 203.95 s, 14.64 img/s, 453.34 MiB allocated; GPU device usage observed 699 MiB. Cache 65 MiB, SHA-256 `5141244b562a9f1a41201e49b38639b64c227858594ff9b9e9032e26c35502b8`. Both caches independently checked against manifest IDs, labels, folds and group IDs, with finite FP32 features and exact hashes (job 3357b5b2).

| Representation / head | Trainable params | Fold 4 F1w | 4-fold mean F1w ± SD | Mean macro F1 |
|---|---:|---:|---:|---:|
| CLS logreg | 7,690 | .6448 | .6250 ± .0222 | .5931 |
| CLS MLP seed 42 | 101,258 | .6674 | .6460 ± .0224 | .6086 |
| CLS MLP seed 43 | 101,258 | .6688 | .6474 ± .0267 | .6148 |
| CLS MLP seed 44 | 101,258 | .6591 | .6447 ± .0189 | .6117 |
| CLS + mean logreg | 15,370 | .6474 | .6348 ± .0395 | .5970 |
| Radial logreg | 23,050 | .6789 | .6619 ± .0261 | .6275 |

The paired group-bootstrap comparison (2,382 clean development images, 2,370 groups, 2,000 replicates) of radial logreg ViT-B vs ViT-S yields pooled OOF delta +.06455, 95% CI [.04332,.08533]. ViT-B radial pooled OOF F1w .66270 [.64340,.68274]. All four matched fold scores favor ViT-B. This is evidence for capacity differences for these specific pretrained checkpoints, not a causal isolation of parameter count or a comparison of all foundation models. ViT-B is 3.70× slower in end-to-end extraction but still practical on the HP.

## HP-W1c — locked single-model outer evaluation (completed)

Selection based exclusively on development CV: ViT-B radial logistic regression, C=1 and train-only StandardScaler, seed 42. Locked selection JSON created before outer scoring; refit folds 1–3 (1,779) and scored clean fold 0 (603) once. Command in a fresh output worktree: `uv run --locked --no-sync python -u src/hp_wave1_outer.py --kind base --rep radial --classifier logreg`. Classifier code refuses to overwrite the locked assessment.

**Weighted F1 .646675, macro F1 .602547, accuracy .653400; grouped 95% CI [.608075,.684693].** Fit and prediction 27.89 s (outer script imports numerical libraries before setting thread limits, so runtime is not directly comparable to the 1 s probe fit). Per-class F1: 0 .2105, 1 .6066, 2 .8370, 3 .7613, 4 .3478, 5 .5714, 6 .5738, 7 .5140, 8 .7767, 9 .8264.

Matched existing CNN seed 42 on VAL-CLEAN, no TTA: .73442 weighted and .69151 macro (Dell `outputs/features/cnn_long_results_v1.csv`); difference −.08774 weighted. The CNN seed-42 TTA score .72467, single-seed mean .736, ensemble .7454 are different reference configurations. The locked frozen model does not outperform the CNN and underperforms its seed-42 single-view scores on difficult classes 0, 1, 4 and 7. No paired CNN prediction file available; do not report a paired CI against CNN. Prior HGB .620 outer is not a strictly equal training-budget comparison (HGB uses all development folds). Outer results are descriptive only and must not drive wave-2 tuning.

## Decisions, limitations and follow-up

- **Continue ViT-B radial pooling** as the strongest frozen reference. The capacity comparison is a positive result; frozen features alone remain below the supervised CNN.
- First next investment: compare ViT-B four-view rotation-averaged CLS/radial features with single-view on development folds only. Then compare raw normalization with one astronomy-motivated preprocessing change at a time. Fine-tune ViT-S last block as inexpensive feasibility baseline; subsequently ViT-B if gains justify its cost. No DINOv3, test embeddings, submissions or external data yet. Rotational invariance of an explicitly averaged complete rotation group is a property of the aggregation, not the internal transformer; verify numerically.
- Reuse the compact ViT-B radial/CLS and ViT-S embeddings and OOF probabilities for Dell fusion; retain fold and class ordering. The outer fold remains locked and is not to be used for fusion tuning.
- OpenCode DeepSeek review job 0bfbd896 completed. It independently confirmed clean counts/group separation and identified legitimate limitations: short microbenchmarks (1 warm-up, 3 repetitions), no FP16 training qualification, no stress testing, CPU head VRAM recorded as 0 (not applicable), CUDA/CPU only in this extraction helper, no training validation histories for fixed heads, and B checksum pinned in notebook rather than initial script. Some review claims are incorrect: resetting PyTorch peak stats retains currently allocated input memory; absent true classes contribute zero weight to weighted F1. Cache vector alignment now independently audited. The reviewer read aggregate manifest counts despite a source-only instruction; it did not report raw images or labels. No additional coding-agent modifications were made.
- Official source checkout, weights, embedding hashes, exact settings and scripts preserved. Benchmark mutated the last block only for a synthetic optimizer check; original checkpoint reloaded before actual extraction. Evaluation mode used for that qualification, not sustained train mode. Neither actual long training nor broader precision stability demonstrated. No OOM observed up to tested batch 32, not a claim of max feasible batch. Scripts intentionally retained unchanged after measurements so source hash remains reproducible.
- No model for HP-007 HGB, register-token variants, DINOv3, multi-view, PEFT or robustness yet; these are follow-up work rather than completed results.
- Job 73d45929 (B qualification/extraction/screen), 5f779698 (B CV/seeds/summary), 8ecc266a (locked outer and paired capacity) all exited 0.

## Completion audit

- 57 development classifier fits (33 ViT-S, 24 ViT-B) plus one locked outer assessment. Notebook `src/hp_01_foundation_model_wave1.ipynb` executed all 5 code cells in a clean kernel, zero errors, using verified original caches and saved classifier results; rebuild mode available but not re-run redundantly. Job c8382361 exit 0.
- Transferred both compact caches, metadata, benchmarks and development OOF probabilities to Dell `outputs/runs/hp/received_wave1_20261125/` via private Tailscale endpoint; bundle SHA-256 `d82605583770c6fbcef5aaf441d25f887c7adc48cd722c18fb19ed5e68d3db05`, 106,496,000 bytes, both cache hashes verified after extraction. Transfer jobs 228ce3f0 (HP) and e0d56592 (Dell) completed. Locked outer predictions excluded from the Dell transfer bundle.
- Final audit ed034403 exit 0: HP integration `andre` still at original commit, only pre-existing ZIP untracked; isolated worktree has new uncommitted source and data symlink; GPU idle, 84 GiB free. No Kaggle test probabilities or submissions, no Git push. The notebook replay regenerated identical metric summaries from prediction CSVs; not an independent repeat of full feature extraction.

## Wave 2 — domain adaptation (2026-11-25; development only)

### Audit and scope

Wave 1 approved. Original log prefix was 16,402 bytes; preserved in place. The research worktree remains `/home/andre/AN2DL-HP-foundation`, branch `exp/hp-foundation-models` at base commit `8974d6869cd7fb2311c159a487bcf09aaf72e73a`. No commit or push. Wave 1 checkpoint and embedding hashes, split and manifest all exactly matched. The audit at `outputs/runs/hp/wave2/audit.json` recorded 129 file digests; all rechecked unchanged before extending this log, with 57 complete development directories and the locked outer artifacts intact. Outer artifact bytes were hashed without reading the scores or predictions. Obsolete SSH job c5dd71b2 exited; SSH authentication timed out, no process remains. Official rules and instructor logbook rechecked. No external data or test prediction. CUDA 2.14.1+cu126, GTX 1050 Pascal 4 GiB, existing Python environment preserved. About 83 GiB free at startup.

### Rotation-aware frozen representations and differentiable pooling

`src/hp_wave2.py` is independent of Wave 1 files. Use the same clean selection and development folds only (2,382 images). Full image bicubic resize to 224, RGB/255 and pretrained mean/std. Three radial masks preserve exactly the original thresholds at 0.35 and 0.70 normalized radii, with 24, 72, 160 patches. Verified exact numerical equality of the full and decomposed forward pass (CLS, patches and pooled features, maximum absolute difference 0.0 on real-image check). Radial pooling is differentiable and all 14 trainable block parameter tensors had finite nonzero gradient; frozen parameters had no gradient. Masks exactly invariant under C4 rotations and flips. Complete C4 pooling is invariant to cyclic permutation of the four views; not a claim of transformer equivariance or general rotation/reflection invariance. A real reflected-input diagnostic on a fixed 32-image development subset is separate from rotation-permutation consistency. HP-W2-001 to 004b screen single radial, mean CLS, mean radial, probability average and max radial with train-only standardization. Eight-view extraction deferred until evidence justifies it.

A deliberate optimization caches exact FP32 sequences after 11 frozen blocks at all four right-angle rotations, including CLS, positional information and all 256 patches. B cache shape (2382,4,257,768), ~7.0 GiB; S ~3.5 GiB. Large cache is local only; compact features separately saved. This is justified by amortizing the frozen prefix over repeated last-block training, not general feature storage. Prefix caching cannot support continuous random rotations, random translations, photometric augmentation or flips not separately cached. No fold 0 images extracted. GPU extraction job 30e0b87d launched first, checkpointed progress; exact cache identity and hash checked before reuse.

### Training qualification and matched controls

`src/hp_wave2_train.py`: last block + head, or head-only on compact features. Frozen final norm, frozen prefix in eval/no_grad, trainable last block in train mode, fixed per-sample LayerNorm then dropout .1 and linear ten-class head. AdamW, backbone LR 3e-5, head 1e-3, weight decay .01, 2 warm-up epochs then cosine decay, effective batch 32, gradient clipping 1.0. Fixed 20-epoch screening, select best by development weighted F1, save both best and resumable states; exact frozen weight hashes and trainable tensor changes verified, probability class order 0–9. C4 training samples one of four cached exact image transforms per example each epoch; validation averages C4 probabilities. This is an intentional discrete augmentation restriction for efficiency. Single-view head-only controls isolate the augmentation/schedule effect.

Real-image four-step qualification job a8bb3d5e completed for batches 8,16,32 on both variants. All frozen hashes unchanged, all 16 trainable tensors (14 block + 2 head) changed, restoration exact, losses finite/decreasing. Batch 32: S 417.2 MiB allocated/488 MiB reserved, 100.7 images/s; B 988.6 MiB allocated/1198 MiB reserved, 41.8 images/s. These short tests overlapped the B cache job, so throughput is not a fair isolated benchmark; sustained measurements will be sampled during serial training. FP16 training not yet qualified. Single-view head-only control job e75343b4 completed full 20 epochs, fold 4: B radial HP-W2-013s F1w .688569, macro .659703, best epoch 15, 23,050 params; CLS HP-W2-013cs F1w .624931, macro .579713, best epoch 14, 7,690 params. Difference .06364 point estimate, not a statistically supported fine-tuning gain. Both run on CPU; no backbone adapted in these controls. The Wave 1 single-view radial logistic regression fold-4 score was .678855; comparison is confounded by head optimizer, normalization and checkpoint selection.

Primary pipeline job f73e4b37 waits for exact B cache and all C4 rotation fits, then executes matched head-only CLS/radial and last-block CLS/radial (20 epochs each, seed 42, fold 4). Promotes best adapted pooling to full CV if it exceeds its matched head-only control by >.005 or the single-view frozen radial baseline by >.015. Then runs a matched ViT-S adaptation comparison, promoting S to CV only if it is promising and within .03 of the B tuned score. These decision thresholds are explicit compute allocation choices, not significance thresholds. No outer scoring. All completed development metrics, per-class scores, best epochs, hardware histories, probability vectors, checkpoint identities, and paired group bootstrap intervals appear in `outputs/runs/hp/wave2/`. CV scores with fold-specific checkpoint selection are development estimates, not independent generalization estimates.

### Controlled preprocessing

`src/hp_wave2_preprocess.py` defines focused one-view ViT-B radial probes: HP-W2-030 (per-channel sky subtraction, common median RGB sky scale; fixed clip(0.15+0.20*z,0,1)), HP-W2-031 (common MAD noise scale; clip(0.15+0.15*asinh(z/3),0,1)), HP-W2-032 (raw 252-pixel resolution). Photometric maps use the original helper's per-image 16px border estimates, no dataset-fit statistics; common channel scale preserves linear residual color ratios, but clipping and nonlinear stretch may alter them. Explicit quantization to uint8 and same bicubic resize/pretrained normalization. Fold-4 screen, CV only if gain >.005 against original single-view radial logistic regression. No tuning on fold 0. LoRA, additional trainable blocks and new checkpoints deferred until actual adaptation evidence.

`src/hp_02_foundation_model_wave2.ipynb` is a reproducible artifact-backed report with explicit rerun commands. It is refreshed by `src/hp_wave2_summary.py` as stages finish. Do not duplicate active GPU jobs. The generated results section below contains completed runs only.

Preprocessing job 1f44dce5 is started with a bounded dependency wait (no GPU allocation before primary pipeline completes). All three render paths passed finite tensor/shape checks; 252px radial masks have 32, 88, 204 patches. Notebook job f31b589e completed five code cells with no errors; later summary calls refresh the measured results.

### Completed rotation wave and integration (14:20 CET)

Job 30e0b87d exited 0. All 2,382 development images x four views extracted (675.06 s, 14.11 transformed images/s, peak allocated 512.60 MiB). Prefix cache 7,522,394,240 bytes, SHA-256 4ac7f5d7ad07718ce9cec9394040559b715b03773c4c97d11661e8de465f0f5e; original-view CLS and radial features exactly match Wave 1 (max abs diff 0). Compact rotation cache SHA-256 059dad80130c4515a35a12bec96fe16fcecaf4f2de682e874a6708149207be9c. All 20 rotation fits complete. Best HP-W2-004 probability averaging (classifier fitted on all four transformed radial representations): fold mean .713241, pooled OOF .714236, paired delta vs original radial +.051537 [+.034701,+.068294]. Mean feature averaging .688477, max .693371, CLS mean .666335. C4 probability average diagnostic rotation and reflection label agreement 100% on 32 images (rotation uses permutation, reflections actually re-extracted); not a guarantee of reflection invariance. Four-view benefit is meaningful; defer 8-view until primary adaptation finishes. Matched 20-epoch head-only C4 controls: radial .714245 macro .685573, CLS .634514 macro .581086. No outer comparison or new outer score.

Dell private transfer completed (HP job 97cb005e, Dell job 8b91fe26), path outputs/runs/hp/received_wave2_rotation_20261125; bundle 158,146,560 bytes, SHA-256 07a8f02b79155d0b0e0a9172924479ceaecb01dce4b72ed192e88010266acbbb. Dell verified bundle and compact cache digest. Only new development embeddings, CV, paired statistics and probabilities; no prefix cache, outer predictions or Wave 1 retransmission. Primary job f73e4b37 entered actual HP-W2-014 last-block CLS training at 14:20:44. Preprocess job 1f44dce5 remains gated.

<!-- HP-W2-AUTO-RESULTS -->

### Wave 2 measured results (generated snapshot)

Only completed development fits appear below; ongoing work is not counted as a completed result.

```
 experiment backbone      pooling  fold  trainable_blocks  weighted_f1  macro_f1  parameters  seconds  peak_vram_mib  best_epoch
  HP-W2-001     base radial_views     1                 0       0.6270    0.5880       23050   1.3993            NaN         NaN
  HP-W2-001     base radial_views     2                 0       0.6570    0.6385       23050   1.4345            NaN         NaN
  HP-W2-001     base radial_views     3                 0       0.6847    0.6350       23050   1.5109            NaN         NaN
  HP-W2-001     base radial_views     4                 0       0.6789    0.6485       23050   1.3953            NaN         NaN
  HP-W2-002     base    cls_views     1                 0       0.6385    0.6204        7690   0.6233            NaN         NaN
  HP-W2-002     base    cls_views     2                 0       0.6697    0.6633        7690   0.6771            NaN         NaN
  HP-W2-002     base    cls_views     3                 0       0.6709    0.6375        7690   0.6055            NaN         NaN
  HP-W2-002     base    cls_views     4                 0       0.6862    0.6756        7690   0.6177            NaN         NaN
  HP-W2-003     base radial_views     1                 0       0.6589    0.6393       23050   1.5295            NaN         NaN
  HP-W2-003     base radial_views     2                 0       0.6893    0.6792       23050   1.5813            NaN         NaN
  HP-W2-003     base radial_views     3                 0       0.6931    0.6543       23050   1.7868            NaN         NaN
  HP-W2-003     base radial_views     4                 0       0.7126    0.7002       23050   1.5921            NaN         NaN
  HP-W2-004     base radial_views     1                 0       0.6944    0.6651       23050   3.1735            NaN         NaN
  HP-W2-004     base radial_views     2                 0       0.7066    0.6935       23050   3.3722            NaN         NaN
  HP-W2-004     base radial_views     3                 0       0.7142    0.6796       23050   3.5584            NaN         NaN
  HP-W2-004     base radial_views     4                 0       0.7378    0.7214       23050   3.3856            NaN         NaN
 HP-W2-004b     base radial_views     1                 0       0.6752    0.6512       23050   1.4292            NaN         NaN
 HP-W2-004b     base radial_views     2                 0       0.6940    0.6756       23050   1.3363            NaN         NaN
 HP-W2-004b     base radial_views     3                 0       0.7082    0.6681       23050   1.6676            NaN         NaN
 HP-W2-004b     base radial_views     4                 0       0.6960    0.6760       23050   1.3698            NaN         NaN
 HP-W2-010c    small          cls     4                 0       0.5673    0.5061        3850   1.2745            NaN        16.0
  HP-W2-011    small          cls     4                 1       0.7583    0.7437     1779082 196.7771       399.0522        14.0
  HP-W2-013     base       radial     4                 0       0.7142    0.6856       23050   1.9876            NaN        18.0
 HP-W2-013c     base          cls     1                 0       0.6279    0.6111        7690   1.4927            NaN        15.0
 HP-W2-013c     base          cls     2                 0       0.6248    0.5901        7690   1.4692            NaN        19.0
 HP-W2-013c     base          cls     3                 0       0.6182    0.5598        7690   1.5212            NaN        17.0
 HP-W2-013c     base          cls     4                 0       0.6345    0.5811        7690   1.3909            NaN        13.0
HP-W2-013cs     base          cls     4                 0       0.6249    0.5797        7690   1.5659            NaN        14.0
 HP-W2-013s     base       radial     4                 0       0.6886    0.6597       23050   2.4294            NaN        15.0
  HP-W2-014     base          cls     1                 1       0.7624    0.7593     7097098 737.4666       970.4795        18.0
  HP-W2-014     base          cls     2                 1       0.7823    0.7850     7097098 736.6773       970.4795        13.0
  HP-W2-014     base          cls     3                 1       0.7736    0.7491     7097098 735.6150       970.4795        19.0
  HP-W2-014     base          cls     4                 1       0.7888    0.7502     7097098 737.2556       970.4795         8.0
  HP-W2-015     base       radial     4                 1       0.7834    0.7565     7112458 749.1816       970.2139        18.0
  HP-W2-030     base       radial     4                 0       0.6392    0.6153       23050   1.2141            NaN         NaN
  HP-W2-031     base       radial     4                 0       0.6616    0.6263       23050   1.2001            NaN         NaN
  HP-W2-032     base       radial     4                 0       0.6538    0.6244       23050   1.2529            NaN         NaN
```

Four-fold development CV (fold mean and pooled OOF are distinct):
```
experiment backbone      pooling  seed  mean_weighted_f1  fold_sd  mean_macro_f1  pooled_oof_weighted_f1  pooled_oof_macro_f1  ci_low  ci_high   seconds
 HP-W2-014     base          cls    42            0.7768   0.0114         0.7609                  0.7775               0.7628  0.7592   0.7944 2947.0145
 HP-W2-004     base radial_views    42            0.7132   0.0183         0.6899                  0.7142               0.6912  0.6956   0.7332   13.4896
HP-W2-004b     base radial_views    42            0.6934   0.0136         0.6677                  0.6939               0.6678  0.6750   0.7126    5.8029
 HP-W2-003     base radial_views    42            0.6885   0.0222         0.6682                  0.6892               0.6689  0.6692   0.7082    6.4897
 HP-W2-002     base    cls_views    42            0.6663   0.0200         0.6492                  0.6673               0.6500  0.6476   0.6863    2.5237
 HP-W2-001     base radial_views    42            0.6619   0.0261         0.6275                  0.6627               0.6295  0.6434   0.6827    5.7401
HP-W2-013c     base          cls    42            0.6264   0.0068         0.5855                  0.6271               0.5862  0.6063   0.6472    5.8740
```

Paired group-bootstrap comparisons:
```
[
  {
    "experiment": "HP-W2-002",
    "backbone": "base",
    "pooling": "cls_views",
    "seed": 42,
    "reference": "HP-W2-001",
    "delta": 0.0045613984798086316,
    "ci95": [
      -0.012528166189750181,
      0.02317496832584261
    ],
    "n_images": 2382,
    "n_groups": 2370,
    "reps": 2000
  },
  {
    "experiment": "HP-W2-003",
    "backbone": "base",
    "pooling": "radial_views",
    "seed": 42,
    "reference": "HP-W2-001",
    "delta": 0.02653313026358184,
    "ci95": [
      0.009653398782510734,
      0.04308249964990788
    ],
    "n_images": 2382,
    "n_groups": 2370,
    "reps": 2000
  },
  {
    "experiment": "HP-W2-004",
    "backbone": "base",
    "pooling": "radial_views",
    "seed": 42,
    "reference": "HP-W2-001",
    "delta": 0.051536600108589514,
    "ci95": [
      0.03470050238563334,
      0.06829353369853253
    ],
    "n_images": 2382,
    "n_groups": 2370,
    "reps": 2000
  },
  {
    "experiment": "HP-W2-004b",
    "backbone": "base",
    "pooling": "radial_views",
    "seed": 42,
    "reference": "HP-W2-001",
    "delta": 0.03119273719313831,
    "ci95": [
      0.015532331927711038,
      0.04731910985957257
    ],
    "n_images": 2382,
    "n_groups": 2370,
    "reps": 2000
  },
  {
    "experiment": "HP-W2-013c",
    "backbone": "base",
    "pooling": "cls",
    "seed": 42,
    "reference": "HP-W2-001",
    "delta": -0.03558140160266088,
    "ci95": [
      -0.05547210002939125,
      -0.015858528434558563
    ],
    "n_images": 2382,
    "n_groups": 2370,
    "reps": 2000
  },
  {
    "experiment": "HP-W2-014",
    "backbone": "base",
    "pooling": "cls",
    "seed": 42,
    "reference": "HP-W2-001",
    "delta": 0.11484236581829121,
    "ci95": [
      0.09708868131437831,
      0.13326255897698236
    ],
    "n_images": 2382,
    "n_groups": 2370,
    "reps": 2000
  },
  {
    "experiment": "HP-W2-014",
    "backbone": "base",
    "pooling": "cls",
    "seed": 42,
    "reference": "HP-W2-013c",
    "delta": 0.1504237674209521,
    "ci95": [
      0.13205208268535618,
      0.16946814108791655
    ],
    "n_images": 2382,
    "n_groups": 2370,
    "reps": 2000
  }
]
```

Pipeline snapshot: {"stage": "primary_experiments_complete", "updated_at": "2026-11-25 15:33:39 +0100", "selection": {"winner": "cls", "fold4_tuned": 0.7888135811816882, "matched_head_only": 0.6345135065779534, "delta": 0.15430007460373485, "single_view_radial_reference": 0.6788546627842014, "reason": "Promote best adapted head to CV if >0.005 above matched head-only or >0.015 above single-view frozen reference; otherwise prioritize lower-cost ViT-S adaptation before deciding additional B runs.", "small_fold4_head_only": 0.5672780785141185, "small_fold4_tuned": 0.7583252647946355}}

## Wave 3 — fixed-schedule confirmation and submission readiness (2026-11-25)

### Audit, methodological correction, scope

Wave 2 approved. At 16:38 the Wave 3 audit independently verified the 129 original Wave 1 digests (original log prefix), all 122 Wave 2 final-transfer digests, the 7.1 GiB original ViT-B prefix cache, split/manifest, script and model hashes, all four epoch-20 checkpoint states and train/evaluation counts/group separation. See `outputs/runs/hp/wave3/audit.json`. Fold 0 remains locked; only development folds 1–4 enter training/evaluation. Official Kaggle CLI recheck returned HTTP 403; retain previously verified competition rules, no new pretrained checkpoint or external data. No test image access or Kaggle submission. No Git commit/push. HP startup 71 GiB available, existing CUDA environment unchanged.

Wave 2 best-checkpoint reporting was exploratory: epoch selected using the same evaluation fold (18,13,19,8), introducing optimistic selection bias. Original results preserved. Audited recorded epoch-20 fold scores .755376, .778841, .773643, .782412, mean .772568 (vs exploratory .776789). Reconstruct probabilities from actual epoch-20 last.pt without retraining, and assert the original C4 metric reproduces exactly. This corrects checkpoint selection, not the broader adaptively selected architecture/augmentation protocol; development results remain development estimates.

### Inference and fixed-schedule confirmation

`src/hp_wave3.py` implements HP-W3-001 single view, 002 C4 probability mean, 003 D4 probability mean, 004 C4 mean logits then softmax, 005 D4 mean logits then softmax. C4 uses exactly audited frozen-prefix activation cache; reflected images are genuinely transformed and passed through original frozen prefix (not token flips). Record NLL, ECE15 (fixed equal-width bins), multiclass Brier score, all class metrics/confusion, exact fold-specific checkpoint hashes, standardized probabilities id,label,fold,group,p0..p9, paired group bootstrap with 2,000 resamples. Orbit reordering diagnostic measures group aggregation consistency, not internal equivariance. C4 cached time and raw reflected extraction time are not directly comparable; separate direct raw-input replay benchmarks planned. Job be577179 began actual reconstruction at 16:38, first fold C4 exactly reproduced .7553756595501144. Reflections running. No arbitrary angle transforms until D4 results justify.

`src/hp_wave3_train.py` extends the Wave 2 head, freezing earlier blocks and final norm, and evaluating held-out fold only after fixed final epoch 20. New seed 43/44 fits use original ViT-B/14, RGB 224 full-frame rendering, FP32, CLS, 1 trainable block, AdamW lr 3e-5 backbone/1e-3 head, weight decay .01, dropout .1, two-epoch warm-up, cosine decay, effective batch 32, random C4 training and C4 probability inference. No checkpoint selected on evaluation fold. Portable final.pt and resumable last.pt; exact frozen-weight digest, gradient checks and training losses/hardware recorded. Additional two-block cache uses the true frozen prefix after block 10 (not block 11), FP32 memmap, same input and transforms, direct-forward equivalence and 32-image optimizer qualification. Screen two blocks on fold 4, promote to remaining folds if >.005 above matched epoch-20 baseline; same rule for CLS+radial screen with one block. These thresholds are compute-allocation choices. Four/six blocks, LoRA and consistency learning deferred until confirmation evidence; no correction manifest or grey labels used in this initial wave.

Primary MCP job 16e49662 launched at 16:40, gated on completed inference. It executes raw development replay, seed 43 fold 4, two-block qualification/cache/screen, remaining seed 43/44 folds, conditional two-block CV, combined head screen and conditional CV. Runs serially on GPU. Seed ensemble is equal-weight probability average with per-seed, calibration and pairwise error complementarity metrics. No ensemble weights fitted against evaluation predictions.

### Submission readiness

`src/hp_wave3_submit.py` supports batched direct image inference and restoring multiple final epoch-20 checkpoints, C4/D4 probability or logit aggregation, probability export and exact id,label template formatting. Development-only default; actual test inference requires explicit future team approval flag and is not executed. Training supports explicit approved-manifest path/hash, fold-specific fixed schedules and all-development final fitting. The current manifest guard intentionally permits only original clean development subsets; a corrected or expanded approved manifest needs separate protocol before use. No final submission or outer inference performed. Executed notebook `src/hp_03_foundation_model_wave3.ipynb` is an artifact-backed report with rerun commands. It will be refreshed after completed stages. All new outputs in `outputs/runs/hp/wave3/`.

### Initial execution snapshot (16:43 CET)

Wave 3 notebook execution c573b4fd completed exit 0, zero errors. CPU portable checkpoint replay 85ff4f2d completed exit 0 on four permitted fold-4 images, C4, batch 2, 5.762 s (includes raw image prefix). Follow-up qualification 418e6198 verified explicit 2,382-row development manifest hash 3a9d271ed7f8854a2aaf65cebb03e4312876452a99ccf74c5d3db7c9ca37bd48 and direct-vs-cached CPU probability equivalence: maximum absolute difference 2.441e-6, label agreement 100%; synthetic submission CSV format validated. Small smoke sample is not an accuracy benchmark. No test images accessed. Fold 1 fixed C4 F1 .755376, D4 probability .762156, single .717006, C4 logit .750754, D4 logit .756514. Fold 2 fixed C4 .778841 exactly matches saved history; reflected extraction ongoing. Full OOF and statistical comparisons pending.

Private Dell delivery launched: HP job 674427ab, Dell receiver c280009d. Bounded Tailscale-only transfer, restricted to Dell IP and randomized token, delivers two curated hash-manifest archives only when their stages complete; independently verifies each file on Dell before atomic directory rename. Destinations: `outputs/runs/hp/received_wave3_inference_20261125/` and `outputs/runs/hp/received_wave3_final_20261125/`. Not yet transferred at this snapshot. No large prefix caches, raw dataset, previous unchanged checkpoints or outer predictions in bundles. Final portable new checkpoints included; resumable optimizer states remain on HP. Delivery job refreshes the executed notebook and generated Wave 3 results section at completed milestones. Training and delivery jobs remain active.
<!-- HP-W3-MEASURED-RESULTS -->

### Measured results snapshot (final)

inference_summary.csv
```
experiment,fold_mean,fold_sd,weighted_f1,macro_f1,nll,ece15,brier
HP-W3-001,0.7400322786021591,0.01899526558622138,0.7408453839888551,0.7233882129190645,0.8549859469902293,0.11587440576406385,0.375301921916179
HP-W3-002,0.7725679998128091,0.012013832878451668,0.772773889090725,0.7584084506336332,0.727327613631847,0.05629612827455915,0.3281337433511773
HP-W3-003,0.7713939975478983,0.006186691365693976,0.7719768513587987,0.7592803932541877,0.7207324350651243,0.054892099941225764,0.32696149409284
HP-W3-004,0.7703041641649858,0.014457968670662588,0.7705858767044345,0.757018422075736,0.7565842411051523,0.08636254444584389,0.33293538929447225
HP-W3-005,0.7690364676932334,0.008434170746016791,0.7695389734630363,0.7561288226083954,0.7571979186035026,0.08626743820319058,0.33371454669462214

```

inference_paired.json
```
[
  {
    "candidate": "HP-W3-002",
    "reference": "W2 exploratory best",
    "delta": -0.004768290641112505,
    "ci95": [
      -0.013144474500467882,
      0.003687705265205684
    ],
    "n_images": 2382,
    "n_groups": 2370,
    "reps": 2000
  },
  {
    "candidate": "HP-W3-001",
    "reference": "HP-W3-002",
    "delta": -0.03192850510186984,
    "ci95": [
      -0.044060234531739184,
      -0.02095033648123541
    ],
    "n_images": 2382,
    "n_groups": 2370,
    "reps": 2000
  },
  {
    "candidate": "HP-W3-003",
    "reference": "HP-W3-002",
    "delta": -0.0007970377319262978,
    "ci95": [
      -0.0068277345434792575,
      0.00490657069267779
    ],
    "n_images": 2382,
    "n_groups": 2370,
    "reps": 2000
  },
  {
    "candidate": "HP-W3-004",
    "reference": "HP-W3-002",
    "delta": -0.0021880123862905165,
    "ci95": [
      -0.005508892014180233,
      0.000975465511202747
    ],
    "n_images": 2382,
    "n_groups": 2370,
    "reps": 2000
  },
  {
    "candidate": "HP-W3-005",
    "reference": "HP-W3-002",
    "delta": -0.003234915627688628,
    "ci95": [
      -0.009820794623489764,
      0.0029659988114600464
    ],
    "n_images": 2382,
    "n_groups": 2370,
    "reps": 2000
  }
]

```

train_folds.csv
```
experiment,blocks,pooling,seed,fold,weighted_f1,macro_f1,nll,ece15,seconds,peak_vram_mib
HP-W3-010,1,cls,43,1,0.7463981038376971,0.7434839438600379,0.7472491264343262,0.08962248235228935,483.45298203198763,970.47802734375
HP-W3-010,1,cls,44,1,0.7532059751346775,0.7460006047638134,0.7424656748771667,0.07335266633652175,462.8905942279962,970.47802734375
HP-W3-010,1,cls,44,3,0.7829811940261102,0.7659144526534725,0.7030128836631775,0.05455134319012722,460.77403572200274,970.47802734375
HP-W3-020,1,cls_radial,42,4,0.7840899799611879,0.7509277135405928,0.6689735651016235,0.07104184096725426,479.94788673299627,970.32958984375
HP-W3-010,1,cls,43,3,0.7796606646347298,0.7508334251036912,0.7429614067077637,0.07637887590048081,460.67055669399997,970.47802734375
HP-W3-011,2,cls,42,1,0.7733056143336681,0.7621936660609244,0.8795990943908691,0.09723860935749865,958.5664340350049,1458.30322265625
HP-W3-010,1,cls,43,2,0.7740786544904563,0.7741402600121359,0.7312309145927429,0.06159027114510533,459.34646435699324,970.47802734375
HP-W3-010,1,cls,43,4,0.7917549616221331,0.7649084895716017,0.6539292335510254,0.06298443240115104,461.14302944099836,970.47802734375
HP-W3-010,1,cls,44,2,0.770341108485031,0.7717088636904775,0.730075478553772,0.06930804173151653,459.01839610699244,970.47802734375
HP-W3-011,2,cls,42,3,0.778833063325147,0.75639578054686,0.8168937563896179,0.10084350555381322,929.5866345690083,1458.30322265625
HP-W3-011,2,cls,42,2,0.7884000409524725,0.7836933463756836,0.8192830681800842,0.10218083779017133,932.2542776449955,1458.30322265625
HP-W3-010,1,cls,44,4,0.7877079708620756,0.7527022004003205,0.6774411201477051,0.054593515089692984,458.22031016399706,970.47802734375
HP-W3-011,2,cls,42,4,0.799977288916663,0.7799346290331123,0.7236064076423645,0.08752706765535459,915.8275016760017,1458.30322265625

```

capacity_selection.json
```
{
  "two_block_fold4": 0.799977288916663,
  "reference": 0.7824124758994553,
  "promote_two_block": true,
  "threshold": 0.005,
  "reason": "Compute allocation threshold; no claim of statistical superiority based on a screened fold.",
  "combined_fold4": 0.7840899799611879,
  "promote_combined": false
}

```

HP-W3-010_b1_cls_seed43: {"weighted_f1": 0.7731121662777577, "macro_f1": 0.7579811872360944, "nll": 0.7185230610495116, "ece15": 0.05856660798908484, "paired_vs_seed42": {"delta": 0.0003382771870327206, "ci95": [-0.009872472372513078, 0.010452230985528587], "n_images": 2382, "n_groups": 2370, "reps": 2000}, "individual_f1": null, "seed_sd_weighted_f1": null}
HP-W3-010_b1_cls_seed44: {"weighted_f1": 0.7741082092330402, "macro_f1": 0.7603637177968576, "nll": 0.7130620262354666, "ece15": 0.05728655647774976, "paired_vs_seed42": {"delta": 0.0013343201423152706, "ci95": [-0.00913562057163006, 0.011526953959406427], "n_images": 2382, "n_groups": 2370, "reps": 2000}, "individual_f1": null, "seed_sd_weighted_f1": null}
HP-W3-011_b2_cls_seed42: {"weighted_f1": 0.7856177761539848, "macro_f1": 0.7705348696758525, "nll": 0.8093062702570796, "ece15": 0.09427490002099076, "paired_vs_seed42": {"delta": 0.012843887063259785, "ci95": [0.000506986243206495, 0.024973699311204196], "n_images": 2382, "n_groups": 2370, "reps": 2000}, "individual_f1": null, "seed_sd_weighted_f1": null}
three_seed_ensemble: {"weighted_f1": 0.7741609338601693, "macro_f1": 0.7612252321029566, "nll": 0.6921403026074513, "ece15": 0.04702686716400782, "paired_vs_seed42": {"delta": 0.00138704476944429, "ci95": [-0.006998237333049481, 0.00949133791453354], "n_images": 2382, "n_groups": 2370, "reps": 2000}, "individual_f1": [0.772773889090725, 0.7731121662777577, 0.7741082092330402], "seed_sd_weighted_f1": 0.0006936549654094379}
## Wave 4 — 2026-11-25: deeper adaptation and fold-safe knowledge transfer

Team-reported public Kaggle weighted F1 of independent HP submission V1: **0.7846** (previous Dell EfficientNetV2-S: 0.7074). HP-W3-011 development pooled OOF: 0.785618; no leaderboard-driven optimization. Existing independent submission and all previous checkpoints/probabilities are read-only. Fold 0 locked for this research; no competition image access, distribution inspection, or new submission.

Phase A uses existing fixed-epoch two-block seed-42 teachers with each student evaluation fold excluded, matching teacher training IDs and duplicate groups against the original clean split. Targets are ordinary in-sample teacher predictions on student training rows, not OOF. C4 logits are retained; temperature T target is mean of four per-view softmax(logits/T), not softmax of the averaged logits. Negative leakage tests reject wrong IDs and overlapping groups.

Depth screen: four blocks after frozen block 8, seed42 fold4, same FP32 fixed 20-epoch recipe; only microbatch/accumulation may change for memory. Compute allocation gate: +0.005 weighted F1 versus matched two-block fold4; full CV confirmation required. Complete two-block seed43/44 four-fold replication regardless of screen. Conditional six-block and layerwise decay only after confirmed four-block improvement; rank-8 LoRA deferred until primary evidence and resource assessment. Calibration diagnostics are descriptive on held-out dev predictions; no temperature fitted on evaluation folds.


### Wave 4 measured results
# Wave 4 measured research report
Team-reported independent public F1 0.7846; original submission unchanged.
## Teacher bundles
Fold 4: 1779 targets; teacher training folds [1, 2, 3]; leakage checks passed; checkpoint 9bc62fe8cc3f10854c495a0bdfbb47265ece839551381a4bb0cd853dd6f75781.
Limitations: fold4 screening is exploratory; no fitted calibration temperature; no new competition submission; no nested teachers; LoRA deferred unless primary evidence justifies it.


### Wave 4 measured results
# Wave 4 measured research report
Team-reported independent public F1 0.7846; original submission unchanged.
## Teacher bundles
Fold 1: 1796 targets; teacher training folds [2, 3, 4]; leakage checks passed; checkpoint 010e51409cc18a2d8078a9793e130c42a248496a8b9b1f569e250db89a246df9.
Fold 2: 1782 targets; teacher training folds [1, 3, 4]; leakage checks passed; checkpoint 0ac79c4b095c42bdd03645ea7cde137ebf91ddaa90a8a73483118184d96b92fd.
Fold 3: 1789 targets; teacher training folds [1, 2, 4]; leakage checks passed; checkpoint 364163ecedce9e87e17f947e295df71d0d93cfa8b5e3a05570e8a07d51355e58.
Fold 4: 1779 targets; teacher training folds [1, 2, 3]; leakage checks passed; checkpoint 9bc62fe8cc3f10854c495a0bdfbb47265ece839551381a4bb0cd853dd6f75781.
## train_folds.csv
~~~
experiment,blocks,seed,fold,weighted_f1,macro_f1,nll,ece15,brier,seconds,peak_vram_mib,trainable_parameters
HP-W4-001,4,42,1,0.7898796484478805,0.7803480292566818,0.9516445398330688,0.12632939626332435,0.33572852184045576,1863.7143817639953,2434.95361328125,28365322
HP-W4-001,4,42,2,0.7984485721509132,0.7959218439023125,0.8988281488418579,0.1186799804866314,0.31125701302006736,1842.8932937089849,2434.95361328125,28365322
HP-W4-001,4,42,3,0.8081637268433495,0.7885191954039118,0.8345272541046143,0.10139486309247714,0.2998443039384946,1840.8679617360249,2434.95361328125,28365322
HP-W4-001,4,42,4,0.8161505321320475,0.7967278739285625,0.7789759635925293,0.10153666173245382,0.28682443158167625,1853.6701480059783,2434.95361328125,28365322
HP-W4-002,2,43,1,0.7716444691211964,0.7637410373809664,0.8487404584884644,0.10391452018514835,0.3342047379107877,939.5993504790022,1458.30322265625,14186506
HP-W4-002,2,43,2,0.7851303817072404,0.7822795729591838,0.8096832633018494,0.1049392836292585,0.3157089268854079,926.1899787450093,1458.30322265625,14186506
HP-W4-002,2,43,3,0.785630368423091,0.7595663636602039,0.8449813723564148,0.09658862944397112,0.31830870665714034,922.8685085679972,1458.30322265625,14186506
HP-W4-002,2,43,4,0.8111163353086607,0.7809387667620954,0.7771778702735901,0.07270461884304068,0.2884671085217034,945.1388752469938,1458.30322265625,14186506
HP-W4-003,2,44,1,0.7693038168046219,0.7529923487900307,0.8529529571533203,0.10553795277258642,0.3316230395993704,924.4364859750058,1458.30322265625,14186506
HP-W4-003,2,44,2,0.785138373267232,0.783606452106828,0.8251668214797974,0.105328753888607,0.3153046685073506,916.8320858520092,1458.30322265625,14186506
HP-W4-003,2,44,3,0.7888223848490178,0.7767399923672529,0.8114469051361084,0.09363479040324388,0.31565556322814653,920.1251782610343,1458.30322265625,14186506
HP-W4-003,2,44,4,0.7911393703484161,0.7702175266123052,0.7594800591468811,0.09628330119213654,0.29474196672274006,926.1033901149785,1458.30322265625,14186506
HP-W4-005,4,42,4,0.8049885984533075,0.7817639649393283,0.7918157577514648,0.10340217077119238,0.2899095190089944,1828.804558104006,2434.95361328125,28365322

~~~
## oof_summary.json
~~~
[
  {
    "name": "HP-W4-001_b4_seed42",
    "weighted_f1": 0.8037214810291377,
    "macro_f1": 0.7905142947441927,
    "nll": 0.8654734556899959,
    "brier": 0.3082510185374177,
    "ece15": 0.10954130290092358,
    "fold_mean": 0.8031606198935477,
    "fold_sd": 0.011436148762944263,
    "paired_vs_two_block_seed42": {
      "delta": 0.018103704875152893,
      "ci95": [
        0.00590333428025589,
        0.029796496472807108
      ],
      "n_images": 2382,
      "n_groups": 2370,
      "reps": 2000
    }
  },
  {
    "name": "HP-W4-002_b2_seed43",
    "weighted_f1": 0.7889028608383102,
    "macro_f1": 0.7716701651124122,
    "nll": 0.8198505834119494,
    "brier": 0.31401010173439176,
    "ece15": 0.09132912423173811,
    "fold_mean": 0.7883803886400471,
    "fold_sd": 0.01648372358132355,
    "paired_vs_two_block_seed42": {
      "delta": 0.0032850846843254233,
      "ci95": [
        -0.006420775195804606,
        0.013814122499886117
      ],
      "n_images": 2382,
      "n_groups": 2370,
      "reps": 2000
    }
  },
  {
    "name": "HP-W4-003_b2_seed44",
    "weighted_f1": 0.7838907093757884,
    "macro_f1": 0.7715466709801913,
    "nll": 0.8119584299003562,
    "brier": 0.31420111523036687,
    "ece15": 0.09733561101595295,
    "fold_mean": 0.783600986317322,
    "fold_sd": 0.009846536635380721,
    "paired_vs_two_block_seed42": {
      "delta": -0.00172706677819634,
      "ci95": [
        -0.011812972571373315,
        0.00965532638463641
      ],
      "n_images": 2382,
      "n_groups": 2370,
      "reps": 2000
    }
  },
  {
    "name": "ensemble_42_43",
    "weighted_f1": 0.7926164503875218,
    "macro_f1": 0.7749924537884058,
    "nll": 0.7539834584250265,
    "brier": 0.3034738645800182,
    "ece15": 0.07960138399391269,
    "paired_vs_two_block_seed42": {
      "delta": 0.006998674233537061,
      "ci95": [
        -0.0003780508713213115,
        0.014681287323955492
      ],
      "n_images": 2382,
      "n_groups": 2370,
      "reps": 2000
    }
  },
  {
    "name": "ensemble_42_44",
    "weighted_f1": 0.7931548728940772,
    "macro_f1": 0.7791712090439864,
    "nll": 0.7577224412476222,
    "brier": 0.3042031777481772,
    "ece15": 0.08012651502329969,
    "paired_vs_two_block_seed42": {
      "delta": 0.007537096740092397,
      "ci95": [
        0.00026518107713840446,
        0.015207833341867052
      ],
      "n_images": 2382,
      "n_groups": 2370,
      "reps": 2000
    }
  },
  {
    "name": "ensemble_43_44",
    "weighted_f1": 0.791818994341837,
    "macro_f1": 0.7764463894938236,
    "nll": 0.7657744531366868,
    "brier": 0.3034987685288699,
    "ece15": 0.08047257144584377,
    "paired_vs_two_block_seed42": {
      "delta": 0.006201218187852242,
      "ci95": [
        -0.003664811483679545,
        0.016568846920176464
      ],
      "n_images": 2382,
      "n_groups": 2370,
      "reps": 2000
    }
  },
  {
    "name": "ensemble_42_43_44",
    "weighted_f1": 0.7927006774958063,
    "macro_f1": 0.7754658052715816,
    "nll": 0.7383291519987917,
    "brier": 0.3001445729832295,
    "ece15": 0.07585677218457873,
    "paired_vs_two_block_seed42": {
      "delta": 0.007082901341821546,
      "ci95": [
        -0.0013118594672788168,
        0.016008302682813575
      ],
      "n_images": 2382,
      "n_groups": 2370,
      "reps": 2000
    }
  }
]

~~~
## seed_diversity.json
~~~
[
  {
    "a": "two_block_seed42",
    "b": "HP-W4-002_b2_seed43",
    "prediction_agreement": 0.9147774979009236,
    "error_disagreement": 0.06717044500419815,
    "both_wrong": 0.17506297229219145
  },
  {
    "a": "two_block_seed42",
    "b": "HP-W4-003_b2_seed44",
    "prediction_agreement": 0.910159529806885,
    "error_disagreement": 0.0709487825356843,
    "both_wrong": 0.1759026028547439
  },
  {
    "a": "HP-W4-002_b2_seed43",
    "b": "HP-W4-003_b2_seed44",
    "prediction_agreement": 0.9109991603694374,
    "error_disagreement": 0.07010915197313182,
    "both_wrong": 0.17380352644836272
  }
]

~~~
## promotion.json
~~~
{
  "screen_threshold": 0.005,
  "reference_fold4": 0.799977288916663,
  "rule": "promote four-block only if fold4 improves >=.005; require full CV and positive folds1-3 mean gain before deeper screening; no leaderboard feedback",
  "four_block_fold4": 0.8161505321320475,
  "promote_four_block": true,
  "four_block_confirmed": true,
  "llrd_fold4": 0.8049885984533075,
  "six_block_skipped": "Batch32 GPU qualification passed in isolation but full training failed with CUDA OOM during backward; no completed epoch. Preserve attempted config and completed cache, defer smaller microbatch experiment rather than delay strongest validated candidate delivery.",
  "lora": "Deferred; primary four-block result confirmed; no additional engineering or environment changes."
}

~~~
Limitations: fold4 screening is exploratory; no fitted calibration temperature; no new competition submission; no nested teachers; LoRA deferred unless primary evidence justifies it.


## Independent HP submission V2 — measured completion

{
  "architecture": "DINOv2 ViT-B/14; last four blocks; CLS; RGB224; FP32; seed42; fixed20; C4 probability",
  "training": {
    "training_seconds": 3112.877012480021,
    "final_training_loss": 0.006256826235924441,
    "peak_allocated_mib": 2435.57861328125,
    "peak_reserved_mib": 2802.0,
    "peak_host_rss_mib": 11625.65234375,
    "final_checkpoint_sha256": "3d19346d7165b40da5f2a83d9188824eed75becfa5346a2e508c7c462d718e22",
    "last_checkpoint_sha256": "e87b769f75d636396297a8392309e852199010068cad3b0433a537038b15bb7f",
    "frozen_unchanged": true,
    "restoration_exact": true,
    "epochs": 20,
    "training_count": 2985,
    "trainable_parameters": 28365322
  },
  "cache": {
    "sha256": "f14ae867b3af78eeda9675aa4aaee65db9362b398bc808fe14d3eab8757ce6bf",
    "ids_csv_sha256": "48439e7074be921727c30c9c71a156a9934572ab82d51dc30a0fa6bcb8aa09f9",
    "manifest_sha256": "48439e7074be921727c30c9c71a156a9934572ab82d51dc30a0fa6bcb8aa09f9",
    "original_manifest_sha256": "99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9",
    "split_sha256": "bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db",
    "training_ids_sha256": "b8199863fedd966cb78afb2d88ea570c79ef494047ece2d28c4dc6f77f7778dc",
    "pretrained_sha256": "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
    "prefix_boundary": 8,
    "views": [
      0,
      90,
      180,
      270
    ],
    "precision": "float32",
    "shape": [
      2985,
      4,
      257,
      768
    ],
    "bytes": 9426677888,
    "reused_development_rows": 2382,
    "extracted_training_only_fold0_rows": 603,
    "source_prefix_sha256": "583981c8e5121b859fb148411bded43123b5c9950855e7fbcc9ea9bc232c5589",
    "source_revision": "7764ea0f912e53c92e82eb78a2a1631e92725fc8",
    "preprocessing": "Wave 1 full RGB bicubic resize 224, ImageNet mean/std",
    "free_before_bytes": 39415869440,
    "free_after_bytes": 29988917248,
    "seconds": 181.09416691798833,
    "hardware": {
      "cpu_max_rss_mib": 11625.65234375,
      "peak_allocated_mib": 424.3056640625,
      "peak_reserved_mib": 2802.0,
      "temperature_c": 52,
      "gpu_utilization_pct": 0,
      "device_used_mib": 2963
    }
  },
  "inference": {
    "member": "hp",
    "scope": "test",
    "approval_sha256": "bdfcaa64ec53f07d1fd8c86e3a2c689ccc58d945cd13a6d37e16a09636daf644",
    "training_approval_sha256": "efdc2b93cc001209b0e0e80654dcfd0e0c1a80e52405eae717be081b9c2586cf",
    "training_manifest_sha256": "48439e7074be921727c30c9c71a156a9934572ab82d51dc30a0fa6bcb8aa09f9",
    "training_ids_sha256": "b8199863fedd966cb78afb2d88ea570c79ef494047ece2d28c4dc6f77f7778dc",
    "checkpoint_sha256s": [
      "3d19346d7165b40da5f2a83d9188824eed75becfa5346a2e508c7c462d718e22"
    ],
    "pretrained_sha256": "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
    "probabilities_sha256": "63a91296a9bd2a2bebf41499999a9e0ccc1120a301f0d08e2562eeafaf67d32e",
    "view_logits_sha256": "28f1dd71c246087b316fcd7d94bec398b35f04cdcb6ddbaa4f9af4b9efe4f7ed",
    "test_template_sha256": "417de953194f8497793abf5952baac3ed0ac832570979b41af6a3a026a65a73d",
    "class_order": [
      0,
      1,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9
    ],
    "images": 14736,
    "views": [
      0,
      90,
      180,
      270
    ],
    "aggregation": "equal mean of four softmax probability vectors",
    "blocks": 4,
    "prefix_boundary": 8,
    "preprocessing": "Wave 1 full RGB bicubic resize 224, ImageNet mean/std",
    "precision": "float32",
    "source_sha256": {
      "hp_independent_v2.py": "d122f4696657113e116b4283b762edd83d868b0e2a1577beca818b3f48977b65",
      "hp_independent_v1.py": "e6d6855e0341761755563dabcea44fc8c841bae81e6d37e0387cda4021e8ac0a",
      "hp_independent_v1_validation.py": "310f79bc4ee96bf4c80e52ceba4345e0cbc9e06528e4bfa11f6b0941b449dd2f",
      "hp_wave4_train.py": "62c193665556b66b6f18a760533647e5a70ede3613121d60f0f0211f497788fb",
      "hp_wave4_pipeline.py": "156ea706e3b54a21d2004842919f6aa932667ab6346efa97821db342ccc2a852",
      "hp_wave3.py": "67b2e600b1a2b0283eea3f4181c12726ca3473e0510daaa446225c994cc26884",
      "dell_gate_hp_native_v2.py": "dbbdb9a7972bddf7bdf78448de356c23b04486c23280b250381b5304e20dd95f",
      "dell_wave4_contract.py": "9e16ec6ba30435cb6c83cfed1c46451f6b072b6562c38dc1ffe759bf0a0120c3",
      "hp_foundation.py": "04b8d7ad93fd4bc02dd1987daa5b509ca7d1d82d67ecf2daf6f64935f0477826",
      "hp_wave2.py": "1565d53180d3440c033966dc1adc362d608081cbde33ad51f12ae485ed9a8f20",
      "hp_wave2_train.py": "552b5e4defc558503d86ab6048143520e099988f3f0365144cb39302cc51044a",
      "hp_wave3_train.py": "0dc193fad5c9de1a5a26ae089eca1afab0b4b697b46f58e96e65d8dbad414aa0"
    },
    "seconds": 4073.2323870719993,
    "images_per_second": 3.6177655973596,
    "hardware": {
      "cpu_max_rss_mib": 11625.65234375,
      "peak_allocated_mib": 510.39990234375,
      "peak_reserved_mib": 2802.0,
      "temperature_c": 74,
      "gpu_utilization_pct": 0,
      "device_used_mib": 2963
    },
    "uploaded": false
  },
  "validation": {
    "valid": true,
    "rows": 14736,
    "sha256": "63dc1bd95346eb529b2cf4992a7317902a25c3b9ed7b66ba2f46e505c075e892",
    "probabilities_sha256": "63a91296a9bd2a2bebf41499999a9e0ccc1120a301f0d08e2562eeafaf67d32e",
    "uploaded": false,
    "checkpoint_sha256": "3d19346d7165b40da5f2a83d9188824eed75becfa5346a2e508c7c462d718e22",
    "training_manifest_sha256": "48439e7074be921727c30c9c71a156a9934572ab82d51dc30a0fa6bcb8aa09f9",
    "training_authorization_sha256": "efdc2b93cc001209b0e0e80654dcfd0e0c1a80e52405eae717be081b9c2586cf",
    "test_authorization_sha256": "bdfcaa64ec53f07d1fd8c86e3a2c689ccc58d945cd13a6d37e16a09636daf644",
    "view_logits_verified": true,
    "normalized_probabilities": true,
    "exact_class_order": true
  },
  "submission": "/home/andre/AN2DL-HP-foundation/outputs/runs/hp/independent_submission_v2/validated_candidate/submission.csv",
  "probabilities": "/home/andre/AN2DL-HP-foundation/outputs/runs/hp/independent_submission_v2/inference/probabilities.csv",
  "manifest_sha256": "48439e7074be921727c30c9c71a156a9934572ab82d51dc30a0fa6bcb8aa09f9",
  "files_sha256": {
    "prior_integrity.json": "31dd1ce8104b3401d56e18494a0b641c47d14dd31594bbc9faa07715c01d61a4",
    "final_train.csv": "48439e7074be921727c30c9c71a156a9934572ab82d51dc30a0fa6bcb8aa09f9",
    "final_training_authorization.json": "efdc2b93cc001209b0e0e80654dcfd0e0c1a80e52405eae717be081b9c2586cf",
    "test_inference_authorization.json": "bdfcaa64ec53f07d1fd8c86e3a2c689ccc58d945cd13a6d37e16a09636daf644",
    "environment.json": "4a16c4f94d4befe2774f735e02055a47e9dc5ff5d09df7d7724458607210a9be",
    "qualification.json": "c1b32b955e9aaaf42335c6f3178db77900386a99c3c777dd138997280fa3fa7c",
    "training_prefix/metadata.json": "4968eb9bc134aa94dcd627238e5301c09e405870b114950b883eb8fb89a6a7d5",
    "training/config.json": "dd6042e0a59f9215b72ad3aab55a5e1fb20619fbb4d0f6c4154b00eca225b4a6",
    "training/history.json": "f6cbd80999a63908a28c02e57134c3713b1678b99647de44292cdbde9aaf1a93",
    "training/metrics.json": "019f810ebcdfdf7b8746ec921268f01c68c6c6ab17e062d8c26064a3ca609ddf",
    "training/final.pt": "3d19346d7165b40da5f2a83d9188824eed75becfa5346a2e508c7c462d718e22",
    "training/last.pt": "e87b769f75d636396297a8392309e852199010068cad3b0433a537038b15bb7f",
    "inference/probabilities.csv": "63a91296a9bd2a2bebf41499999a9e0ccc1120a301f0d08e2562eeafaf67d32e",
    "inference/view_logits.npz": "28f1dd71c246087b316fcd7d94bec398b35f04cdcb6ddbaa4f9af4b9efe4f7ed",
    "inference/provenance.json": "b36167967ab40417e54419a6c56b792c0a5823ef7bd2ca75bb6ba1562398f593",
    "validated_candidate/submission.csv": "63dc1bd95346eb529b2cf4992a7317902a25c3b9ed7b66ba2f46e505c075e892",
    "submission_validation.json": "08e9fb0212543ce9a2ebf7ac0644263397d0f3f891b26784a7960ed02debce68",
    "reproduction/hp_independent_v2.py": "d122f4696657113e116b4283b762edd83d868b0e2a1577beca818b3f48977b65",
    "reproduction/hp_independent_v1.py": "e6d6855e0341761755563dabcea44fc8c841bae81e6d37e0387cda4021e8ac0a",
    "reproduction/hp_independent_v1_validation.py": "310f79bc4ee96bf4c80e52ceba4345e0cbc9e06528e4bfa11f6b0941b449dd2f",
    "reproduction/hp_wave4_train.py": "62c193665556b66b6f18a760533647e5a70ede3613121d60f0f0211f497788fb",
    "reproduction/hp_wave4_pipeline.py": "156ea706e3b54a21d2004842919f6aa932667ab6346efa97821db342ccc2a852",
    "reproduction/hp_wave3.py": "67b2e600b1a2b0283eea3f4181c12726ca3473e0510daaa446225c994cc26884",
    "reproduction/dell_gate_hp_native_v2.py": "dbbdb9a7972bddf7bdf78448de356c23b04486c23280b250381b5304e20dd95f",
    "reproduction/dell_wave4_contract.py": "9e16ec6ba30435cb6c83cfed1c46451f6b072b6562c38dc1ffe759bf0a0120c3",
    "reproduction/hp_foundation.py": "04b8d7ad93fd4bc02dd1987daa5b509ca7d1d82d67ecf2daf6f64935f0477826",
    "reproduction/hp_wave2.py": "1565d53180d3440c033966dc1adc362d608081cbde33ad51f12ae485ed9a8f20",
    "reproduction/hp_wave2_train.py": "552b5e4defc558503d86ab6048143520e099988f3f0365144cb39302cc51044a",
    "reproduction/hp_wave3_train.py": "0dc193fad5c9de1a5a26ae089eca1afab0b4b697b46f58e96e65d8dbad414aa0"
  },
  "competition_f1": null,
  "uploaded": false,
  "limitations": [
    "Development OOF is not competition F1; fold0 included in fitting, never scored; original clean policy excludes uncertain/corrupted examples; single fixed seed; no test-dependent tuning."
  ],
  "development_reference": {
    "weighted_f1": 0.8037214810291377,
    "macro_f1": 0.7905142947441927,
    "paired_ci95": [
      0.00590333428025589,
      0.029796496472807108
    ]
  }
}

Use of AI and External Tools: ChatGPT GPT-6.2 assisted code and execution via remote shell MCP; independent Astra 6.2 review reported by the team. Exact dependency versions in environment.json. General-purpose DINOv2 weights only; no external astronomy data or automatic Kaggle upload.


## Heterogeneous competition submission V3 — 2026-11-26

Fixed pre-evaluated probability combination: HP4 seed42 0.50, X58 Shared C4 seed42 0.25, X58 Shared C4 seed43 0.25. Development weighted F1 0.81110136962214, paired gain versus HP4 +0.007379888593002315, CI [-0.0006071830192600963, 0.015526132559082204]. No new training or inference; no public leaderboard tuning. All three source training manifests identical and checkpoint provenance verified; X58 ordinary internal C4 matched all eight development configurations. HP4 external C4 probability mean retained. No calibration or renormalization. SHA-256 verified input receipts, atomic publication and independent Decimal reproduction on Dell. 731/14736 argmax disagreements vs HP4, not accuracy claims. Existing validator passed. AI assistance: ChatGPT GPT-6.2 via MCP, no other new external data/tools beyond existing remote shell, Python and authenticated SSH. Public score unknown; no automatic upload.

{
  "completion": {
    "status": "validated",
    "rows": 14736,
    "weights": {
      "hp4": 0.5,
      "x58_seed42": 0.25,
      "x58_seed43": 0.25
    },
    "disagreements_vs_hp4": 731,
    "agreements_vs_hp4": 14005,
    "disagreement_fraction": 0.04960640608034745,
    "development_weighted_f1": 0.81110136962214,
    "public_kaggle_f1": null,
    "submission_sha256": "9d579ce142a04333452c485727ad9b7b39d57084e786c2126a97eafe7ad4075e",
    "probabilities_sha256": "dee31c3375179527ab14df5884078269d84f68a444cd30c9b0dd6b182d5ea415",
    "validation": {
      "valid": true,
      "rows": 14736,
      "unique_identifiers": 14736,
      "missing_identifiers": 0,
      "official_order": true,
      "schema": [
        "id",
        "label"
      ],
      "class_order": [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9
      ],
      "finite": true,
      "nonnegative": true,
      "normalized": true,
      "normalization_tolerance": 1e-05,
      "max_row_sum_error": 1.2640994995205546e-07,
      "labels_match_argmax": true,
      "independent_regrouped_max_abs_delta": 1.1102230246251565e-16,
      "independent_argmax_mismatches": 0,
      "sha256": "9d579ce142a04333452c485727ad9b7b39d57084e786c2126a97eafe7ad4075e",
      "probabilities_sha256": "dee31c3375179527ab14df5884078269d84f68a444cd30c9b0dd6b182d5ea415",
      "uploaded": false
    },
    "runtime_seconds": 1.1800989939947613,
    "limitations": [
      "Disagreements on unlabeled test data are not correctness measurements.",
      "Development blend gain is statistically uncertain; paired CI includes zero.",
      "No new training, inference, test-distribution-based tuning or automatic upload."
    ],
    "hp_submission_path": "/home/andre/AN2DL-HP-foundation/outputs/runs/hp/heterogeneous_submission_v3/submission.csv",
    "dell_submission_path": "/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/hp/heterogeneous_submission_v3/submission.csv",
    "established_validator": {
      "valid": true,
      "rows": 14736,
      "sha256": "9d579ce142a04333452c485727ad9b7b39d57084e786c2126a97eafe7ad4075e",
      "probabilities_sha256": "dee31c3375179527ab14df5884078269d84f68a444cd30c9b0dd6b182d5ea415",
      "uploaded": false
    }
  },
  "dell_verification": {
    "valid": true,
    "independent_method": "Decimal (2*HP4+X58-42+X58-43)/4",
    "rows": 14736,
    "max_abs_probability_delta": "2E-16",
    "argmax_mismatches": 0,
    "disagreements_vs_hp4": 731,
    "submission_sha256": "9d579ce142a04333452c485727ad9b7b39d57084e786c2126a97eafe7ad4075e",
    "probabilities_sha256": "dee31c3375179527ab14df5884078269d84f68a444cd30c9b0dd6b182d5ea415",
    "transfer_files_verified": 8,
    "transfer": "authenticated SSH",
    "manifest_sha256": "75fd33b7d1472fb593f7d8eaa45ba8462b5800a96e71bd4527192a30a5560b54",
    "hp_source": "/home/andre/AN2DL-HP-foundation/outputs/runs/hp/heterogeneous_submission_v3",
    "dell_destination": "/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/hp/heterogeneous_submission_v3",
    "verified_at": "2026-11-26T18:35:25.292249+01:00"
  }
}


## Wave 5 — strict audit and initial measured results

# HP Wave 5 — Advanced foundation adaptation
**Status:** Interim: audit, frozen probes and qualification measured; adaptation fits incomplete
## 1. Executive summary and historical context
Team-reported public scores: HP2 .7846, previous team best .8026, HP4/X58-42 .8274, HP4/X58-42/43 .8282. Historical HP4 OOF .803721; V3 OOF .811101. These are not strict Wave 5 metrics and were not used to tune experiments.
Astra's most consequential finding is the conservative identity firewall, not new labels. Refit matched HP4 under that firewall before attributing gains to architecture.
## 2. Dataset audit and source-family isolation
Strict development membership: 2104 rows / 2097 safety groups; 278 historical clean development rows excluded. Folds {'1': 515, '2': 531, '3': 533, '4': 525}. Manifest SHA-256 2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8. All four Astra pilot manifests checked against original clean IDs, labels, folds, original groups and safety ledger. No fold0 pixels or related families enter research.
Astra: 4,328 labelled files, 2,985 clean rows representing 2,982 inferred source families, 328/332 overlays linked to clean, 993/996 grey rows linked to clean; no verified new independent labels. 272 cross-fold or locked-family embargoes plus six conflicting clean labels. Seven training-side borderlines require human review. Brightness restoration reduced pixel error without evidence of improved morphology; guarded shifts and conditional 0/6/7 losses failed gates. Do not repeat automatic recovery or relabeling.
## 3. Hardware, precision and cache audit
GPU NVIDIA GeForce GTX 1050, capability [6, 1]; Python 3.12.3, torch 2.14.1+cu126, CUDA 12.6. Native BF16 supported: False. Host CUDA works unlike Astra's sandbox. Previous six-block batch32 OOM during backward included optimizer/gradient/activation and resident device memory; one isolated step was insufficient. New qualification compares partitions of effective batch32, runs four real updates including AdamW state, checks gradients/frozen hashes and saves/restores state.
FP32 retained: historical ViT-B batch8 frozen FP32 15.51 img/s vs FP16 8.96 img/s; this is not a claim about every FP16 training regime. Verified existing block8 and block6 prefix caches are indexed only by eligible IDs. No new multi-GiB cache or deletion. Full-depth Q/V LoRA requires raw training rendering and checkpointing, no reusable transformer prefix. Gradient accumulation reduces activation footprint, actual last effective batch normalization is preserved, stochastic dropout/rounding may differ.
| experiment | parameters | micro | accum | allocated | reserved | gradient_l2 | img_s | estimated_fold_s | safe | merge_error |
|---|---|---|---|---|---|---|---|---|---|---|
| hp4_control | 28365322 | 32 | 1 | 2447.000977 | 2690.000000 | 0.000001 | 19.098836 | 1675.494797 | True | None |
| six_block | 42544138 | 16 | 2 | 2225.984375 | 2480.000000 | 0.000001 | 12.595421 | 2540.605766 | True | None |
## 4. Frozen representation screen
| experiment | weighted_f1 | macro_f1 | nll | ece15 | trainable_parameters | seconds | exposures | updates |
|---|---|---|---|---|---|---|---|---|
| base_cls | 0.585498 | 0.529987 | 1.098948 | 0.093589 | 9226 | 2.344296 | 37896 | 600 |
| base_radial | 0.674170 | 0.652014 | 0.866589 | 0.045324 | 27658 | 0.525565 | 37896 | 600 |
| base_cls_radial | 0.688742 | 0.675821 | 0.855274 | 0.048726 | 36874 | 0.582386 | 37896 | 600 |
| small_cls_radial | 0.599259 | 0.549354 | 1.018352 | 0.063356 | 18442 | 0.460230 | 37896 | 600 |
| base_cls_radial_intermediate8 | 0.704080 | 0.683421 | 0.823942 | 0.059025 | 64522 | 0.775031 | 37896 | 600 |
The base CLS+radial+intermediate8 vector is the strongest observed frozen probe. Three annuli preserve radial information lost in global pooling. The block-8 patch means are appended to the final CLS/radial vector. All probes use per-image LayerNorm, fixed 24 epochs and matched exposures. This is frozen-head evidence, not proof of fine-tuned HP4 superiority. Final-layer CLS+radial passed the predeclared gate for an independent HP4 head ablation; multilevel adaptive heads remain a hypothesis.
Existing pinned DINOv2-S/B weights compared. Official ViT-L/14 is a 300M-parameter generic LVD-142M pretrained backbone, Apache-2.0 (https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md). Official weight HEAD HTTP 200, 1,217,586,395 bytes. New download and other families deferred pending current eligibility confirmation and bounded compute. No evidence that a different family is better or worse.
## 5. Controlled adaptation and PEFT
HP4 uses the same architecture, seed, dropout, LR, weight decay, schedule and random C4 as Wave4. Strict membership differs. Six original trainable blocks use micro16/accum2. Hybrid Q/V rank8 alpha16 adapters on blocks7–8 plus original last four blocks use block6 prefix, adapter LR3e-4. Full-depth Q/V rank8 freezes all original transformer weights, learns Q/V updates across 12 blocks plus CLS head, micro8/accum4 with non-reentrant activation checkpointing. LoRA initializes B=0; Q,V updates scale by alpha/rank=2, K unchanged. Qualification checks merged Q/V logits without mutating original weights.
Fixed20, effective32, one view per source per epoch, matched exposure and optimizer updates within a fold. No evaluation-selected checkpoint. Each candidate requires realistic memory and compute qualification.
No completed fits in this scope.
## 6. Small-data generalization and robustness
Compare loss, weighted/macro F1, NLL/Brier/ECE, targeted 0↔7 and 6↔7 errors, per-class precision/recall/F1 and class-normalized confusion. No fitted temperature, repeated class-weight or layerwise-LR grid. C4 view agreement, single-view score and separate horizontal reflection stress on fold4 are descriptive. Seed42 fixed; strict seed replication needed after architecture evidence.
## 7. Complete strict OOF results and uncertainty
No completed fits in this scope.
Fold4 is exploratory. Paired group bootstrap intervals condition on fitted models and repeatedly explored folds, not complete model-selection or seed uncertainty. Historical HP4 is not a matched strict control.
## 8. Corruption-aware adaptation and ensemble dependency
Dell historical fold4 seed42 stageD results inspected without reading test statistics: permutation augmentation clean .742443→.745260, synthetic mixture_A .650533→.725232. One exploratory split, no strict confirmation or refreshed eligibility. No HP corruption intervention. When independently validated, transform training images before prefix extraction using a bounded identity-verified variant bank, match exposures, never reuse untransformed features.
Historical HP4 and X58 fits use older duplicate-family safeguards. Restricting their predictions to strict IDs does not undo training leakage risks. Strict X58 seed42/43 OOF on this exact membership needed for valid fixed 50/50 and 50/25/25 comparisons. Strict manifest already delivered to Dell. No historical ensemble used for promotion.
## 9. Decisions and next research direction
Protocol gates frozen before adapted candidate results: >=0.005 weighted gain, no >0.005 macro drop, no >0.10 NLL increase, <=3 added targeted errors, realistic memory/runtime. At most two passing candidates receive rotating-fold confirmation; standalone confirmation requires >=0.005 pooled gain and gains on at least two of three confirmation folds. No final fit/submission authorized. Ensemble complementarity unresolved.
~~~json
{}
~~~
## 10. Reproduction, artifacts and limitations
Reproduce.md, protocol.json, audit.json and all source hashes define the run. Existing V1/V2/V3 digests verified. All new histories, checkpoints, configs, metrics and predictions saved. Transfer omits large caches and optimizer states. No Git commit/push, no competition-data research, no Kaggle upload. Live rules unavailable on recheck; existing authorized generic DINOv2 only. Instructor logbook checked Nov26; course RAG transfer learning vs fine-tuning, 2026_AN2DL_08_CNN_TL_Data_Scarcity.pdf p122. AI assistance: ChatGPT GPT-6.2 via MCP shell; team-reported Astra 6.2 and Dell Opus independent investigations. Exact dependencies recorded, no invented version identifiers.
Initial probe-summary helper expected a prediction column; fixed by deriving argmax from saved probabilities, all five fitted artifacts preserved without refitting.
Interim limitations: HP4 control running. Six-block sustained training, LoRA predictive quality, full-depth feasibility, confirmation and best strict standalone model not yet known. Four-step qualification does not certify sustained training.


## Wave 5 — measured final research

# HP Wave 5 — Advanced foundation adaptation
**Status:** Primary research complete (conditional dependencies may remain)
## 1. Executive summary and historical context
Team-reported public scores: HP2 .7846, previous team best .8026, HP4/X58-42 .8274, HP4/X58-42/43 .8282. Historical HP4 OOF .803721; V3 OOF .811101. These are not strict Wave 5 metrics and were not used to tune experiments.
Astra's most consequential finding is the conservative identity firewall, not new labels. Refit matched HP4 under that firewall before attributing gains to architecture.
## 2. Dataset audit and source-family isolation
Strict development membership: 2104 rows / 2097 safety groups; 278 historical clean development rows excluded. Folds {'1': 515, '2': 531, '3': 533, '4': 525}. Manifest SHA-256 2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8. All four Astra pilot manifests checked against original clean IDs, labels, folds, original groups and safety ledger. No fold0 pixels or related families enter research.
Astra: 4,328 labelled files, 2,985 clean rows representing 2,982 inferred source families, 328/332 overlays linked to clean, 993/996 grey rows linked to clean; no verified new independent labels. 272 cross-fold or locked-family embargoes plus six conflicting clean labels. Seven training-side borderlines require human review. Brightness restoration reduced pixel error without evidence of improved morphology; guarded shifts and conditional 0/6/7 losses failed gates. Do not repeat automatic recovery or relabeling.
## 3. Hardware, precision and cache audit
GPU NVIDIA GeForce GTX 1050, capability [6, 1]; Python 3.12.3, torch 2.14.1+cu126, CUDA 12.6. Native BF16 supported: False. Host CUDA works unlike Astra's sandbox. Previous six-block batch32 OOM during backward included optimizer/gradient/activation and resident device memory; one isolated step was insufficient. New qualification compares partitions of effective batch32, runs four real updates including AdamW state, checks gradients/frozen hashes and saves/restores state.
FP32 retained: historical ViT-B batch8 frozen FP32 15.51 img/s vs FP16 8.96 img/s; this is not a claim about every FP16 training regime. Verified existing block8 and block6 prefix caches are indexed only by eligible IDs. No new multi-GiB cache or deletion. Full-depth Q/V LoRA requires raw training rendering and checkpointing, no reusable transformer prefix. Gradient accumulation reduces activation footprint, actual last effective batch normalization is preserved, stochastic dropout/rounding may differ.
| experiment | parameters | micro | accum | allocated | reserved | gradient_l2 | img_s | estimated_fold_s | safe | merge_error |
|---|---|---|---|---|---|---|---|---|---|---|
| full_qv_r8 | 302602 | 8 | 4 | 541.432129 | 1364.000000 | 0.000001 | 4.954982 | 6458.146187 | True | 0.000003 |
| hp4_cls_radial | 28388362 | 32 | 1 | 2447.352539 | 2710.000000 | 0.000001 | 17.990008 | 1778.765224 | True | None |
| hp4_control | 28365322 | 32 | 1 | 2447.000977 | 2690.000000 | 0.000001 | 19.098836 | 1675.494797 | True | None |
| hybrid_qv_r8 | 28414474 | 16 | 2 | 1893.704102 | 2094.000000 | 0.000001 | 13.796526 | 2319.424498 | True | 0.000003 |
| six_block | 42544138 | 16 | 2 | 2225.984375 | 2480.000000 | 0.000001 | 12.595421 | 2540.605766 | True | None |
## 4. Frozen representation screen
| experiment | weighted_f1 | macro_f1 | nll | ece15 | trainable_parameters | seconds | exposures | updates |
|---|---|---|---|---|---|---|---|---|
| base_cls | 0.585498 | 0.529987 | 1.098948 | 0.093589 | 9226 | 2.344296 | 37896 | 600 |
| base_radial | 0.674170 | 0.652014 | 0.866589 | 0.045324 | 27658 | 0.525565 | 37896 | 600 |
| base_cls_radial | 0.688742 | 0.675821 | 0.855274 | 0.048726 | 36874 | 0.582386 | 37896 | 600 |
| small_cls_radial | 0.599259 | 0.549354 | 1.018352 | 0.063356 | 18442 | 0.460230 | 37896 | 600 |
| base_cls_radial_intermediate8 | 0.704080 | 0.683421 | 0.823942 | 0.059025 | 64522 | 0.775031 | 37896 | 600 |
The base CLS+radial+intermediate8 vector is the strongest observed frozen probe. Three annuli preserve radial information lost in global pooling. The block-8 patch means are appended to the final CLS/radial vector. All probes use per-image LayerNorm, fixed 24 epochs and matched exposures. This is frozen-head evidence, not proof of fine-tuned HP4 superiority. Final-layer CLS+radial passed the predeclared gate for an independent HP4 head ablation; multilevel adaptive heads remain a hypothesis.
Existing pinned DINOv2-S/B weights compared. Official ViT-L/14 is a 300M-parameter generic LVD-142M pretrained backbone, Apache-2.0 (https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md). Official weight HEAD HTTP 200, 1,217,586,395 bytes. New download and other families deferred pending current eligibility confirmation and bounded compute. No evidence that a different family is better or worse.
## 5. Controlled adaptation and PEFT
HP4 uses the same architecture, seed, dropout, LR, weight decay, schedule and random C4 as Wave4. Strict membership differs. Six original trainable blocks use micro16/accum2. Hybrid Q/V rank8 alpha16 adapters on blocks7–8 plus original last four blocks use block6 prefix, adapter LR3e-4. Full-depth Q/V rank8 freezes all original transformer weights, learns Q/V updates across 12 blocks plus CLS head, micro8/accum4 with non-reentrant activation checkpointing. LoRA initializes B=0; Q,V updates scale by alpha/rank=2, K unchanged. Qualification checks merged Q/V logits without mutating original weights.
Fixed20, effective32, one view per source per epoch, matched exposure and optimizer updates within a fold. No evaluation-selected checkpoint. Each candidate requires realistic memory and compute qualification.
| experiment | fold | weighted_f1 | macro_f1 | accuracy | nll | brier | ece15 | final_loss | seconds | peak_allocated_mib | peak_reserved_mib | training_exposures | optimizer_updates | inference_seconds | targeted_confusions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hp4_cls_radial | 1 | 0.777502 | 0.771618 | 0.778641 | 1.009145 | 0.357662 | 0.145669 | 0.004603 | 1664.876063 | 2435.305176 | 2658.000000 | 31780 | 1000 | 49.395486 | {'0_7': 15, '6_7': 20} |
| hp4_cls_radial | 2 | 0.790695 | 0.785422 | 0.794727 | 1.078508 | 0.328935 | 0.121280 | 0.000902 | 1644.959192 | 2435.305176 | 2658.000000 | 31460 | 1000 | 48.185030 | {'0_7': 17, '6_7': 19} |
| hp4_cls_radial | 3 | 0.812837 | 0.781713 | 0.818011 | 0.961337 | 0.303520 | 0.102212 | 0.001120 | 1645.282800 | 2435.305176 | 2658.000000 | 31420 | 1000 | 49.162637 | {'0_7': 14, '6_7': 15} |
| hp4_cls_radial | 4 | 0.813119 | 0.794647 | 0.817143 | 0.947258 | 0.299049 | 0.099816 | 0.000915 | 1667.305999 | 2435.305176 | 2658.000000 | 31580 | 1000 | 52.364219 | {'0_7': 20, '6_7': 12} |
| hp4_control | 1 | 0.783357 | 0.768471 | 0.786408 | 0.960680 | 0.347572 | 0.131058 | 0.007966 | 1655.497958 | 2434.953613 | 2638.000000 | 31780 | 1000 | 46.682012 | {'0_7': 18, '6_7': 22} |
| hp4_control | 2 | 0.774564 | 0.772299 | 0.781544 | 0.967290 | 0.339549 | 0.139361 | 0.002842 | 1633.369513 | 2434.953613 | 2638.000000 | 31460 | 1000 | 46.943249 | {'0_7': 25, '6_7': 17} |
| hp4_control | 3 | 0.804277 | 0.789407 | 0.806754 | 0.914018 | 0.301834 | 0.113606 | 0.002463 | 1644.146868 | 2434.953613 | 2638.000000 | 31420 | 1000 | 48.838665 | {'0_7': 17, '6_7': 18} |
| hp4_control | 4 | 0.792098 | 0.756183 | 0.796190 | 0.852256 | 0.312027 | 0.116086 | 0.004477 | 1643.339002 | 2434.953613 | 2638.000000 | 31580 | 1000 | 46.814238 | {'0_7': 18, '6_7': 14} |
| hybrid_qv_r8 | 4 | 0.805840 | 0.794546 | 0.809524 | 0.764126 | 0.295876 | 0.100891 | 0.002950 | 2272.346257 | 1887.260254 | 2086.000000 | 31580 | 1000 | 70.229901 | {'0_7': 15, '6_7': 14} |
| six_block | 1 | 0.785452 | 0.769066 | 0.788350 | 0.954689 | 0.342405 | 0.141297 | 0.008715 | 2478.378996 | 2219.772949 | 2492.000000 | 31780 | 1000 | 74.032388 | {'0_7': 13, '6_7': 20} |
| six_block | 2 | 0.813631 | 0.811351 | 0.815443 | 0.957691 | 0.317986 | 0.125622 | 0.001377 | 2445.580061 | 2219.772949 | 2492.000000 | 31460 | 1000 | 74.917220 | {'0_7': 18, '6_7': 15} |
| six_block | 3 | 0.829924 | 0.809196 | 0.833021 | 0.736718 | 0.262033 | 0.094918 | 0.007601 | 2440.349923 | 2219.772949 | 2492.000000 | 31420 | 1000 | 73.947438 | {'0_7': 16, '6_7': 15} |
| six_block | 4 | 0.833884 | 0.816986 | 0.838095 | 0.629306 | 0.259174 | 0.079081 | 0.013502 | 2462.757937 | 2219.772949 | 2492.000000 | 31580 | 1000 | 75.232067 | {'0_7': 14, '6_7': 10} |
## 6. Small-data generalization and robustness
Compare loss, weighted/macro F1, NLL/Brier/ECE, targeted 0↔7 and 6↔7 errors, per-class precision/recall/F1 and class-normalized confusion. No fitted temperature, repeated class-weight or layerwise-LR grid. C4 view agreement, single-view score and separate horizontal reflection stress on fold4 are descriptive. Seed42 fixed; strict seed replication needed after architecture evidence.
## 7. Complete strict OOF results and uncertainty
| experiment | weighted_f1 | macro_f1 | accuracy | nll | brier | ece15 | mean_fold_f1 | sd_fold_f1 | confirmation_folds123_mean | trainable_parameters | seconds | paired_vs_strict_hp4 | confirmed_standalone_gain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hp4_control | 0.789585 | 0.775482 | 0.792776 | 0.923473 | 0.325091 | 0.121776 | 0.788574 | 0.012682 | 0.787400 | 28365322 | 6576.353342 | — | — |
| six_block | 0.816131 | 0.803430 | 0.818916 | 0.819038 | 0.295114 | 0.106566 | 0.815723 | 0.022002 | 0.809669 | 42544138 | 9827.066917 | {'delta': 0.026545586317510916, 'ci95': [0.015230154709848193, 0.03807459795380803], 'n_images': 2104, 'n_groups': 2097, 'reps': 2000} | True |
| hp4_cls_radial | 0.798970 | 0.783775 | 0.802281 | 0.999495 | 0.322071 | 0.112823 | 0.798538 | 0.017522 | 0.793678 | 28388362 | 6622.424053 | {'delta': 0.009384777067063088, 'ci95': [-0.002492361009146626, 0.02115118149285772], 'n_images': 2104, 'n_groups': 2097, 'reps': 2000} | True |
Fold4 is exploratory. Paired group bootstrap intervals condition on fitted models and repeatedly explored folds, not complete model-selection or seed uncertainty. Historical HP4 is not a matched strict control.
## 8. Corruption-aware adaptation and ensemble dependency
Dell historical fold4 seed42 stageD results inspected without reading test statistics: permutation augmentation clean .742443→.745260, synthetic mixture_A .650533→.725232. One exploratory split, no strict confirmation or refreshed eligibility. No HP corruption intervention. When independently validated, transform training images before prefix extraction using a bounded identity-verified variant bank, match exposures, never reuse untransformed features.
Historical HP4 and X58 fits use older duplicate-family safeguards. Restricting their predictions to strict IDs does not undo training leakage risks. Strict X58 seed42/43 OOF on this exact membership needed for valid fixed 50/50 and 50/25/25 comparisons. Strict manifest already delivered to Dell. No historical ensemble used for promotion.
## 9. Decisions and next research direction
Protocol gates frozen before adapted candidate results: >=0.005 weighted gain, no >0.005 macro drop, no >0.10 NLL increase, <=3 added targeted errors, realistic memory/runtime. At most two passing candidates receive rotating-fold confirmation; standalone confirmation requires >=0.005 pooled gain and gains on at least two of three confirmation folds. No final fit/submission authorized. Ensemble complementarity unresolved.
~~~json
{
  "hp4_control": {
    "status": "screen_complete",
    "fold4": 0.7920975755965457
  },
  "six_block": {
    "status": "screen_complete",
    "comparison": {
      "weighted_delta": 0.04178686233943152,
      "macro_delta": 0.060802574056292524,
      "nll_delta": -0.22294986248016357,
      "targeted_confusion_delta": -8,
      "paired": {
        "delta": 0.04178686233943152,
        "ci95": [
          0.014957801862272722,
          0.07226627536564113
        ],
        "n_images": 525,
        "n_groups": 525,
        "reps": 2000
      },
      "screen_pass": true
    }
  },
  "hybrid_qv_r8": {
    "status": "screen_complete",
    "comparison": {
      "weighted_delta": 0.01374229324870091,
      "macro_delta": 0.038362578107613454,
      "nll_delta": -0.0881299376487732,
      "targeted_confusion_delta": -3,
      "paired": {
        "delta": 0.01374229324870091,
        "ci95": [
          -0.007952877047499193,
          0.0361505189979047
        ],
        "n_images": 525,
        "n_groups": 525,
        "reps": 2000
      },
      "screen_pass": true
    }
  },
  "full_qv_r8": {
    "status": "qualification_budget_or_memory_stop",
    "qualification": {
      "experiment": "full_qv_r8",
      "spec": {
        "blocks": 12,
        "pooling": "cls",
        "micro": 8,
        "mode": "full_lora",
        "checkpointing": true
      },
      "trainable_parameters": 302602,
      "effective_batch": 32,
      "accum": 4,
      "gradient_equivalence_microbatches": [
        8,
        4
      ],
      "gradient_relative_l2": 9.489949001158111e-07,
      "gradient_equivalence_scope": "dropout disabled, same 32 examples; stochastic dropout/rounding differ during actual training",
      "optimizer_updates": 4,
      "training_losses": [
        2.59343945980072,
        2.4185795187950134,
        2.733387053012848,
        2.32743239402771
      ],
      "seconds": 25.832584746007342,
      "images_per_second": 4.954982293043035,
      "estimated_fold_training_seconds": 6458.1461865018355,
      "hardware": {
        "cpu_max_rss_mib": 1370.56640625,
        "peak_allocated_mib": 541.43212890625,
        "peak_reserved_mib": 1364.0,
        "temperature_c": 84,
        "gpu_utilization_pct": 100,
        "device_used_mib": 1525
      },
      "physical_gpu_mib": 4031.875,
      "safe": true,
      "frozen_unchanged": true,
      "all_trainable_tensors_changed": true,
      "restore_exact": true,
      "merge_max_abs_logit_error": 2.592802047729492e-06,
      "checkpoint_sha256": "aa462b39b85900b969a52f06630c4870b3c2d32058552450e2a44453a0fcdf31",
      "strict_manifest_sha256": "2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8",
      "pretrained": {
        "model": "dinov2_vitb14",
        "checkpoint_sha256": "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
        "checkpoint_url": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
        "revision": "7764ea0f912e53c92e82eb78a2a1631e92725fc8",
        "source": "https://github.com/facebookresearch/dinov2",
        "license_code": "Apache-2.0",
        "license_weights": "Apache-2.0",
        "pretraining": "DINOv2 self-supervised teacher-student distillation, LVD-142M general-purpose",
        "parameters": 86580480
      }
    }
  },
  "hp4_cls_radial": {
    "status": "screen_complete",
    "comparison": {
      "weighted_delta": 0.021021633546567386,
      "macro_delta": 0.03846401626610807,
      "nll_delta": 0.09500271081924438,
      "targeted_confusion_delta": 0,
      "paired": {
        "delta": 0.021021633546567386,
        "ci95": [
          -0.0009059188072997296,
          0.04327898478695614
        ],
        "n_images": 525,
        "n_groups": 525,
        "reps": 2000
      },
      "screen_pass": true
    }
  },
  "promotion_policy": {
    "promoted": [
      "six_block",
      "hp4_cls_radial"
    ],
    "reason": "predeclared gate and bounded two-candidate confirmation budget"
  },
  "eight_or_all_conventional": {
    "status": "deferred",
    "reason": "Six-block conventional isolates depth first; no incompatible new multi-GiB cache, all-depth original-weight training not attempted."
  },
  "alternate_family": {
    "status": "deferred",
    "reason": "Existing S/B probes are complete. Official ViT-L general-purpose weights available, 1.217 GB; live Kaggle rules could not be refreshed; prioritize validated environment and adaptation. No new checkpoints downloaded in this run."
  },
  "corruption_augmentation": {
    "status": "deferred",
    "reason": "Dell stageD permutation screen is single-fold/single-seed under historical membership; no strict confirmation and live eligibility not established."
  },
  "ensemble": {
    "status": "blocked",
    "reason": "Historical X58 OOF fits used older family membership; strict X58 OOF needed. No historical predictions used for promotion or blending on strict rows."
  }
}
~~~
## 10. Reproduction, artifacts and limitations
Reproduce.md, protocol.json, audit.json and all source hashes define the run. Existing V1/V2/V3 digests verified. All new histories, checkpoints, configs, metrics and predictions saved. Transfer omits large caches and optimizer states. No Git commit/push, no competition-data research, no Kaggle upload. Live rules unavailable on recheck; existing authorized generic DINOv2 only. Instructor logbook checked Nov26; course RAG transfer learning vs fine-tuning, 2026_AN2DL_08_CNN_TL_Data_Scarcity.pdf p122. AI assistance: ChatGPT GPT-6.2 via MCP shell; team-reported Astra 6.2 and Dell Opus independent investigations. Exact dependencies recorded, no invented version identifiers.
Initial probe-summary helper expected a prediction column; fixed by deriving argmax from saved probabilities, all five fitted artifacts preserved without refitting.
## 11. Explicit research answers
Six or more: Six-block fixed20 training completed.
LoRA: Matched hybrid/full QV comparisons above; no unconditional claim.
Full depth: Not established; see qualification and budget decisions.
Alternative family: not tested, S vs B measured. Spatial representation: strong frozen evidence; matched HP4 CLS+radial pilot completed.
Corruption-aware: not tested; Dell dependency unresolved. Best complete standalone: six_block 0.816131 (strict OOF; see confirmation).
Best heterogeneous contribution: not established, strict X58 unavailable. Abandon unsupported grey/alien recovery and failed Astra shift/loss interventions, reject adaptation arms failing gates. Next: strict X58, independently confirm promising architectures and seed sensitivity, separate authorized competition proposal only if warranted.


## Independent HP6 submission V3 — measured completion

{
  "architecture": "DINOv2 ViT-B/14, last six blocks, CLS, seed42, FP32, micro16 accum2, fixed20, C4 probability average",
  "development_reference": {
    "passed": true,
    "strict_manifest_sha256": "2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8",
    "protocol_sha256": "f970af59fe26bfaa83c49be772a00efa157171ff253dcfd32ffd24be6a0bdd80",
    "wave5_oof_summary_sha256": "69556d0ed29106c4a38d3e3f9f3e6a257af99ee4c0ab2bdd06cad3ff870ca23f",
    "wave5_decisions_sha256": "083eb23a591fd1b0aa1754e0ea8325a4d3043caff7c18f5f4c24ec63f2ddf620",
    "results": {
      "hp4_control": {
        "weighted_f1": 0.789585279035625,
        "macro_f1": 0.7754822981915057,
        "nll": 0.9234730223465855,
        "ece15": 0.12177567230038021,
        "folds": [
          {
            "fold": 1,
            "weighted_f1": 0.7833573591248797,
            "macro_f1": 0.7684713138128816,
            "config_sha256": "941e0e2b59eda748279650e05f7012962a44a9d4c692c175bbc5498f3f33f6d2",
            "probabilities_sha256": "4b988edadfdaa5278f213b2e83cd0b28242744df9c4f804997dff6dc7e3dd400",
            "checkpoint_sha256": "617aa0a31d83b03858693b95063277d29a497224f5a90a1c183b66e5acf78bdc"
          },
          {
            "fold": 2,
            "weighted_f1": 0.7745643841309288,
            "macro_f1": 0.7722994415642646,
            "config_sha256": "6c113e8687ed6c64ef91283ff4178bd8d1b184e3d7afb774770f1165c5d1bce3",
            "probabilities_sha256": "44184ebfdd956ee32d3426619682bbf0f85f08e8712cf10f0c47d04a586a0e53",
            "checkpoint_sha256": "5bc2c993c1ced9474f89a86c914b81cd5ca9fcaa1a68b82d2d7105fd841edb94"
          },
          {
            "fold": 3,
            "weighted_f1": 0.8042770187387838,
            "macro_f1": 0.7894070660542143,
            "config_sha256": "5badff0db2cd6cb80155a0ba0e42b22af8222a0761043aac64500e4f42ee8b48",
            "probabilities_sha256": "ef76e4a8982caeed2c3c5f3ee6de1956784b603dbd644e69d6239de2bcf14f9f",
            "checkpoint_sha256": "19736907019f932ed31e2645fd85970ad252bb143f42ab3ef7d239cee2683f4c"
          },
          {
            "fold": 4,
            "weighted_f1": 0.7920975755965457,
            "macro_f1": 0.7561834412219219,
            "config_sha256": "946de37bbaf4d7521ddf3aab5b81a82ad1d1d52e34716d4ddf50507b20b4a810",
            "probabilities_sha256": "4dd661caeeca6a06abc96d293737a3029af75e4bd5821d8b3a6c5133d8278240",
            "checkpoint_sha256": "7e2acf430f9c1d5e65f1c6663b0aa845986bc3997ae258483e9db898a83e31c9"
          }
        ],
        "mean123": 0.7873995873315307
      },
      "six_block": {
        "weighted_f1": 0.816130865353136,
        "macro_f1": 0.8034304867131083,
        "nll": 0.8190377133588704,
        "ece15": 0.10656574307509499,
        "folds": [
          {
            "fold": 1,
            "weighted_f1": 0.7854515825964712,
            "macro_f1": 0.7690657298834103,
            "config_sha256": "37c0a9dccaadf2d47739ccce77739594f547899aaaba27797610649f3425e9eb",
            "probabilities_sha256": "65e6ef19e28edda7b3a76f1b6d38b7f8ef64eb91d96d5256a86a8fb505338ebc",
            "checkpoint_sha256": "d7a7ceea765a57a052c736f6449a24a7b6b3ce01acc23eca1b972e9d1425db2a"
          },
          {
            "fold": 2,
            "weighted_f1": 0.8136307130925778,
            "macro_f1": 0.8113508603618153,
            "config_sha256": "6d5a0109a4b652be678ec517256d388f3a98b7f924868dd1cc6dfa28c828eb59",
            "probabilities_sha256": "952523575a039f1675c17390c259c945bb3f48425147d3d3b27b9d96566e98a9",
            "checkpoint_sha256": "80e265e5d02f7b21f9c1980e4faee81922d7f5badcee57c611e24c52a899b34c"
          },
          {
            "fold": 3,
            "weighted_f1": 0.8299236611561192,
            "macro_f1": 0.8091960005718922,
            "config_sha256": "ea0d668678da773e4ba9a56fadb34f5b2a45eb4d3c9cb02f4ecf97bffce432a2",
            "probabilities_sha256": "fe4313ab07c93c1214ff7d9a935035ad99823722d59b163c1ad7fd554bdb3a7c",
            "checkpoint_sha256": "fa0e7606c96519cd2b9399aa55a4606a43cf8f3e35b49ef3d58fa88b8e2c184d"
          },
          {
            "fold": 4,
            "weighted_f1": 0.8338844379359772,
            "macro_f1": 0.8169860152782145,
            "config_sha256": "8d178c6f7bb951805f70f6fb40dd00f7879b4e6d31d2b8a5bcbe4c4ca22db856",
            "probabilities_sha256": "3e2ff96acdd3778b49e05d3cc9193c4e199916e4f8e16a97db5e11a8bbc558c4",
            "checkpoint_sha256": "69f1fef9f76b3837a2ac4d3beab24b51dfcbbbba743cbb7997e39b35344d91e7"
          }
        ],
        "mean123": 0.8096686522817227
      }
    },
    "pooled_delta": 0.026545586317510916,
    "confirmation_better_folds123": 3,
    "paired": {
      "delta": 0.026545586317510916,
      "ci95": [
        0.015230154709848193,
        0.03807459795380803
      ],
      "n_images": 2104,
      "n_groups": 2097,
      "reps": 2000
    },
    "screen": {
      "weighted_delta": 0.04178686233943152,
      "macro_delta": 0.060802574056292524,
      "nll_delta": -0.22294986248016357,
      "targeted_confusion_delta": -8,
      "paired": {
        "delta": 0.04178686233943152,
        "ci95": [
          0.014957801862272722,
          0.07226627536564113
        ],
        "n_images": 525,
        "n_groups": 525,
        "reps": 2000
      },
      "screen_pass": true
    },
    "criteria": {
      "weighted_delta": 0.005,
      "macro_max_drop": 0.005,
      "nll_max_increase": 0.1,
      "targeted_confusion_max_increase": 3,
      "qualification_max_fold_seconds": 5400,
      "max_confirmed_candidates": 2,
      "confirmation_min_pooled_delta": 0.005,
      "confirmation_min_better_folds_123": 2
    },
    "limitations": "Single fixed seed; strict OOF excludes locked relatives; final fitting population differs; no leaderboard optimization; strict X58 complementarity not a prerequisite in user's explicit HP6 authorization."
  },
  "membership": {
    "previous_count": 2985,
    "training_count": 2979,
    "independent_inferred_families": 2979,
    "safety_groups": 2853,
    "development_count": 2376,
    "fold0_training_only_count": 603,
    "reinstated_dev_isolation_only_count": 272,
    "excluded_conflicting_ids": [
      "train_00284",
      "train_00713",
      "train_00854",
      "train_00944",
      "train_01821",
      "train_02152"
    ],
    "conflicting_families": [
      100097,
      100224,
      100700
    ],
    "class_distribution": {
      "0": 179,
      "1": 310,
      "2": 445,
      "3": 340,
      "4": 56,
      "5": 345,
      "6": 308,
      "7": 442,
      "8": 239,
      "9": 315
    },
    "manifest_sha256": "dd19cf10197e9d7600c27748cfa5eb024f59ad69145597526c3a27f35856d797",
    "family_manifest_sha256": "dbf6b01957d4bac1b980cd27189fbbc1058307ed554e6b16a5f598703bc03db1",
    "ledger_sha256": "0156c8020e98163f53b24a4e345c8cc552dab47f5792384d4be9301666f95bc5",
    "previous_manifest_sha256": "48439e7074be921727c30c9c71a156a9934572ab82d51dc30a0fa6bcb8aa09f9",
    "original_manifest_sha256": "99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9",
    "original_split_sha256": "bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db",
    "policy": "Use only original V1 conservative-clean rows. Remove every clean observation in any inferred acquisition family with unresolved discordant clean supplied labels (including any already flagged by Astra); reinstate otherwise approved clean observations excluded solely for development/locked-relative isolation. Do not select a representative or relabel. Do not adopt dataset v2. All folds in authorized final fitting only, never evaluated. Family count is inferred, not catalogue truth.",
    "astra_sha256": {
      "research_report.md": "92222d5f030dbc9e847d7ed8ba4c01fa2662d8ffef9a8102938390a54bb1292a",
      "results.json": "93489d3fea2ee9f8fe26e4cd548d9b0dedf48d6665aca01375e476050766bafa",
      "manifests/inventory.csv": "0460f5bf7f015da966b12ad964cb9a3a7c6293f88db8f97b46b4872c2398190d",
      "manifests/duplicate_veto_dev.csv": "f74268aa10e73613de65c694f899f08f5643bdbb5b5187b1e00b9e68a41ab284",
      "artifacts/group_source.csv": "33bb67b77eb9d11ba6d46bccaa734aa86f395a7709b3837559587f3aa73d448d",
      "config/duplicate_firewall.json": "ab8aca3b5314d2db9c946c202457d885e036da71235a92b22728cb9c6ecc1f4e",
      "tables/guard_reasons.json": "cb2975fc227772c67c18ec5d7e460574aaec50917c9c4a9e754e8fd7c10ba1f5"
    }
  },
  "training": {
    "training_seconds": 4631.5326533140615,
    "final_training_loss": 0.006633644065752153,
    "peak_allocated_mib": 2220.55419921875,
    "peak_reserved_mib": 2492.0,
    "temperature_max_c": 85,
    "peak_host_rss_mib": 10443.0,
    "training_exposures": 59580,
    "optimizer_updates": 1880,
    "final_checkpoint_sha256": "843d7d5e7f437f5da3eccca7cbd0ca1ad8edfe6478f3073107618b3cfe06227c",
    "last_checkpoint_sha256": "feea5745b212e03c6079e276a4e8e32e33bb9d8d789ff0eb8efc1888c773ee78",
    "frozen_unchanged": true,
    "restoration_exact": true,
    "epochs": 20,
    "training_count": 2979,
    "trainable_parameters": 42544138
  },
  "cache": {
    "training_manifest_sha256": "dd19cf10197e9d7600c27748cfa5eb024f59ad69145597526c3a27f35856d797",
    "ids_digest": "8239392c59a49f87d6390493a02c515a9dfb266be796f185f515d9c818359184",
    "pretrained_sha256": "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
    "boundary": 6,
    "shape": [
      603,
      4,
      257,
      768
    ],
    "precision": "float32",
    "views": [
      0,
      90,
      180,
      270
    ],
    "source_prefix_sha256": "ee2e9ca76172a694b1f4e8ca49d65d4d13eb10dc56ac7d56545ee1ad047d8722",
    "sha256": "c31a1248f0a574960e9133ea7eb0d52c3056a26cb842d5359bcc61669c4944dd",
    "ids_sha256": "a33e9628edd3f05604306997c402dd3a29b987f92788367ca5afe16deffdd39e",
    "reused_development_rows": 2376,
    "new_fold0_training_rows": 603,
    "new_cache_bytes": 1904283776,
    "reused_cache_bytes": 7522394240,
    "seconds": 103.75697838899214,
    "free_before_bytes": 32788631552,
    "free_after_bytes": 30884311040,
    "hardware": {
      "cpu_max_rss_mib": 3234.6796875,
      "peak_allocated_mib": 501.2431640625,
      "peak_reserved_mib": 616.0,
      "temperature_c": 66,
      "gpu_utilization_pct": 0,
      "device_used_mib": 777
    },
    "preprocessing": "Wave 1 full RGB bicubic resize 224, ImageNet mean/std",
    "source_revision": "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
  },
  "inference": {
    "member": "hp6",
    "scope": "test",
    "approval_sha256": "a0a5f2de2a18e4fd9efd425ff0e2aefc61db074471b301a85b04f0190fbb1bfb",
    "training_approval_sha256": "3cbae45505fb1362953a6ab688db1ba847d5fcb98d1e7766ac4f5fbc4a868b4d",
    "training_manifest_sha256": "dd19cf10197e9d7600c27748cfa5eb024f59ad69145597526c3a27f35856d797",
    "training_ids_sha256": "f40c0baf596ea4a904095eb5b0d2c44684cf58d7b8f8afec552861670c708417",
    "checkpoint_sha256s": [
      "843d7d5e7f437f5da3eccca7cbd0ca1ad8edfe6478f3073107618b3cfe06227c"
    ],
    "pretrained_sha256": "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
    "probabilities_sha256": "50ca05992c117a921eb18cb54835b896307e662df8e13df5e3688e0cd8956dd7",
    "view_logits_sha256": "7a92333b781ede3f790ffef7f77f8fe20c2c2242c352c4040a82280168b300cb",
    "test_template_sha256": "417de953194f8497793abf5952baac3ed0ac832570979b41af6a3a026a65a73d",
    "class_order": [
      0,
      1,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9
    ],
    "images": 14736,
    "views": [
      0,
      90,
      180,
      270
    ],
    "aggregation": "equal mean of four softmax probability vectors",
    "blocks": 6,
    "prefix_boundary": 6,
    "preprocessing": "Wave 1 full RGB bicubic resize 224, ImageNet mean/std",
    "precision": "float32",
    "source_sha256": {
      "hp_independent_v3_hp6.py": "9505d2bacd0b3be27ef0b50d5a1a985a6ffd5759940af6a205220037bb00bf12",
      "hp_independent_v1.py": "e6d6855e0341761755563dabcea44fc8c841bae81e6d37e0387cda4021e8ac0a",
      "hp_independent_v2.py": "d122f4696657113e116b4283b762edd83d868b0e2a1577beca818b3f48977b65",
      "hp_independent_v1_validation.py": "310f79bc4ee96bf4c80e52ceba4345e0cbc9e06528e4bfa11f6b0941b449dd2f",
      "hp_wave5_train.py": "9a23a1699ca0904706bdee6d7b56fc8f2e3561f7fb81065affa0db2ae1ad1070",
      "hp_wave5_audit.py": "484721796721c97582851f70b07650cbd46e95e597216546b47f01224c81a19a",
      "hp_wave5_pipeline.py": "c00076edd3a9168561c5241cf088fa4b2cc5f974ebc0313a8105362dc1e6d43d",
      "hp_wave4_train.py": "62c193665556b66b6f18a760533647e5a70ede3613121d60f0f0211f497788fb",
      "hp_wave3_train.py": "0dc193fad5c9de1a5a26ae089eca1afab0b4b697b46f58e96e65d8dbad414aa0",
      "hp_wave3.py": "67b2e600b1a2b0283eea3f4181c12726ca3473e0510daaa446225c994cc26884",
      "hp_foundation.py": "04b8d7ad93fd4bc02dd1987daa5b509ca7d1d82d67ecf2daf6f64935f0477826",
      "hp_wave2.py": "1565d53180d3440c033966dc1adc362d608081cbde33ad51f12ae485ed9a8f20",
      "hp_wave2_train.py": "552b5e4defc558503d86ab6048143520e099988f3f0365144cb39302cc51044a",
      "hp_wave2_summary.py": "88de6d994341f55da7ae7611ad0f9f232b97107a62d7186a6fb944a41332af1b",
      "hp_wave1_summary.py": "49921ebaafc457d921be1bd4a49842b01dd5cb334d75d8eda33e25fc041cbabe",
      "dell_wave4_contract.py": "9e16ec6ba30435cb6c83cfed1c46451f6b072b6562c38dc1ffe759bf0a0120c3",
      "dell_gate_hp_native_v2.py": "dbbdb9a7972bddf7bdf78448de356c23b04486c23280b250381b5304e20dd95f",
      "dell_gate_smoke_contract.py": "bfa87130e6ae9bc42badf007a056e8f1e10956303113437cc324f600d6350c32"
    },
    "seconds": 4077.791696675995,
    "images_per_second": 3.613720635120236,
    "hardware": {
      "cpu_max_rss_mib": 10585.671875,
      "peak_allocated_mib": 510.46142578125,
      "peak_reserved_mib": 630.0,
      "temperature_c": 75,
      "gpu_utilization_pct": 11,
      "device_used_mib": 791,
      "gpu_samples": 2020,
      "temperature_max_c": 81,
      "gpu_utilization_mean_pct": 95.42079207920793,
      "device_used_peak_mib": 791
    },
    "replay": {
      "rows": 16,
      "indices": [
        0,
        982,
        1964,
        2947,
        3929,
        4911,
        5894,
        6876,
        7858,
        8841,
        9823,
        10805,
        11788,
        12770,
        13752,
        14735
      ],
      "max_abs_logit_error": 0.0,
      "passed": true
    },
    "uploaded": false
  },
  "validation": {
    "valid": true,
    "rows": 14736,
    "sha256": "b90159746ab1ec5561f34f5b4184f389846fcda2e7b8732d99ae94e1f9adb9ad",
    "probabilities_sha256": "50ca05992c117a921eb18cb54835b896307e662df8e13df5e3688e0cd8956dd7",
    "uploaded": false,
    "checkpoint_sha256": "843d7d5e7f437f5da3eccca7cbd0ca1ad8edfe6478f3073107618b3cfe06227c",
    "training_manifest_sha256": "dd19cf10197e9d7600c27748cfa5eb024f59ad69145597526c3a27f35856d797",
    "training_authorization_sha256": "3cbae45505fb1362953a6ab688db1ba847d5fcb98d1e7766ac4f5fbc4a868b4d",
    "test_authorization_sha256": "a0a5f2de2a18e4fd9efd425ff0e2aefc61db074471b301a85b04f0190fbb1bfb",
    "view_logits_verified": true,
    "replay": {
      "rows": 16,
      "indices": [
        0,
        982,
        1964,
        2947,
        3929,
        4911,
        5894,
        6876,
        7858,
        8841,
        9823,
        10805,
        11788,
        12770,
        13752,
        14735
      ],
      "max_abs_logit_error": 0.0,
      "passed": true
    },
    "max_row_sum_error": 1.9400074002806633e-07,
    "exact_class_order": true
  },
  "submission": "/home/andre/AN2DL-HP-foundation/outputs/runs/hp/independent_submission_v3_hp6/validated_candidate/submission.csv",
  "probabilities": "/home/andre/AN2DL-HP-foundation/outputs/runs/hp/independent_submission_v3_hp6/inference/probabilities.csv",
  "dell_submission": "/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/hp/received_independent_submission_v3_hp6_20261127/validated_candidate/submission.csv",
  "dell_probabilities": "/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/hp/received_independent_submission_v3_hp6_20261127/inference/probabilities.csv",
  "manifest_sha256": "dd19cf10197e9d7600c27748cfa5eb024f59ad69145597526c3a27f35856d797",
  "files_sha256": {
    "preflight.json": "9de46f758ea75aceae25ff0e0be678b2e9f9bb61bdc3b53575ee383830ca5e90",
    "confirmation.json": "2a90ce251a36af906e43aabed4fce66f6c218516b14603749f29fcf2ec915fce",
    "prior_integrity.json": "160247f747e5900a4c783e494c63d867b4493bfab8d65f2f7755599139b07fde",
    "final_train.csv": "dd19cf10197e9d7600c27748cfa5eb024f59ad69145597526c3a27f35856d797",
    "final_membership_with_families.csv": "dbf6b01957d4bac1b980cd27189fbbc1058307ed554e6b16a5f598703bc03db1",
    "membership_ledger.csv": "0156c8020e98163f53b24a4e345c8cc552dab47f5792384d4be9301666f95bc5",
    "membership_report.json": "8c3afa2f62ebfd14b3bf47bdc8f861f004d6eacb520dbb975b1d84f6f1625597",
    "final_training_authorization.json": "3cbae45505fb1362953a6ab688db1ba847d5fcb98d1e7766ac4f5fbc4a868b4d",
    "test_inference_authorization.json": "a0a5f2de2a18e4fd9efd425ff0e2aefc61db074471b301a85b04f0190fbb1bfb",
    "environment.json": "6e8849400e0370fd878a2cc8beb1d80cd4af4ce96d49775431f775282ca21d40",
    "qualification.json": "2616dfb183b4f6eb60225add46aeb8a644af9081f06edde5eb69289dafca9931",
    "training_prefix/metadata.json": "acc4f0031a686b62766d407b8c89695052a5ba812db10d45590c88b9e36eb302",
    "training_prefix/fold0_ids.csv": "a33e9628edd3f05604306997c402dd3a29b987f92788367ca5afe16deffdd39e",
    "training/config.json": "70b612c7c3ef10b4b094d9b9d11ecb451cd4a720140e86d2ed0fc263c0cec61c",
    "training/history.json": "16505f652cdc529c4da27726a5c6d3a29587a163d50a230ae5132bb66ce6a7e1",
    "training/metrics.json": "6c9d3687b3ecb5829466f962946f41043e3cadb7bf2893fec67e739193c61c78",
    "training/final.pt": "843d7d5e7f437f5da3eccca7cbd0ca1ad8edfe6478f3073107618b3cfe06227c",
    "training/last.pt": "feea5745b212e03c6079e276a4e8e32e33bb9d8d789ff0eb8efc1888c773ee78",
    "inference/probabilities.csv": "50ca05992c117a921eb18cb54835b896307e662df8e13df5e3688e0cd8956dd7",
    "inference/view_logits.npz": "7a92333b781ede3f790ffef7f77f8fe20c2c2242c352c4040a82280168b300cb",
    "inference/provenance.json": "e6cc86877eae079d1881e681831e9bbbb4ecfe61475be2cd5f3f9a4ac92e6732",
    "validated_candidate/submission.csv": "b90159746ab1ec5561f34f5b4184f389846fcda2e7b8732d99ae94e1f9adb9ad",
    "submission_validation.json": "ee31e2730fe6ba485cbbd125655e114a3342625bb0cdd42a797a3d9dcf642442",
    "reproduction/hp_independent_v3_hp6.py": "9505d2bacd0b3be27ef0b50d5a1a985a6ffd5759940af6a205220037bb00bf12",
    "reproduction/hp_independent_v1.py": "e6d6855e0341761755563dabcea44fc8c841bae81e6d37e0387cda4021e8ac0a",
    "reproduction/hp_independent_v2.py": "d122f4696657113e116b4283b762edd83d868b0e2a1577beca818b3f48977b65",
    "reproduction/hp_independent_v1_validation.py": "310f79bc4ee96bf4c80e52ceba4345e0cbc9e06528e4bfa11f6b0941b449dd2f",
    "reproduction/hp_wave5_train.py": "9a23a1699ca0904706bdee6d7b56fc8f2e3561f7fb81065affa0db2ae1ad1070",
    "reproduction/hp_wave5_audit.py": "484721796721c97582851f70b07650cbd46e95e597216546b47f01224c81a19a",
    "reproduction/hp_wave5_pipeline.py": "c00076edd3a9168561c5241cf088fa4b2cc5f974ebc0313a8105362dc1e6d43d",
    "reproduction/hp_wave4_train.py": "62c193665556b66b6f18a760533647e5a70ede3613121d60f0f0211f497788fb",
    "reproduction/hp_wave3_train.py": "0dc193fad5c9de1a5a26ae089eca1afab0b4b697b46f58e96e65d8dbad414aa0",
    "reproduction/hp_wave3.py": "67b2e600b1a2b0283eea3f4181c12726ca3473e0510daaa446225c994cc26884",
    "reproduction/hp_foundation.py": "04b8d7ad93fd4bc02dd1987daa5b509ca7d1d82d67ecf2daf6f64935f0477826",
    "reproduction/hp_wave2.py": "1565d53180d3440c033966dc1adc362d608081cbde33ad51f12ae485ed9a8f20",
    "reproduction/hp_wave2_train.py": "552b5e4defc558503d86ab6048143520e099988f3f0365144cb39302cc51044a",
    "reproduction/hp_wave2_summary.py": "88de6d994341f55da7ae7611ad0f9f232b97107a62d7186a6fb944a41332af1b",
    "reproduction/hp_wave1_summary.py": "49921ebaafc457d921be1bd4a49842b01dd5cb334d75d8eda33e25fc041cbabe",
    "reproduction/dell_wave4_contract.py": "9e16ec6ba30435cb6c83cfed1c46451f6b072b6562c38dc1ffe759bf0a0120c3",
    "reproduction/dell_gate_hp_native_v2.py": "dbbdb9a7972bddf7bdf78448de356c23b04486c23280b250381b5304e20dd95f",
    "reproduction/dell_gate_smoke_contract.py": "bfa87130e6ae9bc42badf007a056e8f1e10956303113437cc324f600d6350c32",
    "reproduce.md": "7c1376f7c8f56e312438992e5148fc98bd21bb42dde17fe07bacc79face0779e"
  },
  "competition_f1": null,
  "uploaded": false,
  "limitations": [
    "Strict OOF is not public test F1; final training population reinstates clean cross-fold relatives only after promotion. Single seed; no strict X58 blend claim without compatible OOF. No RGB permutations or test adaptation. Source-family count inferred."
  ]
}

AI assistance: ChatGPT GPT-6.2 via MCP shell; previous Astra data audit and Wave5 sources pinned. No external data, new pretrained weights or automatic submission.


## Wave 6 — audit and qualification

# HP Wave 6 — corruption-resistant foundation models

Status: interim measured audit and qualification; candidate fitting not yet concluded

## Executive summary

Best complete strict clean model observed: six_block 0.816131. Recommended new candidate for separate final authorization: none yet.

## Prior evidence and integrity

Wave5 strict HP4 .789585, HP4 CLS+radial .798970, HP6 .816131 (+.026546 CI [.01523,.03807], all four folds). HP6 final 2,979 approved rows, 20 epochs, 42,544,138 parameters; historical final checkpoint hash verified but never deserialized or used for development. Team reports public HP6 .8250, prior V3 ensemble .8282; no use for selection. Astra excludes all locked-relative/cross-fold families and unresolved labels in development. Strict 2,104 rows, 2,097 safety groups; manifest and all prior fit memberships/checkpoints verified.

Dell Wave9 archived results verify 27 training fits; simple perm probability .5 with five uniform nonidentity orders improves all twelve matched seed/fold comparisons. Balanced scheduling and JS not repeated. X58 strict seed43 original .731748 pooled, augmented arms failed their gates and class0 recall/F1 severely deteriorated. Verified external sources, predictions and receipts in external/. Current authenticated Dell rules permit generic pretrained models only and no external data.

## Protocol and augmentation/cache design

Same seed42, same random C4 and effective batch32, same AdamW warmup/cosine, fixed20 and classifier. Training-only deterministic per-ID/epoch Bernoulli .5 then uniform nonidentity order reproduces Dell source exactly. All six uint8 permutations before ImageNet norm. Channel-wise bicubic resize commutes with permutation on representative inputs (bit exact). Identity cache reused by strict ID and original orientation; nonidentity prefixes streamed under no-grad, preserving full random support and avoiding a ~33GB transformed bank. Small raw resized training-only bank, no new multi-GiB disk cache. Assignments.csv records every exposure and cache_manifest.json pins prefix/weight/shape/source. No cached untransformed features substituted for transformed inputs.

## GPU qualification and computational costs

| experiment | parameters | allocated | reserved | temp | img_s | estimated_fold_seconds | gradient_relative_l2 |
|---|---|---|---|---|---|---|---|
| hp6_perm | 42544138 | 2226.972656 | 2490.000000 | 64 | 10.388946 | 3080.197070 | 0.000001 |

Eight actual optimizer steps, frozen digest and exact restoration, same-batch gradient comparison dropout disabled, fold-specific baseline replay. GPU Pascal FP32 retained. Thermal stop 92C at epoch boundary with atomic checkpoint; cooldown before subsequent epochs; no device settings changed. Disk reserve 6GiB. Shared condition inference wall times are not independent per-model timings.

## Controlled fits

No completed measured results in this section.

## Corruption robustness, morphology and statistical uncertainty

No completed measured results in this section.

All per-image condition probabilities, per-class precision/recall/F1, class-normalized confusion, true-class margin/rank/confidence, paired group bootstrap intervals, own-clean consistency and harm/rescue counts are in bench/ and comparisons/. Native Dell and X58 mixture assignments match all 2,104 IDs; X58 perm-only transforms after its own normalization whereas HP uses native raw before ImageNet normalization. Fixed synthetic blur uses native 256px sigma; 0.7/1.5, gain0.6, noise8 use X58 definitions. Rotation consistency recorded by view agreement; C4 orbit averaging is invariant to view order. Permutation mean F1 is different from pooled five-condition F1. Group bootstrap resamples within fold; no seed or model selection uncertainty.

## Architecture interaction and ensemble contributions

HP4-perm only follows a passing HP6 primary screen and confirmation priority. HP6 radial uses original annular CLS+patch aggregation, no simultaneous perm. HP8 qualified only after primary and spatial programme if runtime allows; no speculative full-depth LoRA repeat. Fixed 70/30 HP/Dell-perm three-seed, 50/50 HP/X58 seed43 and 50/25/25 comparisons with identical strict membership; no weight search. Complete OOF ensembles only when four folds available. Dell owns comprehensive integration.

## Gates, negative results and technical failures

~~~json

{}

~~~

~~~json

{}

~~~

## Independent scientific review and limitations

Astra's completed prior data research is verified. Dell Wave10 review work in progress at audit; no completed handoff yet. External reviewer not required; deterministic numerical and provenance checks used. No new unverified labels, no class-specific policies, no final checkpoint evaluation, no leaderboard selection. Minor class support (especially disturbed and class4) limits intervals. Mechanism diagnostics are observational, not causal evidence for colour vs morphology.

## Recommendation and reproduction

Confirmed new candidates: []. Best measured complete clean model: ('six_block', 0.816130865353136). Any new final fitting requires separate user authorization. Use protocol.json and reproduce.md. For a promoted recipe retain exact source/configuration and planned augmentation schedule; estimate final fitting by measured per-image throughput for 2,979 approved rows, then separate C4 inference. No final data accessed in Wave6. All files preserved and milestone receipts verified by Dell.

AI assistance: GPT-6.2 via MCP; Dell Wave9 and X58 Wave5 sources and Astra prior audit retained.


## Wave 6 — bounded final research

# HP Wave 6 — corruption-resistant foundation models

Status: completed bounded programme; see rejected, skipped and incomplete arms

## Executive summary

Best complete strict clean model observed: six_block 0.816131. Recommended new candidate for separate final authorization: none yet.

## Prior evidence and integrity

Wave5 strict HP4 .789585, HP4 CLS+radial .798970, HP6 .816131 (+.026546 CI [.01523,.03807], all four folds). HP6 final 2,979 approved rows, 20 epochs, 42,544,138 parameters; historical final checkpoint hash verified but never deserialized or used for development. Team reports public HP6 .8250, prior V3 ensemble .8282; no use for selection. Astra excludes all locked-relative/cross-fold families and unresolved labels in development. Strict 2,104 rows, 2,097 safety groups; manifest and all prior fit memberships/checkpoints verified.

Dell Wave9 archived results verify 27 training fits; simple perm probability .5 with five uniform nonidentity orders improves all twelve matched seed/fold comparisons. Balanced scheduling and JS not repeated. X58 strict seed43 original .731748 pooled, augmented arms failed their gates and class0 recall/F1 severely deteriorated. Verified external sources, predictions and receipts in external/. Current authenticated Dell rules permit generic pretrained models only and no external data.

## Protocol and augmentation/cache design

Same seed42, same random C4 and effective batch32, same AdamW warmup/cosine, fixed20 and classifier. Training-only deterministic per-ID/epoch Bernoulli .5 then uniform nonidentity order reproduces Dell source exactly. All six uint8 permutations before ImageNet norm. Channel-wise bicubic resize commutes with permutation on representative inputs (bit exact). Identity cache reused by strict ID and original orientation; nonidentity prefixes streamed under no-grad, preserving full random support and avoiding a ~33GB transformed bank. Small raw resized training-only bank, no new multi-GiB disk cache. Assignments.csv records every exposure and cache_manifest.json pins prefix/weight/shape/source. No cached untransformed features substituted for transformed inputs.

## GPU qualification and computational costs

| experiment | parameters | allocated | reserved | temp | img_s | estimated_fold_seconds | gradient_relative_l2 |
|---|---|---|---|---|---|---|---|
| hp6_perm | 42544138 | 2226.972656 | 2490.000000 | 64 | 10.388946 | 3080.197070 | 0.000001 |
| hp6_radial | 42567178 | 2226.646484 | 2486.000000 | 86 | 12.852555 | 2489.777384 | 0.000001 |
| hp8 | 56722954 | 1918.087891 | 2138.000000 | 83 | 7.997601 | 4001.199634 | 0.000001 |

Eight actual optimizer steps, frozen digest and exact restoration, same-batch gradient comparison dropout disabled, fold-specific baseline replay. GPU Pascal FP32 retained. Thermal stop 92C at epoch boundary with atomic checkpoint; cooldown before subsequent epochs; no device settings changed. Disk reserve 6GiB. Shared condition inference wall times are not independent per-model timings.

## Controlled fits

| experiment | fold | weighted_f1 | macro_f1 | nll | ece15 | seconds | peak_allocated_mib | peak_reserved_mib | temperature_max_c | training_exposures | optimizer_updates | final_loss | inference_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hp6_perm | 4 | 0.810408 | 0.788699 | 0.644145 | 0.093777 | 2989.813017 | 2222.304199 | 2494.000000 | 89 | 31580 | 1000 | 0.024687 | 72.689669 |
| hp6_radial | 4 | 0.803806 | 0.780794 | 0.749951 | 0.107187 | 2460.809600 | 2220.858887 | 2478.000000 | 88 | 31580 | 1000 | 0.000955 | 70.804348 |
| hp8 | 4 | 0.834965 | 0.820283 | 0.628171 | 0.086721 | 3944.888389 | 1913.243652 | 2138.000000 | 87 | 31580 | 1000 | 0.013866 | 146.617879 |

## Corruption robustness, morphology and statistical uncertainty

| experiment | folds | complete_oof | clean | macro | perm_mean | perm_worst | perm_pooled | mix | strong_blur | nll | ece | class0_f1 | class0_recall | targeted_errors | clean_delta | mixed_delta | clean_ci95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hp6_perm | [4] | False | 0.810408 | 0.788699 | 0.807564 | 0.792025 | 0.807586 | 0.779249 | 0.815811 | 0.644145 | 0.093777 | 0.327869 | 0.285714 | 28 | -0.023477 | 0.008667 | [-0.048092086298125225, 0.0015646243308271744] |
| hp6_radial | [4] | False | 0.803806 | 0.780794 | 0.760642 | 0.742761 | 0.761184 | 0.759551 | 0.808748 | 0.749951 | 0.107187 | 0.354839 | 0.314286 | 30 | -0.030079 | -0.011031 | [-0.0542837070425351, -0.0064122896130596775] |
| hp8 | [4] | False | 0.834965 | 0.820283 | 0.780028 | 0.753316 | 0.780706 | 0.791811 | 0.823231 | 0.628171 | 0.086721 | 0.354839 | 0.314286 | 27 | 0.001080 | 0.021229 | [-0.022058261070932735, 0.025180956233115368] |

All per-image condition probabilities, per-class precision/recall/F1, class-normalized confusion, true-class margin/rank/confidence, paired group bootstrap intervals, own-clean consistency and harm/rescue counts are in bench/ and comparisons/. Native Dell and X58 mixture assignments match all 2,104 IDs; X58 perm-only transforms after its own normalization whereas HP uses native raw before ImageNet normalization. Fixed synthetic blur uses native 256px sigma; 0.7/1.5, gain0.6, noise8 use X58 definitions. Rotation consistency recorded by view agreement; C4 orbit averaging is invariant to view order. Permutation mean F1 is different from pooled five-condition F1. Group bootstrap resamples within fold; no seed or model selection uncertainty.

## Architecture interaction and ensemble contributions

HP4-perm only follows a passing HP6 primary screen and confirmation priority. HP6 radial uses original annular CLS+patch aggregation, no simultaneous perm. HP8 qualified only after primary and spatial programme if runtime allows; no speculative full-depth LoRA repeat. Fixed 70/30 HP/Dell-perm three-seed, 50/50 HP/X58 seed43 and 50/25/25 comparisons with identical strict membership; no weight search. Complete OOF ensembles only when four folds available. Dell owns comprehensive integration.

## Gates, negative results and technical failures

~~~json

{
  "hp6_perm": {
    "screen": {
      "passed": false,
      "criteria": {
        "clean": false,
        "macro": false,
        "nll": true,
        "ece": "True",
        "class0_f1": true,
        "class0_recall": true,
        "minority": true,
        "collapse": true,
        "ensemble": false,
        "permutation": true,
        "mixed": false
      },
      "scope": "exploratory",
      "type": "perm",
      "delta": {
        "clean": -0.0234768310694774,
        "macro": -0.028286973467955057,
        "nll": 0.014839410781860352,
        "ece": 0.014695373432976888,
        "brier": 0.025976948976542902,
        "perm_mean": 0.04632773519407474,
        "perm_worst": 0.053339312466506805,
        "perm_pooled": 0.04603679586094345,
        "mix": 0.008667043753647019,
        "strong_blur": -0.006275247316370192,
        "class0_f1": -0.07891080855793281,
        "class0_recall": -0.05714285714285716,
        "targeted_errors": 4
      },
      "paired_clean_ci95": [
        -0.048092086298125225,
        0.0015646243308271744
      ],
      "paired_mix_ci95": [
        -0.018588521999262607,
        0.03477460981550666
      ],
      "paired_perm_mean_ci95": [
        0.024174335683669373,
        0.06684997097566013
      ]
    }
  },
  "hp6_radial": {
    "screen": {
      "passed": false,
      "criteria": {
        "clean": false,
        "macro": false,
        "nll": false,
        "ece": "False",
        "class0_f1": true,
        "class0_recall": true,
        "minority": true,
        "collapse": true,
        "ensemble": false,
        "mixed": false
      },
      "scope": "exploratory",
      "type": "architecture",
      "delta": {
        "clean": -0.030078511400052577,
        "macro": -0.036192264434947274,
        "nll": 0.12064534425735474,
        "ece": 0.028105914365677637,
        "brier": 0.027666025400054584,
        "perm_mean": -0.0005940298275374234,
        "perm_worst": 0.00407524112821489,
        "perm_pooled": -0.00036487541772234344,
        "mix": -0.011030855720584598,
        "strong_blur": -0.013337624505629364,
        "class0_f1": -0.051940951339529806,
        "class0_recall": -0.02857142857142858,
        "targeted_errors": 6
      },
      "paired_clean_ci95": [
        -0.0542837070425351,
        -0.0064122896130596775
      ],
      "paired_mix_ci95": [
        -0.03457936718492284,
        0.01149571913055014
      ],
      "paired_perm_mean_ci95": [
        -0.016150501662421754,
        0.014494514387562142
      ]
    }
  },
  "hp8": {
    "screen": {
      "passed": false,
      "criteria": {
        "clean": false,
        "macro": true,
        "nll": true,
        "ece": "True",
        "class0_f1": true,
        "class0_recall": true,
        "minority": true,
        "collapse": true,
        "ensemble": true,
        "mixed": true
      },
      "scope": "exploratory",
      "type": "architecture",
      "delta": {
        "clean": 0.0010802338135081913,
        "macro": 0.0032972959221418963,
        "nll": -0.0011345744132995605,
        "ece": 0.007639717147463879,
        "brier": -0.002668250648367898,
        "perm_mean": 0.018791511385020554,
        "perm_worst": 0.014629672288464013,
        "perm_pooled": 0.019156189909842913,
        "mix": 0.02122864744286701,
        "strong_blur": 0.0011449850585270038,
        "class0_f1": -0.051940951339529806,
        "class0_recall": -0.02857142857142858,
        "targeted_errors": 3
      },
      "paired_clean_ci95": [
        -0.022058261070932735,
        0.025180956233115368
      ],
      "paired_mix_ci95": [
        -0.00501436425674536,
        0.0467367642635391
      ],
      "paired_perm_mean_ci95": [
        0.0004428295635041631,
        0.03577410280690304
      ]
    }
  }
}

~~~

~~~json

{
  "fit_hp6_perm_fold4": {
    "state": "complete",
    "at": "2026-11-27T08:00:21+0100",
    "log": "logs/fit_hp6_perm_fold4_1795759675331282413.log"
  },
  "bench_six_block_hp6_perm_fold4": {
    "state": "complete",
    "at": "2026-11-27T08:39:00+0100",
    "log": "logs/bench_six_block_hp6_perm_fold4_1795762821778613465.log"
  },
  "hp6_perm": {
    "state": "screen_rejected",
    "at": "2026-11-27T08:39:02+0100",
    "screen": false
  },
  "hp4_perm": {
    "state": "skipped_primary_not_confirmed",
    "at": "2026-11-27T08:39:02+0100"
  },
  "qualify_hp6_radial": {
    "state": "complete",
    "at": "2026-11-27T08:39:39+0100",
    "log": "logs/qualify_hp6_radial_1795765142581469761.log"
  },
  "fit_hp6_radial_fold4": {
    "state": "complete",
    "at": "2026-11-27T09:23:03+0100",
    "log": "logs/fit_hp6_radial_fold4_1795765179051515728.log"
  },
  "bench_six_block_hp6_radial_fold4": {
    "state": "complete",
    "at": "2026-11-27T09:49:03+0100",
    "log": "logs/bench_six_block_hp6_radial_fold4_1795767783842369458.log"
  },
  "hp6_radial": {
    "state": "screen_rejected",
    "at": "2026-11-27T09:49:05+0100",
    "screen": false
  },
  "qualify_hp8": {
    "state": "complete",
    "at": "2026-11-27T09:50:05+0100",
    "log": "logs/qualify_hp8_1795769345266266003.log"
  },
  "fit_hp8_fold4": {
    "state": "complete",
    "at": "2026-11-27T11:00:00+0100",
    "log": "logs/fit_hp8_fold4_1795769405673761856.log"
  },
  "bench_six_block_hp8_fold4": {
    "state": "complete",
    "at": "2026-11-27T11:25:56+0100",
    "log": "logs/bench_six_block_hp8_fold4_1795773601422118378.log"
  },
  "hp8": {
    "state": "screen_rejected",
    "at": "2026-11-27T11:25:59+0100",
    "screen": false
  },
  "hybrid_hp6_lora": {
    "state": "deferred",
    "at": "2026-11-27T11:25:59+0100",
    "reason": "prioritize primary and spatial confirmation; full-depth Q/V cost failed Wave5 budget; no additional speculative search"
  },
  "combined_radial_perm": {
    "state": "deferred",
    "at": "2026-11-27T11:25:59+0100",
    "reason": "separate interventions first; require independent evidence and separate compute budget"
  }
}

~~~

## Independent scientific review and limitations

Astra's completed prior data research is verified. Dell Wave10 review work in progress at audit; no completed handoff yet. External reviewer not required; deterministic numerical and provenance checks used. No new unverified labels, no class-specific policies, no final checkpoint evaluation, no leaderboard selection. Minor class support (especially disturbed and class4) limits intervals. Mechanism diagnostics are observational, not causal evidence for colour vs morphology.

## Recommendation and reproduction

Confirmed new candidates: []. Best measured complete clean model: ('six_block', 0.816130865353136). Any new final fitting requires separate user authorization. Use protocol.json and reproduce.md. For a promoted recipe retain exact source/configuration and planned augmentation schedule; estimate final fitting by measured per-image throughput for 2,979 approved rows, then separate C4 inference. No final data accessed in Wave6. All files preserved and milestone receipts verified by Dell.

AI assistance: GPT-6.2 via MCP; Dell Wave9 and X58 Wave5 sources and Astra prior audit retained.

# HP Wave 7 — seed diversity, label-smoothing curriculum, epoch policy (2026-11-27)

Outputs: `outputs/runs/hp/wave7_seed_diversity_20261127/` (Dell copy verified). Strict folds 1–4, fold 0 locked, no submissions.

* **Seed 43 (HP6 recipe, folds 1–4):** pooled wF1 0.8127 vs seed 42 0.8161 (Δ −0.0034, CI [−0.0141, +0.0073]). Seed mean 0.8162 (Δ +0.0001). Seed errors highly correlated (φ 0.774, 8.2 % disagreement). Seed averaging improves calibration (NLL 0.819→0.743; ≥90 %-confidence errors 181→148) but not F1. **Not promoted.**
* **Heterogeneous blends:** no seed-43 or seed-mean blend beat E1/60-20-20 references; replacing seed 42 by seed 43 in the X58 blend lost −0.0111 (CI [−0.021, −0.0008]).
* **Epoch 16 vs 20 (seed 43):** epoch 20 better by +0.0116 (CI [+0.0039, +0.0193]); keep 20 epochs.
* **ε=0.1 curriculum (epochs 1–4), fold-4 screen:** 0.8256 vs 0.8339 (Δ −0.0083), worse NLL/ECE, class-1 recall drop; X58 blend −0.0071. Screen failed; decay variant and confirmation folds not run (frozen). Replication of Astra's constant-ε epoch-4 checkpoint differs (max |Δp| 0.157, argmax agreement 0.977) — cross-hardware (X58 vs HP), not a protocol difference.
* **Decision:** keep S3 (public 0.8371) and E1; abandon seed-43 replacement, the 4-epoch smoothing curriculum and an epoch-16 stop.

# HP Wave 8 — DINOv3 foundation models and recurrent refinement (2026-11-27/28)

Outputs: `outputs/runs/hp/wave8_new_foundation_recurrence_20261127/` (REPORT.md, results.json, protocol frozen 23:07 before any strict-label measurement; Dell copy `received_wave8_new_foundation_recurrence_20261127`, milestone 99_final_v2 verified). GTX 1050, FP32 throughout, peak 87 °C, ≈2.7 h wall time (23:43–02:23), well inside the 8 GPU-h budget.

* **Provenance:** DINOv3 LVD-1689M ViT-S+/16 and ViT-S/16 from public ungated `timm/*.lvd1689m` redistributions (official `facebook/*` repos are gated; not accessed). SHA-256 matches Hub LFS. DINOv3 License stored with weights — **team must confirm licence acceptance.** No SAT-493M. ViT-B/16 not justified (S+ result below).
* **Stage A precision:** FP16 autocast 1.7–3.3× slower than FP32 on Pascal; BF16 slower except DINOv2-B (1.26×, below 1.3× gate). FP32 chosen everywhere.
* **Stage B frozen probes (pooled 4-fold wF1, cls_mean logreg):** DINOv3 S+ 0.6844, DINOv3 S 0.6771, DINOv2-B 0.6674, DINOv2-S 0.6287. DINOv3 S+ is the best frozen representation (+0.017 vs DINOv2-B, ⅓ parameters) but ≈0.13 below HP6. Every probe lowers the primary blend (B3−E1 −0.0085 … −0.0148, all CIs exclude 0; folds 1–3 negative). φ with HP6 0.38–0.44. None promoted.
* **Restricted adaptation (DINOv3 S+, last 2 blocks, HP6 recipe):** fold 4 only — 0.7484 wF1 (HP6 0.8339), class-0 F1 0.20, B3−E1 −0.0047 (CI [−0.015, +0.006]). Screen failed; folds 1–3 not run.
* **Stage C recurrent heads on frozen DINOv3 S+ tokens (65 tokens, d=256, 3-seed mean), pooled wF1:** R0 0.6881, R1 0.7054, R2 0.7136, R3 0.7197, I3 0.7111, R3mix 0.7157.
  * R1−R0 +0.0173 [+0.0048, +0.0292]; R3−R1 +0.0143 [+0.0046, +0.0239], positive on all four folds (not compute-matched: 3× block applications).
  * R3−I3 +0.0086 [−0.0011, +0.0183] at equal block applications and 2.6× fewer parameters (fold 4 only +0.0007): recurrence matches/at least does not lose to independent blocks.
  * R3mix−R3 −0.0039; learned iteration weights ≈ (0.35, 0.35, 0.30) → soft mixing adds nothing here.
  * Sample efficiency (50 % of training families): R3−R1 gap −0.0004 vs +0.0143 at 100 %; DiD −0.0147 [−0.0281, −0.0004]. **No sample-efficiency gain; the recurrence benefit needs more data, not less.**
  * Best recurrent B3−E1 −0.0043 (R0) … −0.0093 (R1); none promoted. Blur_1.5 B3−E1 slightly positive for R3 (+0.0036) — observational only, not a gate.
* **Bug and rerun:** first Stage C attempt crashed (loop variable shadowed the REC config); its `stageC_conditional` was computed from missing files and was overwritten by the measured rerun value. No protocol change.
* **Decision:** keep S3/E1. Abandon frozen-probe ensemble members, recurrence-for-data-efficiency, R3mix, and last-2-block S+ adaptation at this budget. Only research follow-up: confirm R3>R1 with a compute-matched R1 control.

AI assistance: Claude Opus 5.5 (Claude Code) planned, implemented and ran Waves 7–8 under the frozen protocols; all numbers above are read from the stored artifacts.

# HP Wave 11 completion campaign: recovery and data-scarcity study (2026-11-29, in progress)

Runbook and evidence: `outputs/runs/hp/campaign_w11_completion_20261129/REPRODUCIBILITY.md` (supervisor state, attempts, archive verification).

* **Overnight stops.**
  * Wave 11: C2 fold 2 stopped at epoch 15/20 by the per-epoch 90 °C assertion. The GPU sat at 88–89 °C for the whole fit. The atomic epoch-15 checkpoint with optimiser and scheduler is preserved.
  * Scarcity: stopped before training because of a `strict_manifest_sha256` (Wave 5/7) vs `strict_sha256` (Wave 11) config-key mismatch.
* **Repairs (execution-only protocol amendments 01, sealed; gates, objectives, design unchanged).**
  * Strict-digest schema tolerance that rejects conflicts and mismatches.
  * Adaptive thermal governor: the 90 °C limit is unchanged but now enforced per step.
  * Deadline and confirmation-count budgets removed.
  * Classified, bounded retries under a cron-watchdogged sequential supervisor.
  * Verified, deferred-on-outage Dell transfers.
  * Wave 7 seed-43 HP6 reused for `ce_p100_s43`.
* **Verified before launch.**
  * All 12 archived reference folds, CE s42 / GCE s42 / CE s43: pooled-fold checks pass, GCE folds 0.7903/0.8234/0.8277/0.8264.
  * An interrupted and resumed GPU training run is bit-identical to an uninterrupted one.
  * 31 unit and 9 supervisor recovery checks pass.
* **GCE (C1)** stays a retained comparator: pooled OOF 0.817770 standalone, 0.833869 triple. It failed the unchanged confirmation gate (`gain`, `confirmation`).
* **Shared mistakes (CPU, `outputs/runs/hp/wave11_shared_mistakes_20261129/`).**
  * 203 joint HP6/ResGC4/D2 out-of-fold mistakes.
  * In 70.4 % of them all three heterogeneous models predict the *same* wrong class.
  * Heuristic acquisition, target-identification and spatial-detail flags are not enriched versus 1,437 all-correct controls (Fisher p 0.64 / 0.89 / 0.16). Spatial-detail flags are, if anything, rarer among the mistakes.
  * HP6 error is not monotone in source size: radius quintiles 15.7 %, 21.1 %, 20.2 %, 17.6 %, 15.9 %.
  * Working hypothesis: class-boundary ambiguity or label noise rather than image quality. This is not a verdict. Blinded triptych packets and a structured form are ready for human review.
  * No label changed.
* **Logbook 28/11 and 29/11** (read 2026-11-29). 28/11 "Confident Mistakes" was implemented as the blinded loudest-first review. 29/11 "Image Size" is a riddle without text and is recorded only as a resolution hypothesis.

AI assistance: Claude Opus 5.5 (Claude Code) audited, repaired, tested and relaunched the campaign. All numbers are read from stored artifacts.
* **Kaggle offload (scarcity amendment 02, sealed before the scarcity task started).**
  * Assignment: the 48 draw-1 HP6 cells run on Kaggle T4×2. Two calibration cells re-train archived 100 % fold-2 CE/GCE fits with identical seeds to measure cross-hardware drift. HP keeps draw 0, the 100 %, frozen and convergence cells, so hardware is confounded only with the replication factor "draw".
  * Data: competition data cannot be attached to Kaggle kernels (silently dropped). Inputs are therefore two private datasets: the sealed code/manifest bundle and the 2,382 dev-fold (1–4) training PNGs only, with no fold 0 and no test.
  * Kernel safeguards: verification of every digest and every image hash, prefix-cache rebuild checked against an HP sample, no internet, and an audit hook that aborts on any test-image access.
  * Integration: HP imports verified cells as the single writer, and falls back to training a cell itself if the offload fails.
  * The local layout simulation passed (identical cell configuration).
  * The first pilot kernel failed before training because the competition data was missing (no cell started). The fixed pilot was still in Kaggle's GPU queue when this entry was written.
* **Kaggle pilot (b02) verified end to end.** T4×2, torch 2.11, Python 3.13: the rebuilt 6-block prefix is bit-identical to HP's (max |Δ| 0.0); 4 cells were verified in 47 min. Cross-hardware calibration at an identical seed on fold 2: CE 0.8136 (HP) → 0.8143 (Kaggle), Δ +0.0007, 97.6 % argmax agreement; GCE 0.8234 → 0.8181, Δ −0.0053, 92.8 % agreement. That is seed-change-sized drift (CE seed 42 vs 43 on fold 2 differs by 0.0066), so hardware is treated as an extra reseed. Draw-1 75→100 % comparisons are flagged hardware-mixed, and the data-quantity verdict uses single-hardware (draw-0) comparisons only. Full 12-cell batches run from b03.

## 2026-11-29 evening — boundary rater + Wave 12 asinh-input DINOv3 (HP only)
- S-next-3 OOF (Dell blend, strict folds 1-4): wF1 0.8315. Class 0 recall 50/133. Main confusions: 0<->7 (60), 6<->7 (54), 5->7 (16).
- Nested per-class logit bias tuned for wF1: -0.0022 mean held-out delta, unstable biases. Rejected.
- Codex blinded rater (outputs/runs/hp/wave11_boundary_rater_20261129/REPORT.md): consistent (0.79 self-agreement) but only ~45% agreement with labels on correctly classified controls. Inconclusive on label noise. Weak hint that the 0/7 errors carry a visible cue.
- Wave 12 (src/hp_wave12_asinh.py, outputs/runs/hp/wave12_asinh_d2full_20261129):
  - Dell D2_full recipe ported to HP with a dependency-free ConvNeXt (src/hp_convnext.py). It matches Dell's archived DINOv3 pre-logits to max_abs 0.002 (fp16 archive).
  - Arms: base vs asinh input, both on HP FP32, folds 1-4. Predeclared gate in protocol.json.
  - CPU smoke test and resume test pass; resumed run is bit-identical to a straight run.
  - Queued in the supervisor after wave11_resume. A one-shot cron (scripts/hp-w12-insert-once.sh) restarts the supervisor at that task boundary.
- Morphology stacking (src/hp_w12_morph_stack.py; outputs/runs/hp/wave12_morph_stack_20261129):
  - Classic statistics (asymmetry, smoothness, concentration, Gini, colour gradient, faint-light fraction, neighbours) were added to a leave-one-fold-out logistic stacker over the S-next-3 OOF probabilities.
  - wF1: argmax 0.8315; stacker on probabilities 0.8217; stacker on probabilities plus morphology 0.8178. Class-0 F1 rose 0.437 to 0.477, but overall wF1 fell. Rejected.
  - Best class 0 vs 7 cues: colour gradient (AUC 0.75 inverted; class 0 is uniformly blue, class 7 has a redder core), size and faint light. Nothing usable for prediction.
- Logbook 30/11 "Fine-Tuning" (gradual/discriminative unfreezing hint) is already covered by Dell D2_full_llrd and D2_progressive. 29/11 "Image Size" full text suggests trying the backbone's native training resolution, which Dell's native256 run covers. Hints, not requirements.
- Grey swap diagnostic (outputs/runs/hp/grey_swap_20261129). Training grey copies have labels swapped 2<->3 and 5<->6 in 735/735 verified pairs. Their sky median is 60-105; clean images sit at 33-37.
  - Test: sky median >55 in 355 images (2.4%), >60 in 145, >70 in only 28. Bright test images are predicted across all classes, which suggests ordinary bright-sky images, not the training corruption.
  - User-authorized diagnostic submissions, S-next-3 with predictions swapped for flagged images: 65 rows (>60) gave public 0.8383; 183 rows (>55) gave 0.8312; S-next-3 itself scores 0.8413. Swapping hurts.
  - Conclusion: the grey label swap is a training-set label-noise trap. Test labels follow visual morphology. Keep excluding grey images; never swap.
- Test has 12.7% images with sky median <30, darker than any clean training image. HP6 is robust to gain 0.6 (0.8166 vs 0.8161).

## 2026-11-29 22:00 — Dark-sky probe (Dell) and Dell night queue

- Shift measured: clean train sky median 32.3–37.3 (1st–75th pct); test 1st/5th/10th pct 17.0/23.0/27.7; 12.7% of test <30, 2.9% <20. MAD/median ≈ constant (0.25 train, 0.24–0.30 dark test), so the shift is multiplicative (gain ≈ 0.5–0.8).
- Probe (inference only, `outputs/runs/dell/darksky_probe_20261129/probe.py`): D2_full fold models re-predict their own strict validation folds with gain applied. gain 1.0 reproduces archived clean_d4 exactly (max diff 0.0). wF1 1.0/0.8/0.65/0.5 = 0.8210/0.8193/0.8184/0.8150. Worst-case −0.006 on ~3% of test → expected LB effect ≈ −0.0002. Conclusion: dark-sky shift is not a lever; gain-augmentation run not queued.
- Dell night queue (`night_queue.sh`, `night_confirm.sh`): D2_full with one label-handling change each — `ls10` (label smoothing 0.1; motivated by boundary-label noise, raters matched the label on ~45% of correct controls) and `cwsqrt` (class-weighted CE ∝ n^-0.5; class-0 recall 50/133). Gate predeclared in `score.py` (blend with HP6 Δ ≥ +0.003, group bootstrap P ≥ 0.9, ≥3/4 folds ≥0; or class-0 F1 +0.03 with ≤0.005 drop; macro guard). Passing variants re-run automatically at seed 43 vs existing full224_seed43. Baselines reproduced: D2_full+HP6 0.8348, seed43+HP6 0.8356. No promotion, final fit or test inference without authorisation.

## 2026-11-29 22:16 — Data inventory re-check and third-member blends (CPU, OOF folds 1–4)

- Earlier `data_utilization_astra_20261126` study re-read: all 996 grey and 328/332 overlay files are copies of clean scenes; independently verified extra galaxies = 0; corrected-grey CE previously scored 0.7232 vs clean 0.7456 (fold-4 screen). No untapped labelled data exists; no relabelling run queued.
- Third member on top of HP6+D2_full (0.8348): ResN2/N2/B/D1/Shared at 50/25/25, 1/3 each, 40/40/20 → range 0.8275–0.8358 (best Shared 40/40/20 +0.0010, not tested for significance, selected post hoc → not promoted). Two-model blend is saturated; remaining bets are label-noise handling (ls10, cwsqrt) and rotation augmentation (rot), queued on Dell.

## 2026-11-29 22:50 — Dell ls10 (label smoothing 0.1) verdict: FAIL
- Standalone 0.8235 (+0.0025 vs D2_full 0.8210), but HP6 blend 0.8315 (−0.0032), bootstrap P>0 0.15, per-fold +0.004/−0.001/−0.012/−0.006, class-0 F1 −0.019. Not promoted.
- Observation (not tested, post hoc): smoothing flattens the DINOv3 probabilities, so in a 50/50 arithmetic mean HP6 effectively dominates; the standalone gain does not transfer to the blend.

## 2026-11-29 23:26 — Dell cwsqrt (class-weighted CE ∝ n^-0.5) verdict: FAIL
- Standalone 0.8161 (−0.0049), HP6 blend 0.8296 (−0.0051), P>0 0.06, per-fold +0.008/−0.005/−0.015/−0.008, class-0 F1 −0.016 (reweighting did not even help class 0). No seed-43 confirmations (no passes).
- `rot` aborted at start: Dell accelerator lock held by a separate session's authorised S-next-6 final-fit/submission job (pid 987273, other checkout). Not touched; `rot` requeued (`night_queue3.sh`) to start after that pid exits.

## 2026-11-30 00:45 — Dell rot FAIL; HP Wave 12 asinh PROMOTE (secondary) → Dell replication queued
- Dell `rot` (continuous 0–90° rotation on top of D4, train only): standalone 0.8206 (−0.0004), HP6 blend 0.8333 (−0.0014), P>0 0.34, class-0 −0.013. FAIL. All three label/augmentation variants (ls10, cwsqrt, rot) failed: the D2_full recipe is not improved by these changes.
- HP Wave 12 asinh (HP GTX 1050, fp32, micro 16): asinh+HP6 0.8340 vs base+HP6 0.8305 → Δ +0.0035, per fold +0.0076/+0.0038/+0.0049/−0.0015, bootstrap P>0 0.858 (primary fails at 0.9); class-0 F1 +0.040, standalone −0.0041, macro +0.0084 → secondary passes, guard holds → PROMOTE for follow-up (per protocol, not for submission).
- Caveat: HP's own base+HP6 (0.8305) is below Dell's production D2_full+HP6 (0.8348); asinh+HP6 (0.8340) does not beat the production reference. Decisive test = same recipe on Dell vs Dell D2_full: `variants.py asinh` (exact HP formula, patched into worker.resize so train and evaluation both see it), queued in `night_queue4.sh`, seed-43 confirmation automatic if it passes.
- HP supervisor resumed the scarcity study after Wave 12 as designed.

## 2026-11-30 01:30 — Dell asinh FAIL (HP promotion not replicated); seed noise dominates
- Dell D2_full_asinh (exact HP formula): standalone 0.8178 (−0.0032), HP6 blend 0.8294 (−0.0054), P>0 0.08, class-0 −0.023. HP's Wave 12 PROMOTE does not replicate on the production hardware/recipe → asinh rejected.
- Seed spread of the unmodified recipe (HP6 blend): s42 0.8348, s43 0.8356, s44 0.8294 (mean 0.8333, range 0.006). All four night variants (0.8294–0.8333) lie inside that range; single-seed deltas of ±0.005 are not resolvable.
- Averaging DINOv3 runs: 3-seed mean standalone 0.8302 → blend 0.8357 (+0.0024 vs mean single seed, +0.0009 vs s42, P>0 vs s42 0.66); all 7 runs → blend 0.8349. HP6+DINOv3 OOF plateau ≈ 0.835.
- Queued (night_queue5.sh): unmodified D2_full seeds 45, 46 → 5-seed baseline distribution and 5-seed bag OOF. A seed-bagged final fit would need explicit authorisation.

## 2026-11-30 02:56 — 5-seed D2_full baseline and seed-bag blend (Dell OOF folds 1–4)
- Unmodified D2_full seeds 42–46. Standalone wF1 0.8210/0.8250/0.8199/0.8160/0.8196 (mean 0.8203, sd 0.0032). HP6 50/50 blend 0.8348/0.8356/0.8294/0.8333/0.8332 (mean 0.8333, sd 0.0024).
  → Two single-seed arms differ with sd ≈ 0.0034; the +0.003 single-seed gate used tonight is ~1 sd and underpowered. Future recipe tests should use ≥3 seeds per arm.
- 5-seed bag: standalone 0.8308; 50/50 HP6 blend 0.8344; geometric 0.8363. HP6 weight curve peaks at 0.30–0.35 (0.8379/0.8376, post hoc).
- Nested weight choice (pick HP6 weight on 3 folds from {0.20…0.70}, score 4th): chosen 0.35/0.30/0.30/0.35, nested wF1 0.8367 (+0.0034 vs mean single-seed 50/50, +0.0019 vs s42 50/50). Stable weight → credible.
- Proposal (needs explicit authorisation, not executed): S-next-7 = 0.35·HP6 + 0.65·mean(D2_full final fits, seeds 42–46), arithmetic. Requires 4 new final fits (seeds 43–46) on the approved clean final population + test inference on Dell. Expected LB gain small (≈ +0.002–0.004), within noise of the public LB.
- Night totals: ls10, cwsqrt, rot, asinh (Dell) all FAIL; dark-sky shift negligible; no data lever remains.

## 2026-11-30 05:50 — Powered (3-seed) re-test of ls10 and rot (Dell OOF folds 1–4)
- Seed-matched single-seed HP6 50/50 blends, s42/s43/s44: base 0.8348/0.8356/0.8294 (mean 0.8333); ls10 0.8315/0.8313/0.8269 (mean 0.8299, worse on every seed, −0.0034); rot 0.8333/0.8345/0.8301 (mean 0.8327, −0.0006, neutral).
- 3-seed bags: base 0.8357 (50/50) / 0.8358 (35/65); ls10 0.8299 / 0.8361 (P>0 vs base 0.54); rot 0.8346 / 0.8389 (P>0 vs base 0.81; the 35/65 weight came from the base 5-seed analysis, so not independent). 
- Verdict: ls10 rejected (consistently negative); rot neutral at the predeclared 50/50 blend, no promotion. The only supported improvement remains the seed bag with a re-weighted HP6 blend (S-next-7 proposal), pending authorisation.
- Night ended with Dell idle (queue6 done 05:33); HP continues the scarcity study under its supervisor.

## 2026-11-30 07:30 — S-next-6 (0.8519) explained; HP6 RGB correction validated; S-next-7 launched (user "Ok go")
- S-next-6 (other Dell session, submitted 2026-11-29 22:49, public 0.8519 vs S-next-3 0.8413): Dell RGB posterior flags 4,522/14,736 test images (31%) as channel-permuted with p>=0.80 (argmax spread ~1,000 per non-identity order); D2 replaced by soft RGB marginalisation there, HP6 left raw.
- HP6 is not permutation-robust (OOF wF1 clean 0.816 → 0.751–0.787 under the 5 permutations).
- OOF validation of also correcting HP6 (`final_s_next7_20261130/validate_hp6_rgb.py`, fold helpers, selective p>=.8): blend clean 0.8348 → 0.8356 (+0.0008); permutations +0.0141/+0.0159/+0.0213/+0.0158/+0.0252 (mean +0.0185). Predeclared gate passed.
- Running: HP `src/hp_snext7_hp6_rgb.py` (HP6 soft-marginalised on the 4,522 flagged test images; reproduction check vs archived HP6 max abs 1.7e-7); scarcity paused via STOP+SIGTERM, to resume after. Dell `final_s_next7_20261130/queue.sh`: final fits D2_full seeds 43–46 on the approved 2,979 population, then selective-RGB test inference per seed. `combine.py`: S-next-6b (HP6 fix only) and S-next-7 (0.35 HP6_rgb + 0.65 five-seed bag).
- Network note: HP → Dell SSH fails (192.168.1.164 no route); Dell → HP works via tailscale alias `andre-hp`.

## 2026-11-30 08:05 — S-next-6b submitted (user-authorised, max 10/day with descriptions): public 0.8552
- S-next-6b = 0.5 HP6_rgb + 0.5 D2 s42 selective RGB (332 labels changed vs S-next-6, all among the 4,522 flagged images). Public 0.8552 vs S-next-6 0.8519 (+0.0033), consistent in sign/size with the OOF validation (≈ +0.0185 on permuted rows × ~31% of test ≈ +0.005 expected). Daily submission count (UTC 2026-11-30): 1/10.

## 2026-11-30 10:51 — S-next-7 submitted (public 0.8559)
- Members: 0.35·HP6_rgb + 0.65·mean(D2_full final fits seeds 42–46), every D2 seed with selective soft RGB correction (4,522 flagged test images, p≥0.80). Fits s43–s46 and inference ran on the Dell XPU (queue finished 10:45).
- Validation passed (14,736 rows). submission sha 5ed80f5a…, probabilities sha c935bad8…. Labels changed vs S-next-6: 671 (336 of them in the selected set).
- OOF evidence: nested HP6 weight 0.30–0.35; 5-seed bag 0.8367 vs 0.8348 single seed.
- Kaggle ref 59152033, public **0.8559** vs S-next-6b 0.8552 (+0.0007, inside the seed-noise band, sd≈0.0024 on OOF). Read: seed bagging is at most a small gain and the RGB correction was the main jump. Not used to select anything.
- Note: HP's Kaggle OAuth token expired (09:20 UTC) and did not refresh, so this was submitted from Dell. The account has 3 submissions today (S-next-6b, E04b from another session, S-next-7).

## 2026-11-30 10:56 — Scarcity study: resume bug found, fixed under amendment 03, restarted
- Status at 10:50: scarcity `failed_permanent` since 07:58 (attempt 3, after the S-next-7 GPU pause), `AssertionError: provenance: milestone file changed`. HP GPU idle about 08:03–10:56.
- Cause (code bug, not a scientific result): summary milestones are published as `summary_<cell>`, but `snapshot()` checked `milestones/<cell>.json`, which never exists. A resume therefore re-copied the live report into the already-sealed `snapshots/frozen_p100_d0_s42/`, and the provenance check correctly aborted. It surfaced now because this was the first resume after that cell's summary had been sealed (00:53).
- Repair: the overwritten snapshot was moved to `wave11_scarcity_extension_20261128/quarantine_20261130/`, not deleted. The sealed files were restored from the verified Dell archive (`received_wave11_scarcity_extension_20261128`), and all milestone digests were re-verified: 0 mismatches. Fit and curve data were never affected.
- Code: `snapshot(tag, milestone=None)`, with both summary call sites passing `"summary_"+cell`. `plan_protocol()` accepts a sealed amendment-03 chain. Sealed `protocol_amendment_03.json` (source 5dccd80f…, predecessor 098d109c…); runtime and claims are unchanged and the training path is untouched. PREFLIGHT PASS.
- Supervisor: scarcity reset to pending (backup `state.before_reset_20261130T1053.json`, audit lines in watchdog.log). Attempt 5 is training (GPU 63 °C, 90 °C limit unchanged).
- Watchdog fix: its grep matched old `finished_with_failures` entries in the state history and would never have restarted a resumed campaign. It now reads only the top-level `state` (backup in the session scratchpad).

## 2026-11-30 11:30 — Next research block: image size and a larger DINOv3 backbone (Dell)
- Logbook checked 11:20: new advice for 30/11 (fine-tuning: "wake the whole house, or in turn; different fire per room") and 01/12 (regularisation: "why chain the beast that never ran wild"). Dell phase 2 already covers 30/11: LLRD, discriminative rates, progressive unfreezing, last3, LoRA, adapters, EMA and SWA were tested, and D2_full (head 1e-3, backbone 2e-5/5e-5) won. 01/12 agrees with our ls10/cwsqrt failures: don't add regularisation.
- Untested axis (logbook 29/11, image size): D2_full shrinks the native 256 px cutouts to 224 px. Queue7 on Dell (`darksky_probe_20261129/night_queue7.sh`): `res256` (native pixels, no resampling) and `res320` (bicubic upsampling), seeds 42–44 each, strict folds 1–4, train and evaluation at the same size. Gate vs the D2_full seeds 42–44 baseline in the HP6 blend: mean Δ>0 on 3/3 seeds.
- Queue8 (after queue7): `cns` = DINOv3 ConvNeXt-Small (public timm weights `timm/convnext_small.dinov3_lvd1689m`, revision 9a0c319a, sha d6888643…, 49.7M params), identical recipe, seeds 42–44. Smoke test OK on CPU.
- X58 busy (its Wave 10 campaign, GPU 100%); HP runs the scarcity study; Kaggle T4 is used by the scarcity offload.
- Ideas requested from Astra 6.2 (Codex, medium effort) with a compact brief (no repo access).

## 2026-11-30 11:45 — Astra 6.2 consult, Dell master queue, multi-seed scorer, decision offsets
- Astra 6.2 (Codex `gpt-6.2-astra`, medium effort, brief only, no repo access; ~6.8k tokens) ranked: (1) native 256 px, then 320 only if 256 wins; (2) 24 epochs; (3) wd 0.01; (4) nested 0/7, 6/7 boundary offset; (5) DINOv3 ConvNeXt-S; (6) acquisition-mode calibration of the RGB detector; (7) distillation (low priority). Validation advice: 3 seeds per arm paired with the same baseline seeds; thousandth-level wins are provisional. Brief and answer in the session scratchpad (`astra/`).
- Dell queue9 (`darksky_probe_20261129/night_queue9.sh`, replaces queue7/8): res256 s43,s44 → cns s42–44 → wd01 s42–44 → ep24 s42–44 → res320 s42–44 (last; `touch SKIP_res320` to drop). New variants `cns`, `cns256`, `ep24`, `wd01` in `variants.py`.
- Found existing evidence: another session's `next_refinement_20261129/jobs/full256_seed42` (same recipe as res256 s42). It is a free replicate of res256 s42, which reruns anyway.
- New `score_multi.py`: per-seed paired Δ against the baseline at the same seed (D2_full s42 phase2, s43/s44 next_refinement, s45/s46 confirm), seed-bag Δ, group bootstrap, plus blend NLL as a continuous signal. First table: ls10 bag +0.0003 (0.35/0.65) but −0.0058 at 50/50, bag NLL +0.004 → still rejected. **rot: blend NLL better on all 3 seeds (−0.010/−0.017/−0.011; bag −0.012)**, wF1 bag +0.0031 at 0.35/0.65 and −0.0011 at 50/50. A small, consistent probabilistic gain; candidate to combine later. res256 replicate (s42): +0.0031 at 0.35/0.65 but −0.0046 at 50/50, NLL −0.001.
- Lesson: wF1 deltas of ~0.003 flip sign with the blend weight (0.35 vs 0.5) and the baseline seed, so NLL is reported alongside.
- `decision_offsets.py` (nested over folds 1–4, S-next-7 OOF blend 0.8376): 0/7, 6/7 boundary offset +0.0013 (δ=0.15 in all folds, only 5 predictions changed; noise-level, not adopted). General per-class bias −0.0074 (overfits). Plain argmax stays.
- D2_full training CE at epoch 12 is still 0.14–0.17 and falling (D4 aug, dropout 0.3): not over-fitted, consistent with logbook 01/12 and with the ep24 arm.

### 2026-11-30 14:00 — Native 256 px (Dell queue9), 3 seeds: FAIL
D2_full at native 256 px (no 256→224 resize) vs baseline at seeds 42/43/44, strict OOF folds 1–4, paired by seed (score_multi.py):
per-seed Δ blend(.35/.65) +0.0029 / −0.0014 / +0.0027; bag Δ −0.0014; bag Δ 50/50 −0.0067; bootstrap P>0 0.34; bag ΔNLL −0.0057 (small NLL gain, not reflected in wF1).
Verdict: FAIL on the predeclared gate. The 320 px upscale arm is skipped (SKIP_res320). Queue continues with ConvNeXt-S (started 13:55), wd 0.01 and 24 epochs.

### 2026-11-30 17:00 — New execution units: Colab T4 (free) + Kaggle; asinh multi-seed: FAIL
- Kaggle kernel `an2dl-d2arms-k1` (T4x2, private bundle `an2dl-d2arms-bundle` = hp_convnext.py + strict manifest 2bca20c6… + DINOv3 ConvNeXt-T a7637753…) pushed 15:07; still QUEUED at 17:00 (probably weekly GPU quota). Script: `outputs/runs/hp/kaggle_d2arms_20261130/kernel/run.py`.
- Colab CLI on HP (free tier, T4): `colab/colab_job.sh SESSION "arm:seed,..."` uploads the 2,104 strict-dev images in 20 MB chunks (fold 0 excluded; tar sha f887a21f…), verifies digests, trains with fp16 autocast and syncs each finished fold to `colab_out/` every 2 min. T4 fp16 speed: 8 s/epoch (Dell XPU 48 s), so a 4-fold seed takes ~9 min. Free VMs are lost after ~40–45 min, so ~4 runs per session.
- T4 base reproduces Dell: blend(.35 HP6/.65 D2) s42 0.8328 (Dell 0.8332), s43 0.8380, s44 0.8291.
- asinh input (HP single-seed +0.0035, "PROMOTE" on its secondary class-0 rule) re-tested paired on T4: per-seed Δ blend −0.0023 / −0.0098, standalone −0.0110 / −0.0115, ΔNLL +0.0011 / +0.0044. Verdict: FAIL; HP's single-seed gain was seed noise. Stopped after 2 seeds (both clearly negative).
- Scorer: `outputs/runs/hp/kaggle_d2arms_20261130/score_t4.py` (paired by seed vs T4 base, same gate as Dell score_multi.py).

### 2026-11-30 17:40 — ConvNeXt-Small (DINOv3, Dell XPU) 3 seeds: best candidate so far, gate not yet passed
D2_full recipe with the DINOv3 ConvNeXt-S backbone (public weights, sha d6888643…) vs D2_full ConvNeXt-T at the same seeds, strict OOF folds 1–4:
per-seed Δ blend(.35/.65) +0.0022 / +0.0016 / +0.0054 (all positive); mean standalone Δ +0.0060; bag Δ +0.0034; bag Δ 50/50 −0.0076; bag ΔNLL −0.0071 (better); bootstrap P 0.80 (< 0.9). Gate: FAIL on the bootstrap only.
The 50/50 drop suggests the stronger backbone wants less HP6 weight; no weight search is done on these folds.
Action: Dell queue10 adds cns seeds 45/46 (paired with the existing base s45/s46) before the remaining wd01/ep24 items. Colab session d2d takes wd01 s43/44 and ep24 (the earlier Colab VMs were lost after 6–45 min).

## 2026-11-30 20:15 — Kaggle k1/k2 results, ConvNeXt-S closed, ConvNeXt-B promising (AI-assisted, Claude)

Paired T4 scorer (`outputs/runs/hp/kaggle_d2arms_20261130/score_t4.py`; arm vs T4 D2_full base at the same seed; 0.35·HP6 + 0.65·D2; strict OOF folds 1–4; fold 0 sealed):

| arm | seeds | per-seed Δ blend | bag Δ blend | bag Δ standalone | bag ΔNLL | boot P | gate |
|---|---|---|---|---|---|---|---|
| asinh | 42–44 | +.0033 −.0107 −.0040 | +.0006 | −.0030 | +.0070 | .59 | FAIL |
| wd01 | 42–44 | −.0002 −.0002 −.0002 | −.0007 | +.0070 | +.0026 | .40 | FAIL |
| ep24 | 42–44 | −.0014 −.0126 −.0036 | −.0018 | −.0015 | +.0655 | .32 | FAIL |
| cns (T4) | 42–44 | +.0018 −.0087 +.0061 | +.0033 | +.0058 | +.0082 | .79 | FAIL |
| **cnb** | 42–44 | +.0039 −.0019 +.0101 | **+.0099** | +.0119 | **−.0126** | **1.00** | FAIL (s43 < 0) |

Dell ConvNeXt-S, 5 seeds (42–46): per-seed Δ +.0022 +.0016 +.0054 +.0039 +.0003. Bag Δ −.0039, P .15 → **ConvNeXt-S closed**. asinh, wd01 and ep24 are closed too.

ConvNeXt-B (DINOv3 LVD-1689M, timm rev 8e953102, sha afa69ae6) has the strongest signal of the campaign: NLL is better on every seed and standalone Δ is positive on every seed. It fails the gate only on s43. Pre-declared follow-up, with no change to the gate:
- Kaggle k3: cnb + base at seeds 45–47 on T4.
- Dell queue11: cnb at s45, s46, s42–44, paired with Dell's D2_full seeds.

Decide only after ≥5 paired seeds per platform. No blend-weight search.

HP note: while the scarcity job runs, the CPU package reads 95–96 °C on one core. ThermalGovernor monitors the GPU, which is at 78 °C. Flagged to the user; the job was not changed.

## 2026-11-30 21:07 — ConvNeXt-B, 6 T4 seeds (k3 adds s45–47 with paired base)

| | per seed (42–47) | bag (6 vs 6) |
|---|---|---|
| Δ blend .35/.65 | +.0039 −.0019 +.0101 +.0031 +.0093 −.0009 (mean +.0039) | +.0011, P .62 |
| Δ standalone | +.0082 +.0062 +.0262 −.0008 +.0257 +.0101 | +.0107 |
| ΔNLL blend | 5 of 6 better | −.0155 |

50/50 bag: +.0046.

Verdict under the predeclared gate: **FAIL**. The 3-seed P 1.00 did not hold up. ConvNeXt-B is a clearly better standalone, better-calibrated D2 member, but at the fixed 0.35/0.65 HP6 weight its blend gain is within seed noise.

The Dell queue11 replication continues (cnb s45, s46, s42–44 vs Dell D2_full). There is no blend-weight search on OOF.

## 2026-11-30 21:30 — Night plan (user: continue research; up to 10 submissions/day allowed; AI-assisted, Claude + Astra 6.2 medium)

**Astra 6.2 (medium) proposals:**
1. ConvNeXt-B with a fold-selected HP6 weight.
2. A DINOv2 ViT-S/14-reg4 as a diverse third vote.
3. Dual-view D2 (full frame + central 60% crop).

**(1) Tested.** Leave-one-fold-out weight on the T4 6-seed bags (`kaggle_d2arms_20261130/nested_weight.py`):
- cnb nested 0.8359 vs base nested 0.8353, a gain of only +0.0006.
- Per seed, mixed sign.
- Not a rescue.

**New finding — ConvNeXt-B as a diversity member of D2** (equal model counts, HP6 fixed at 0.35):

| comparison | result |
|---|---|
| T_s+B_s pair vs T_s+T_s' pair | +.0037 +.0002 +.0029 +.0030 +.0006 +.0054 (6/6 > 0) |
| 3T+3B vs 6T, 20 splits | mean +.0022, 95% > 0 |
| 12-model T+B | 0.8423 vs 6T 0.8386; NLL .489 vs .510 |

**Actions:**
- Dell `final_cnb_20261130/`: ConvNeXt-B final fits (seeds 42–44) on the approved 2,979-image population, with the identical S-next-7 inference (`s8cnb.py` = s7.py with the backbone swapped). Queue11 replication stopped after s45.
- `s8combine.py` builds S-next-8 = 0.35·HP6_rgb + 0.65·(½·T-bag s42–46 + ½·B-bag). It checks that S-next-7 is reproduced.
- Kaggle k4: ViT-S arm, seeds 42–47, paired with the T4 base. Evaluation plan:
  - Astra's primary: 0.75·(0.35 HP6 + 0.65 T_s) + 0.25·V_s.
  - Fair-count check: (T_s+V_s)/2 vs (T_s+T_s')/2.

## 2026-11-30 22:15 — Diversity members, equal model count (`score_div.py`; T4 OOF, HP6 fixed at 0.35)

Arms tested: Kaggle k4 (DINOv2 ViT-S/14-reg4) and k5 (Swin-T IN-22k, CLIP ViT-B/32), all on public pinned weights.

| X | standalone wF1 | (T+X)/2 vs (T+T')/2 | vs (T+B)/2 | core 3T+2B+X vs +B | ΔNLL pair |
|---|---|---|---|---|---|
| cnb (ConvNeXt-B) | .8305 | **+.0026 (6/6)** | — | — | −.0143 |
| vits | .8211 | +.0001 (4/6) | −.0025 | −.0004 (44%) | −.0211 |
| swint | .7781 | −.0081 (0/3) | −.0104 | −.0019 | −.0099 |
| clipb32 | .7656 | −.0055 (0/3) | −.0078 | −.0019 | −.0118 |
| cns (ConvNeXt-S) | .8244 | −.0034 (0/3) | −.0056 | −.0022 | −.0030 |

Three-model check:
- T+B+T' vs T+T'+T'': +.0051 +.0001 +.0077 +.0022 +.0055 +.0005 (**mean +.0035, 6/6**).
- T+B+V vs T+B+T': −.0002.
- 6T .8386 · 3T+3B .8423 · 2T2B2V .8422 (NLL best: .476).

Verdict: ConvNeXt-B is the only diversity member that helps wF1. ViT improves only NLL. Swin, CLIP and cns are dead.

Next:
- Kaggle k6: DINOv3 ConvNeXt-L (rev 0f8b496d), seeds 42–45.
- Kaggle k7: Astra idea 3, dual-view Tiny (full + central 60% crop, shared backbone), seeds 42–47.
- Dell: cnb final s42 fit started 22:05 (the first queue start was lost because its pgrep matched the tmux server command line; fixed).

## 2026-11-30 23:20 — ConvNeXt-L (k6) and dual-view Tiny (k7)

Paired vs the T4 base (replacement of D2-Tiny; HP6 .35):

| arm | seeds | per-seed Δ blend | bag Δ | bag ΔNLL | P | gate |
|---|---|---|---|---|---|---|
| **cnl** DINOv3 ConvNeXt-L | 42–45 | +.0070 −.0000 +.0123 +.0072 | **+.0063** | −.0274 | **.92** | FAIL (s43 = −0.0000 only) |
| cdv dual-view Tiny | 42–47 | +.0061 −.0030 +.0061 +.0045 +.0064 +.0038 | +.0014 | −.0124 | .64 | FAIL |

Diversity, equal count:
- cnl: (T+L)/2 vs (T+T')/2 = +.0035 (4/4).
- cdv: +.0030 (4/6).

Bags (seeds 42–45):

| bag | wF1 |
|---|---|
| 4T | .8381 |
| 4B | .8411 |
| 4L | **.8444** |
| 4D | .8402 |
| T+B+L (12 models) | **.8456** (NLL .478) |
| T+B+L+D | .8449 |

**Actions:**
- Kaggle k8: cnl seeds 46 and 47, to complete the gate. Pushed via X58's CLI because the HP and Dell Kaggle tokens expired at about 23:15.
- Dell: the cnb queue stops after the s42 inference (STOP file). Then `final_cnl_20261130/queue.sh` runs ConvNeXt-L final fits s42 and s43 with the identical S-next-7 inference. Weights digest 77f63fee.

## 2026-12-01 00:10 — S-next-8a submitted (user: "this evening you can submit as many submissions as you want")

S-next-8a = 0.35·HP6_rgb + 0.65·(½·mean ConvNeXt-T finals s42–46 + ½·ConvNeXt-B final s42).
- Built by Dell `final_cnb_20261130/s8combine.py 42`. The S-next-7 reproduction check passed.
- File sha256 b56a6de6…; 361 labels changed vs S-next-7.
- Submitted from X58's CLI at 23:10 UTC, because the HP and Dell tokens had expired.

Public LB **0.8594** (S-next-7: 0.8559). The LB is not used for selection; the choice rested on the OOF diversity result. That makes 4 submissions on 2026-11-30 UTC.

Dell is now running ConvNeXt-L final fits (s42, s43).

### 2026-12-01 01:15 CET — ConvNeXt-L gate with 8 paired seeds (Kaggle k9)
- k9 (T4x2, seeds 48/49, cnl + Tiny base) complete; merged into kaggle_out/out.
- cnl replacement vs Tiny, 8 seeds: per-seed Δ +.0070 −.0000 +.0123 +.0072 +.0157 +.0130 +.0090 +.0123; bag +.0058; 50/50 bag +.0082; standalone +.0182; ΔNLL −.0315 (better on 8/8); bootstrap P 0.90.
- Formal verdict: FAIL (s43 Δ is not strictly > 0). Not relabelled as a pass. The strong consistent direction is the reason S-next-9 (T+B+L) is pursued as a leaderboard probe, selected on the T+B+L OOF bag (.8467 vs 6T .8386), not on the gate.
- Dell ConvNeXt-L final s42: fit finished 01:01, test inference running (ETA ~04:00).

### 2026-12-01 03:45 CET — S-next-9 submitted (T+B+L)
- Family-weight check (mix_weights.py, predeclared 1:1:1 vs 1:1:2): 1:1:1 @.35 .8466 (nested .8466, w=.35 all folds); 1:1:2 @.35 .8444, bootstrap P(1:1:2>1:1:1)=.07 → keep equal thirds. Rotation TTA (Astra idea 2) already present (8-view D4) → no test.
- Dell ConvNeXt-L final s42 fit+selective-RGB inference done 03:27. S-next-9_B42_L42 = 0.35 HP6_rgb + 0.65·(T s42-46 + B s42 + L s42)/3; 233 labels changed vs S-next-8a; submission sha 8c0ff2d1….
- Submitted via X58 at 02:40 UTC (1st of 2026-12-01 UTC). Public 0.8629 (S-next-8a 0.8594, S-next-7 0.8559). Selection was on OOF; LB direction agrees.
- Queued: Dell L s43 (fit started 03:27), then B s43 (tmux dell-cnb43).

### 2026-12-01 07:05 CET — S-next-9b (L s42+s43)
- Dell L s43 final fit+inference done 06:50. S-next-9_B42_L42-43 (L third = mean of s42, s43); 189 labels changed vs S-next-8a; sha 122caa1a….
- Submitted via X58 06:00 UTC (2nd of 12-01). Public 0.8635 vs S-next-9 0.8629 (noise-level, same direction as expected seed-variance reduction).
- Dell now: B s43 final (fit from 06:50, inference to ~09:30) → S-next-9c with B 42+43, L 42+43.

### 2026-12-01 09:05 CET — Astra 6.2 (high, user-requested) + S-next-9c
- Astra high-effort top 5: (1) deployed-count seed replay; (2) RGB-order posterior temperature audit; (3) 288 px continuation of Large; (4) late checkpoint averaging; (5) log pooling HP6-D2.
- (1) astra_cpu.py, 200 matched draws of T5+B2+L2: +2 B seeds median +.0005 (P>0 .59), +2 L +.0007 (.70) → flat.
- (5) log pooling full bags .8469 vs arithmetic .8466, folds +.0041/−.0014/−.0023/−.0001; draws +.0002 (P .60) → dead.
- (3)+(4) Kaggle k10 (kernel10/run.py, sha 0984986b…): per (seed 42-45, fold) one cnl run → l12, lep8, lswa(ep 8/10/12 avg), lc224, lc288 (3 ep continuation, LR×.25). CPU smoke with Tiny substitute passed (full-L CPU smoke OOM on HP's 15 GB, reaped). Scorer score_k10.py (predeclared gate in context T+B+L).
- S-next-9c (B s42-43, L s42-43) submitted 08:00 UTC, 3rd of 12-01: public 0.8636 (9b 0.8635, 9 0.8629).
- Dell queue now: L s44 final (queue3, tmux dell-cnl44).

### 2026-12-01 10:55 CET — k10 results (Astra #3/#4 on ConvNeXt-L, 4 paired seeds)
Context b (production: .35 HP6 + .65·(T8+B6+L)/3), variant vs same-run epoch-12 L:
| variant | per-seed Δ | bag Δ | ΔNLL | P | gate |
|---|---|---|---|---|---|
| lep8 | −.0006 +.0013 +.0025 +.0008 | +.0014 | −.0128 | .81 | FAIL |
| lswa (ep 8/10/12 avg) | +.0010 −.0002 +.0004 +.0011 | −.0001 | −.0026 | .44 | FAIL |
| lc224 (+3 ep control) | +.0031 +.0040 +.0017 +.0006 | +.0005 | +.0026 | .67 | FAIL |
| lc288 (+3 ep at 288) | +.0047 +.0031 +.0041 +.0011 | +.0016 | −.0030 | .92 | FAIL (bag < .003) |
| mix288 (½ l12 + ½ lc288) | +.0028 +.0006 +.0029 +.0015 | +.0013 | −.0027 | .96 | FAIL (bag < .003) |
Single-member context (a): mix288 passes (bag +.0041, 4/4 seeds, P .97), lc288 bag +.0056 but 2/4 seeds negative.
Verdict: no promotion. 288 continuation is consistently positive but small in the production blend, and part of it is explained by the 224 continuation control. Not deployed (would cost ~4.5 h Dell per seed for ≈ +.0015).

### 2026-12-01 11:00 CET — Astra #2: selective-RGB threshold audit (Dell rgb_policy_20261201/rgb_policy.py)
- Motivation: test posterior has 2,502 images with max<.80, 1,109 of them non-identity argmax, left uncorrected by the .80 policy.
- Replay of cached S-next-5 development batches (D2 s42 original vs soft posterior predictions, fold-fitted posterior, no fitting), .35 HP6 + .65 D2:
  thr .80 (current): clean .8325, perm-mean .8254, mixture_A .8125 | thr .5: .8309 / .8252 / .8137 | always soft: .8309 / .8251 / .8144.
- Lowering the threshold costs ~.0016 on clean images and gains ≤ .002 on mixture_A, nothing on pure permutations → no change. Temperature on the posterior not testable from the cache (soft predictions baked with T=1); not pursued given the flat threshold curve.

### 2026-12-01 13:40 CET — Astra 6.2 xhigh model review (user-requested)
Package: outputs/runs/hp/astra_review_20261201 (BRIEF.md, oof_members.csv with HP6/T/B/L/D2/blend OOF probabilities, summary.txt, REVIEW.md = full review). Astra ran its own read-only analysis and inspected failure PNGs.
Key findings (blend OOF .8466, 316/2104 errors):
- Classes 0/6/7 = 197 of 316 errors. Oracle ceilings: 0<->7 60 err +.0304; 6<->7 49 err +.0231; 5<->7 27 err +.0126; 0<->3 23 err +.0124. Class 4 recall .71 (always runner-up when missed).
- 223/316 errors defeat all four members; member-choice oracle rescues only 93. Truth ranks 2nd in 220 errors. A 4th equal-weight member cannot move 0<->7 much (even a perfect one rescues 5/60) → conditional/gated integration needed.
- Image properties: asymmetry about the light centroid and centroid displacement are associated with errors (top within-class quartile 21% / 19% error vs 12% / 13% bottom); 7->0 errors are displaced (5.0 vs 2.1 px) and asymmetric (.19 vs .11); 0->3 errors are small, symmetric, red-cored. Brightness, size, blur, crowding and 256->224 resize loss show no monotonic effect.
- Overconfidence: 50 errors at p>.95 (18 true 0, 11 true 6, 10 true 7). Per-member LOFO temperature scaling before blending −.0011 (dead); 3/4 router via ellipticity −.0005 (dead).
- Fold 1 harder (.818): 20 tight/loose swaps vs 6 in fold 4.
- Some labels look ambiguous (e.g. train_03958 labelled 0 looks like a smooth oval); no relabelling done or proposed.
- Correction to the brief: HP6 is the DINOv2 ViT-B/14 six-adapted-block model.
Ranked fixes: (1) finish log-polar Tiny (k11) with prod/triplet/pair scoring; (2) asymmetry-channel Tiny with 0/7 and 0/3 pair-gated integration; (3) corruption-consistent Tiny (later).
Actions: k12 (kernel12/run.py, sha 0c89d44b…) = Tiny + zero-initialised asymmetry channel |Ls − R180 about centroid(Ls)| via a separate stem conv (LR 2e-4), seeds 42-47; CPU smoke passed; pushed 12:35 CET. Scorer score_arm.py <arm> (prod4 / trip / pairgate, predeclared).

### 2026-12-01 13:55 CET — k11 log-polar ConvNeXt-T (Astra #1): strongest new signal
- 6 paired seeds (42-47) vs Tiny 'base' (same T4 recipe, only the view differs). Standalone .8309 vs .8179 mean (+.013, 6/6).
- Replacement gate (score_t4, .35 HP6 + .65 X vs Tiny): per-seed +.0133 −.0034 +.0157 +.0106 +.0169 +.0088; bag +.0115; 50/50 bag +.0135; ΔNLL −.0364 (6/6 better); P .98; class-0 F1 +.059 → formal FAIL only because s43 < 0.
- Diversity (score_div): pair vs T+T' +.0110 (6/6), vs T+B +.0084 (6/6), core +.0032 (94%).
- Production context (score_arm lp): 4th member (T+B+L+LP)/4 bag +.0037 P .96 (s43 −.0007); triplet-conditional −.0006 (dead); pair-gate +.0013.
- LP replacing T in the production blend (LP+B+L)/3 @.35: .8529 (+.0063, P .99, folds +.0036/+.0136/+.0055/+.0022), nested HP6 weight .8512 (w .2-.3). Deployed-count replay (T5 B2 L3 + k LP seeds as 4th member): +.0033/+.0040/+.0041 for 1/2/3 LP seeds (P .96-1.0).
- Next: k13 (sha e1c65eee…) = lp s48/49 to settle the gate + lpb (log-polar ConvNeXt-B) s42-45. k12 (asymmetry channel) running. Dell: s10lp.py (final_lp_20261201, copy of s7.py with the k11 log-polar resize and angle-shift/flip D4 hooks) queued for seeds 42-44 (queue5, tmux dell-lp); cnb s44 inference and L s45 deferred (STOP4).

### 2026-12-01 14:10 CET — k12 asymmetry-channel Tiny (Astra xhigh fix #2): dead
6 paired seeds. Standalone .8146 vs Tiny .8179. Replacement bag −.0056 (P .07); prod4 +.0012 (P .79, 6/6 seeds negative); triplet −.0081; pair-gate (top-2 {0,7}/{0,3}) −.0020 (0<->7 +4/−8). Diversity pair vs T+T' −.0015 (1/6). No promotion.
Dell: log-polar Tiny final fit s42 running (s10lp.py, ~2 min/epoch; epoch 1 loss 1.34 OK).

### 2026-12-01 14:55 CET — k13 + S-next-10a (log-polar Tiny final): public 0.8683
- k13: lp s48/49 → LP vs T 8 paired seeds +.0133 −.0034 +.0157 +.0106 +.0169 +.0088 +.0093 +.0155; bag +.0120; P .98; NLL better 8/8; class-0 F1 +.071 → formal FAIL (s43 < 0), reported as such.
- lpb (log-polar ConvNeXt-B) 4 seeds vs Tiny: bag +.0120 (s43 −.0025); vs cnb paired standalone +.0032 mean (2/4). Blends @.35: LP8+B+L .8538 (P 1.00, folds +.0053/+.0136/+.0075/+.0022, nested .8543); LP8+LPB4+L .8543; LPB+L .8549; T+B+L+LP+LPB .8514. Chosen: LP+B+L (simplest, full-seed evidence).
- Dell s10lp final LP s42: fit 12:56-13:10 (12 ep), inference to 13:51. Sanity: test argmax agreement LP42 vs T43 .833 (OOF .866), L42 vs T43 .912 (OOF .901); lower agreement mainly on ordinary (.828) and ambiguous-RGB (.802) test images, not on the RGB-corrected ones (.858) → possible robustness caveat to test blur/noise/tone.
- S-next-10a = .35 HP6_rgb + .65·(LP s42 + B s42-43 + L s42-44)/3 (s10combine.py, sha cb97daaf…), 316 labels changed vs S-next-9d. Submitted via X58 12:53 UTC (5th of 12-01): public 0.8683 (S-next-9d 0.8646).
- Next: Dell LP s43/s44 finals (queue5); Kaggle k14 log-polar ConvNeXt-L.

### 2026-12-01 14:52 CET — S-next-10b (LP s42+s43)
- Dell queue5 LP final s43 done (fit 13:51–14:05, inference to 14:45); s44 fit started 14:45.
- S-next-10b = 0.35·HP6_rgb + 0.65·(LP s42–43 + B s42–43 + L s42–44)/3; 91 labels changed vs 10a; sha c05e5616…
- Public **0.8682** (10a 0.8683): extra LP seed is variance reduction only, as on OOF. Account submissions today: 8 (incl. 2 by teammates).
- Kaggle k14 (log-polar ConvNeXt-L) still QUEUED ~1 h after push.

### 2026-12-01 15:20 CET — Astra 6.2 xhigh review #2 (target public .90) + ladder branch check + k15
- Brief/answer: outputs/runs/hp/astra_xhigh2_20261201/{BRIEF.md,REVIEW.md}; diagnostics diag_best.py (LP8+B6+L8 blend OOF .8538, 301 errors,
  190 wrong in all 5 members; class F1 0 .500, 6 .802, 7 .766; 0<->7 55 errors, 6<->7 47).
- Astra ceilings (computed on cached OOF): fixing all 0<->7 -> .8819, all 6<->7 -> .8760, both -> .9042; 4th equal member oracle ceiling .8744.
  Irreducible share unidentified; scarcity curves show 6/7 still data-limited, class 0 is not.
- Visual check (montage_err.py): many t0->p7 confident errors look like ordinary spirals and many t7->p0 show tidal tails -> label ambiguity likely large.
- Ranked plan: (1) re-centred log-polar origin; (2) LP pair heads 0/7, 6/7 with predeclared switch rule (replay with current LP: 2 rescues/6 harms);
  (3) hybrid log/linear radial grid; (4) consistency training only if a corruption replay shows >= .005 loss. Also: blinded human review of the
  103 {0,6,7} errors + 100 controls (labels never changed); distillation only with inner cross-fitting.
- valeriia/ladder: from-scratch CNN, public .657 (E04b) - not competitive; importable idea = paired 3-copy test-like validation replay.
- k15 (kernel15/run.py sha 959c6afc): lpc (re-centred, cap 8 px; HP check median shift 1.3 px, 8.5% capped) and lph (hybrid radius), seeds 42-44,
  CPU smoke passed; pushed 15:19 CET. k14 (LP-L) still QUEUED.

### 2026-12-01 15:50 CET — pseudo-labelling allowed (instructor), k16 prepared; human-review app; S-next-10c built
- Instructor answer relayed by the user (A. Archetti): pseudo-labelling the test set with our own models for self-training is allowed. This lifts
  the mission's "no test-set training" for that use only. User asked about a space-specific model "only to understand images": not used
  (rules forbid space-specific models + external data); suggested asking the instructors.
- k16 (kernel16/run.py sha 7c3ca4b5): honest self-training probe. Per seed (42, 43) and fold f: teacher LP-T on folds != f -> arm lpt (OOF);
  teacher labels 14,736 test images (channel order corrected by the frozen posterior, bundle7 test_rgb_order.csv sha 6bf43dae); student LP-T on
  folds != f + test pseudo-labels with conf >= .90 (hard), 6 epochs -> arm lpst. CPU smoke passed. Push refused: Kaggle 2-GPU-session limit
  (k14 RUNNING, k15 QUEUED); retry when a slot frees.
- Human review set: human_review_20261201/ (build_set.py; 103 {0,6,7} errors + 102 class/fold-matched correct controls, opaque ids G001-G205,
  key in private_key.csv outside the app; 75 reference images). Offline app built by Codex gpt-6.2-sol (high): app/, galaxy_review_app.zip.
- Dell LP s44 done; S-next-10_LP42-43-44_B42-43_L42-43-44 built, not submitted (seed averaging = variance only; 10b .8682 vs 10a .8683).

### 2026-12-01 15:57 CET — S-next-10c submitted (user: "submit the three-seed file, consider it extra")
- LP s42-44 + B s42-43 + L s42-44; 121 labels changed vs 10a; sha 1b8b4df9. Public **0.8688** (new best; 10a .8683, 10b .8682: within noise). Account submissions today: 9.

### 2026-12-01 16:30 CET — Astra 6.2 xhigh #3: semi-supervised plan (astra_xhigh3_semisup_20261201/{BRIEF,REVIEW}.md)
- Leaderboard top at 16:10 CET: 0.8811 (ours 0.8688). Astra: closing the gap is plausible only as an upside case; working target +.003..+.008 public.
- Deployed-seed-count OOF replay of the incumbent: .84986 (vs .85385 with large bags); score students against matched deployed counts.
- kNN replays (Astra, cached features, no test nodes): frozen DINOv2 CLS k=20 mix .15 -> +.0002 (large bags) / +.0016 (deployed);
  fold-4 fine-tuned HP6 features +.0022 (kNN standalone .838), Zhou propagation +.0009. Graph = small expected gain; next only with fold-specific HP6 features + real test nodes.
- LP s42 OOF precision at conf >= .90: 1,473/1,597 overall; class 0 24/32, 6 119/137, 7 163/196 -> hard pseudo-labels weakest exactly on 0/7.
- Ranking: (3) soft-label ensemble Noisy Student (16 real + 16 pseudo per batch, conf >= .80, T 1.5, lambda ramp to .5, per-class cap 3x, mild
  gamma/blur noise) = best candidate (est. OOF -.003..+.009); (1) k16 hard; (4) co-training limited (peers disagree with LP on only 17 confident rows, right on 14).
- k16 amended before push (sha 3bcf9f10): saves fold-teacher test probabilities (needed for Noisy Student teacher caches) and adds matched
  supervised control 'lpsc' (same update count, real labels cycled). Smoke passed. Push still blocked by 2-session limit (k14 RUNNING, k15 QUEUED).

### 2026-12-01 17:20 CET — k14 log-polar ConvNeXt-L (lpl) scored; Dell LPL finals started; k16 pushed
- k14 (4 seeds 42-45 x 4 folds) complete. Standalone lpl bag .8455 (seeds .8303/.8459/.8355/.8416) vs cnl same seeds .8349/.8284/.8365/.8356; lp bag .8412.
- Production context (score_lpl.py): L->LPL in .35 HP6 + .65(LP+B+L)/3: .8538 -> .8568 (+.0029, P .85; folds +.0021 -.0008 -.0001 +.0106);
  per-seed +.0042 +.0019 +.0063 +.0016 (all > 0); deployed-count replay .8499 -> .8531 (+.0032). Formal gate FAIL (bag < .003, P < .9), disclosed.
  B->LPL +.0010, adding LPL as 4th +.0010, LP->LPL -.0029 (log-polar Tiny must stay).
- Dell: final_lpl_20261201/s10lpl.py (= s8cnl.py + s10lp log-polar hooks) queue6.sh (tmux dell-lpl) seeds 42-44, started 17:18
  (~1 h fit + ~2.4 h inference each). Combiner s11combine.py LP B LPL.
- k16 pushed 17:17 CET once k14 freed its slot.

### 2026-12-01 17:30 CET — k16 v1 failed (no competition mount); test-images dataset; k16 v2 pushed
- k16 v1 exited after 16 s: "missing test_00000.png". CPU debug kernel (kdbg) showed /kaggle/input contains only our datasets: the CLI push
  does not attach competition_sources for this class competition.
- Uploaded the 14,736 competition test PNGs (from X58 data/test, 1.9 GB zip) as PRIVATE dataset andrevale69/an2dl-test-images; k16 metadata
  now lists it (competition_sources emptied). k16 v2 pushed 17:28 CET (QUEUED); k15 now RUNNING.

### 2026-12-01 17:50 CET — literature scan (web) while Astra xhigh #4 (X58 jobs + error forensics) runs
- Dataset appears Galaxy10-DECaLS-like (10 identical classes; Galaxy10 keeps images with > 55% volunteer agreement -> boundary classes overlap).
- Reported Galaxy10 DECaLS results with ~16k training images: ~80-84% acc typical (GC-SWGAN semi-supervised 83.6%, pretrained ConvNeXt-nano 83.9%),
  best transfer-learning reports ~89-89.5% acc (DenseNet121, ResNet101); Astroformer reports conflicting numbers (81.55% / 94.86%).
  Per-class (GC-SWGAN, 90% labels): Disturbed F1 .54 (mostly confused with loose spiral), tight/loose spiral F1 .75/.76.
  => our OOF class F1 (0 .50, 6 .80, 7 .77) with only ~2.1k-3k labels is at/above published levels; 0/6/7 confusions are a known dataset-wide limit.
- Semi-supervised literature: FreeMatch/SoftMatch/SimMatch top in broad SSL benchmarks (mostly from-scratch / ViT-tiny; no evidence for pretrained ConvNeXt fine-tuning).
  Soft-label training helps most at small sample size. Zoobot / astronomy foundation models: forbidden by the rules (space-specific).
Sources: arxiv 2504.00500, 2304.05350, 2606.08826, 2102.08414 (GZ DECaLS), henrysky/Galaxy10, 2409.16071, Springer s41060-024-00713-8.

### 2026-12-01 18:00 CET — Astra 6.2 xhigh #4 (error forensics + X58), astra_xhigh4_x58_analysis_20261201/REVIEW.md; X58 HP6 fold-teacher job
- LPL blend: .85679 (295 errors), rescues 22 / harms 16, group-bootstrap 95% CI -.0029..+.0087 (84% positive); 0<->7 and 6<->7 errors 102 -> 108.
- Error-risk image properties (BH-corrected, same sign in all 4 folds): class 0 higher in-mask brightness (adverse quartile 26/34 errors vs 14/34);
  class 6 small half-light radius (18/53 vs 6/53); class 7 low blue outer light (31/81 vs 8/81). Loose->disturbed errors: centroid offset 5.3 px, axis ratio .56.
- HP6 intervention: angular averaging of the outer annulus drops P(loose) .787 -> .305 on correct loose spirals (outer-arm structure is the cue).
  Desaturation rule as inference fix: +.0004 only.
- Overconfidence: conf >= .95 -> acc .963; class-7 predictions at conf >= .90: 130/151 correct.
- 7 development galaxies have verified same-field copies in TEST (dev->test 04035->00753, 02893->01502, 00564->13619, 02334->13366,
  01952->03484, 00471->10439, 00175->01385); none across dev folds. Relevant for honest pseudo-label/graph validation (censor/remove).
- Pixel-morphology GBT member: standalone .610, blend -.0026 (dead). Proposed next: within-class group-DRO on the three adverse groups (LP-T, then LPL).
- X58 now runs src/hp_x58_hp6_fold_test.py (ported HP code at ~/hp_port, tmux x58-hp6): fold-1..4 HP6 checkpoints -> dev + test (RGB-corrected)
  4-rotation probabilities + CLS features (fold-honest teacher caches and graph features). GPU 100%, 55 C.

### 2026-12-01 18:05 CET — k15 scored (score_k15.py): re-centred and hybrid-radius log-polar Tiny are DEAD
- Standalone (s42/43/44): lp .8401/.8271/.8310; lpc .8244/.8169/.8224 (re-centring hurts ~-.01); lph .8257/.8269/.8218.
- As LP member, incumbent context: lpc per-seed -.0019 -.0034 -.0052, bag -.0026 (P .11); lph +.0014 +.0027 -.0036, bag +.0012 (P .71).
- New LP+B+LPL context: lpc +.0003 -.0023 -.0008, bag +.0007 (P .67); lph +.0002 +.0028 -.0002, bag +.0011 (P .75). Both FAIL; frame-centred
  log-radius grid stays. (The off-centre association of loose->disturbed errors is not fixed by moving the polar origin.)

### 2026-12-01 18:10 CET — k17 within-class group DRO (lpd) pushed
- kernel17/run.py sha fe83a739: log-polar Tiny, seeds 42-44 paired with lp; pixel features computed in-kernel (sky border median/MAD,
  central component mask, in-mask brightness, r50, outer (B-R)/(B+R)); quartiles from outer-training rows; epoch 1 CE, then per focus class
  weights 2/3 + 1/3*n_c/|G| on the previous-epoch hardest subgroup.
- Feature check vs Astra on the LPL-blend OOF errors (check_k17_groups.py): class 0 bright top quartile 23/34 errors vs 15/34; class 6 small r50 21/53 vs 5/53;
  class 7 low blue 32/81 vs 8/81 -> reproduced.
- Astra 6.2 medium code review: (1) DRO applied to any arm -> guarded with arm == "lpd" (fixed); (2) LR scheduler steps on GradScaler-skipped
  steps -> kept, identical to the paired lp baseline. CPU smoke passed. Pushed 18:05 CET (k16 still QUEUED).

### 2026-12-01 19:40 CET — kNN / label-propagation graph with real test nodes (fold 4): DEAD
- X58 HP6 fold-4 job done: dev reproduction 525 rows max abs 2.4e-7 vs archived wave5 fold-4 probabilities; 14,736 test (RGB-corrected) features/probs.
- graph_fold4_20261201/graph_fold4.py (predeclared Astra recipe: fold-4 HP6 encoder for all nodes, mutual 20-NN cosine, T .07, U-U x.25, Zhou .8 x50, mix .15;
  7 dev->test copies removed). Fold-4 results:
  old LP+B+L: no test nodes +.0009 (1 fix/1 harm), with test nodes +.0038 (3/1);
  new LP+B+LPL: no test nodes -.0048 (1/4), with test nodes -.0093 (0/5). Graph-only accuracy .826 -> .806 with test nodes.
  In the deployment context the graph harms; test nodes make the propagated labels worse. Not pursued further.

### 2026-12-01 20:35 CET — k17 group DRO (lpd) on Astra's error-risk slices: FAIL

Kaggle kernel17 (sha fe83a739), lpd seeds 42–44 vs paired lp seeds 42–44, strict OOF folds 1–4; scorer `outputs/runs/hp/kaggle_d2arms_20261130/score_k17.py`. Standalone lpd .8321/.8246/.8371 vs lp .8401/.8271/.8310. As LP member of the deployed context .35 HP6 + .65 (LP+B+LPL)/3: per-seed +.0024 +.0008 +.0034, 3-seed bag .8549→.8557 (Δ +.0008, P .73), folds +.0017 −.0005 +.0020 −.0001. In the old LP+B+L context Δ −.0006 (P .31). Per-class F1 (new context): class 0 .504→.494, class 6 .798→.806, class 7 .757→.761. Adverse slices ~125–129 rows per fold. Gate fails (bag Δ < .003, P < .9). Not promoted; LP stays plain.

### 2026-12-01 20:40 CET — Astra consultation #5 (gpt-6.2-astra, high effort)

Brief/review: `outputs/runs/hp/astra_high5_20261201/{BRIEF,REVIEW}.md`. Astra's opinion (not measured by us): realistic public target .87–.88, .8811 plausible upside, little evidence for .90 within 48h. Ranking: (1) after k16, one fold-honest ensemble soft-label LP-Tiny student (HP6+LP same-fold teachers, conf ≥.80, T 1.5, duplicate copies excluded), est. +.002–.004 deployed OOF, cap 3 Kaggle GPU-h; (2) no threshold calibration/stacking — Astra's label-free weighted-F1 adjustment flips sign with seed count (10c −.0008/−.0004; 11 +.0048/−.0025), equal L/LPL split only +.0018; (3) optional HP6 corruption-view inference replay on a 4GB GPU, est. 0 to +.002. Submission policy: submit S-next-11 but freeze final choice before seeing its score: 10c first choice, 10c + 11 if two final slots. Astra's replay of S-next-11: deployed OOF .84986→.85313, group-bootstrap P .879.

### 2026-12-01 21:10 CET — S-next-11 submitted (public 0.8652); prior-shift check: no shift, EM correction dead

S-next-11 = .35 HP6 + .65 (LP s42–44 + B s42–43 + LPL s42)/3 (Dell `final_lpl_20261201/S-next-11_LP42-43-44_B42-43_LPL42`, sha effccb52, 403 labels changed vs 10c). Public 0.8652 vs 10c 0.8688. Final choice had been frozen to 10c before the score (Astra #5 policy); no decision taken on this public score.
Prior shift (`outputs/runs/hp/kaggle_d2arms_20261130/prior_shift.py`): dev prior vs BBSE test prior (OOF confusion-corrected) agree within ~.008 for every class (class 0 .063 vs .062). Saerens EM lowers class 0 to .048 only because the blend under-predicts class 0 (argmax share .045 vs prior .063): model bias, not label shift. EM applied per OOF fold: .8499→.8473 (−.0026, 24 labels). Not a candidate.
Astra #6 (doubts: prior shift, OOF-vs-public proxy, deliverable freezing) aborted at Codex usage limit; to retry after 22:35.

### 2026-12-01 21:15 CET — k16 pseudo-label self-training probe (log-polar Tiny, seeds 42–43): POSITIVE SCREEN, gate seeds pushed

Kernel16 (sha 3bcf9f10), 1.47 h Kaggle. Per OOF fold f: teacher lpt (12 ep, folds≠f) → test probs (4-view TTA) → keep conf ≥.90 (10.2–10.7k of 14,736; class 0 only 177–306 kept of ~635–825 predicted) → student lpst on real + pseudo (6 ep) vs update-matched control lpsc on cycled real data (6 ep). Scorer `outputs/runs/hp/kaggle_d2arms_20261130/score_k16.py`.
Standalone wF1: lp .8401/.8271, lpt .8290/.8234, lpsc .8217/.8197, lpst .8388/.8370. Student vs control standalone +.017/+.017.
As LP member, context .35 HP6 + .65 (LP+B+LPL)/3: lpst vs lpsc per-seed +.0016 +.0046, bag2 .8539→.8574 (Δ +.0035, P .91), folds +.0055 −.0004 +.0083 +.0003; lpst vs production lp +.0025 +.0043, bag2 +.0022, P .86. Context 10c (LP+B+L): lpst vs lpsc +.0029 P .87; vs lp +.0029 P .95.
Caveat: lpt (same recipe as lp, new run) vs lp in 10c context is itself +.0031 (P .95) → run-to-run noise at 2-seed bags is ~±.003; the matched control is the valid comparison. Only 2 seeds → gate not evaluable. Pushed kernel16b (sha 48cd3522, identical code, seeds 44–45). Next if confirmed: Astra #3/#5 soft-label ensemble-teacher variant (HP6 fold-honest X58 caches + lpt test probs, conf ≥.80, T 1.5).

### 2026-12-01 21:40 CET — Astra consultation #6 (gpt-6.2-astra, high): OOF proxy, deliverable freeze, k16 re-scoring

`outputs/runs/hp/astra_high6_20261201/{BRIEF,REVIEW}.md`. Astra's replays (not yet re-run by us): (a) ten submissions S-next-7…11 replayed on strict OOF with submitted seed counts: Spearman OOF vs public .879 overall, −.40 among 10a/10b/10c/11 → OOF ranks large changes, not close calls. Correction to our S-next-11 note: the shipped 1-seed-LPL blend replays at OOF .85203 (not .85313, which used 3 LPL seeds) vs 10c .84986. (b) k16 re-scored with deployed B2/L3 bags and fold-stratified safety-group bootstrap (2,000): student vs matched control +.00118 (P .67), vs production LP +.00154 (P .79) — much weaker than our big-bag row-bootstrap numbers (+.0035, P .91). k16b must be scored that way. (c) k16 did not mask the 7 dev→test copies; mask them in the next student. (d) Soft-label follow-up design: same-fold HP6 + lpt average, conf ≥.80, q ∝ p^(1/1.5), 16 real + 16 pseudo per update, soft CE weight ramp to .5 over epoch 1, class-0 accepted examples oversampled up to 2× toward outer-training share (lowering threshold costs: class-0 .70–.80 band 7/13 correct), cap 3 Kaggle GPU-h. (e) Freeze 10c now: manifest + CPU rebuild verifying sha 1b8b4df9; reserve one clean-kernel execution before 2026-12-08.
- 21:40 CET: 10c CPU rebuild from per-seed probabilities on Dell (s10combine.py "42 43 44" "42 43" "42 43 44") reproduces submission.csv sha 1b8b4df9ee79bca1 and byte-identical probabilities.csv (backup /tmp/freeze10c/orig on Dell). Full manifest (code, env, weights/checkpoint hashes, splits) still to do.

### 2026-12-01 22:35 CET — night plan (user: Dell off 2026-12-02 05:00; submissions unrestricted tonight) + k18 pushed

- X58 HP6 fold-honest test caches complete for folds 1–4 (repro vs archived OOF max abs ≤ 3.6e-7).
- bundle8 (`build_bundle8.py`, Kaggle dataset an2dl-d2arms-bundle8): teacher = equal mean of HP6 fold-f + k16 lpt seed-s fold-f test probs; HP6/lpt argmax agreement .78; conf ≥.80, 7 dev→test copies masked; kept 10.2–10.4k per (seed, fold), class 0 188–242. Soft q = normalize(p^(1/1.5)).
- kernel18 (sha 020e0e9a, smoke OK on HP CPU): arm lpss, seeds 42–43; 16 real + 16 pseudo per update, CE + λ·softCE, λ 0→.5 over epoch 1, class-0 pseudo rows up-weighted toward outer-train share (cap 2×), updates matched to k16 student per (seed, fold). Compare vs k16 lpst / lpsc / lp with deployed bags (B2/L3) and fold-stratified group bootstrap.
- Dell exports copied to HP `outputs/runs/hp/dell_export_20261201/`; `hp_combine.py` reproduces 10c (sha 1b8b4df9) and S-next-11 (effccb52) byte-exactly, so blends can be built without Dell.

### 2026-12-02 00:17 CET — S-next-11b (LPL s42–43) public 0.8665

Built on HP with `hp_combine.py "42 43 44" "42 43" "42 43" LPL` (sha 159ef2c4, 396 labels changed vs 10c). Public 0.8665 (11 with LPL s42: 0.8652; 10c: 0.8688). Final choice stays 10c. Process error: the first submit call failed on a Kaggle token refresh (no submission), and my diagnostic retry was submitted with the placeholder description "x" (ref 59226240) instead of the intended text; the CLI cannot edit descriptions — fix in the Kaggle UI if wanted.

### 2026-12-02 05:30 CET — k16b + k18 scored strictly: pseudo-labelling adds nothing beyond seed count; S-next-11c / 12 submitted

Scorers: `score_strict.py` (deployed B2/L3 or LPL3 bags, fold-stratified group bootstrap 2,000), `score_variants.py`, `score_variants2.py`.
- k16+k16b hard student lpst, 4 paired seeds (42–45): vs matched control lpsc 10c ctx +.0029 P .89 (seeds +.0049 −.0001 −.0020 +.0035), LPL ctx +.0029 P .94 (one seed negative); vs production lp 10c ctx +.0007 P .66, LPL ctx +.0009 P .68. FAIL.
- k18 soft ensemble-teacher student lpss (sha 020e0e9a), 2 seeds: standalone .8334/.8353 (hard lpst .8388/.8370); vs lpst −.0012 (10c ctx) / −.0007 (LPL ctx); vs lp +.0003 / +.0021. Not better than hard labels. DEAD.
- Post-hoc blend variants looked large ((LP3+ST4)/2 in LPL ctx +.0068 P .99 vs 10c) but the seed-count control explains it: LPL ctx with LP7 plain seeds = .8563 vs (LP3+ST4)/2 .8566 (+.0003, P .58); LP3→LP7 is +.0032. Pseudo-labelling = more members, no new information. Interpretation: the plain-LP-vs-control gap (+.017 standalone) is mostly the control's 6-epoch undertraining.
- Submissions (informative; final stays 10c): S-next-11c (LP3 + B2 + LPL3, sha 7b27a640, deployed OOF .8531) public 0.8670; S-next-12 (4 equal LP3, B2, L3, LPL3, sha 7aab07ae, OOF .8521) public 0.8685. Public spread of all 10c-family variants: .8652–.8688 → leaderboard noise ≈ the OOF deltas we are testing.

### 2026-12-02 06:00 CET — k19 DINOv2 ViT-L/14 HP6-style probe pushed; partial 10c freeze manifest

- User approved using Kaggle + HP + X58 for further score research (Dell off today).
- kernel19 (sha c70653ed; v1 crashed: Kaggle auto-extracts dataset zips, fixed by locating dinov2/hub/backbones.py): official DINOv2 ViT-L/14 (dl.fbaipublicfiles.com, sha d5383ea8…, Apache-2.0, general-purpose LVD-142M) with the HP6 recipe transplanted (last 6 of 24 blocks, frozen final norm, CLS → LN → Dropout .1 → Linear; AdamW 3e-5/1e-3 wd .01; 20 ep; warmup 2 + cosine; C4 train/TTA; fp16 autocast instead of fp32). Arm vl6 seeds 42–44, strict folds 1–4; each fold model also predicts all 14,736 test images (RGB-corrected) → deployable 4-fold test ensemble without a final fit. Dataset bundle9 = weights + vendored dinov2 package (rev 7764ea0f). CPU smoke OK.
- Sanity for fold-ensemble deployment: HP6 4-fold test ensemble (X58 caches) agrees with production HP6 on 91.9% of test argmaxes (single folds 88.9–89.5%).
- Plan: score vl6 standalone vs HP6 OOF, then as (a) HP6 replacement and (b) extra member, strict deployed bags + group bootstrap; predeclared gate unchanged.
- `outputs/runs/hp/freeze_10c_20261202/MANIFEST_partial.json`: hashes of 10c submission (1b8b4df9), 9 member test-probability files, combiners, RGB order; TODO list for Dell-side items (checkpoints, weights, env, final-fit population, clean notebook run before 2026-12-08).

### 2026-12-02 08:10 CET — "more LP seeds" re-checked in the deployed 10c context (score_lp7.py, no new GPU)
- Kaggle lpt (k16/k16b 12-ep teacher = plain LP recipe; standalone .823–.845, within lp seed spread .827–.840) as extra LP members.
- 10c context (L third): LP3+lpt4 −.0008 (P .32); LP7 plain lp s42-48 +.0008 (P .76). The earlier +.0032 for LP3→LP7 holds only in the LPL context (LP3+lpt4 with LPL: +.0050 vs 10c, P .94, but fold 1 +.0002; vs 11c alone only ≈ +.0017).
- Correction of my earlier claim: more LP seeds is not a measured lever for the deployed 10c blend. Not submitted; second Kaggle slot kept free (weekly GPU quota ≈ 2 h after k19).

### 2026-12-02 09:55 CET — k19 result: DINOv2 ViT-L/14 HP6-style (vl6) does NOT help (score_k19.py, predeclared)
- k19 COMPLETE, 3 seeds × 4 folds plus 12 test fold-npys. This used up the Kaggle GPU quota (30.21/30 h; refresh 2026-12-05 00:00 UTC).
- Standalone: vl6 .802/.802/.804 (3-seed bag .8076) vs HP6 (ViT-B) .8161. Per class, vl6 is lower in most classes, including class 0 (.412 vs .428).
- Against deployed 10c (.8499):
  - (a) vl6 replaces HP6: −.0046, P .14.
  - (b) .35 slot = (HP6+vl6)/2: −.0036, P .09.
  - (c) (b) + LPL: −.0010, P .40.
  - All fail the gate, with every per-seed Δ negative. Not submitted.
- Interpretation (hypothesis, not tested): the HP6 recipe transplanted to ViT-L with fp16 / no accumulation is not better; the bigger backbone alone adds no information. Not worth porting to TPU as-is.

### 2026-12-02 10:40 CET — Astra 6.2 high #7 (astra_high7_20261202/REVIEW.md) + TPU launch
- Astra: keep 10c; start notebooks/report now. Public .88 is plausible upside; there is no measured route to .90.
  - Exp. 1: HP6 at 252 px (18×18 grid), estimated gate pass 15%.
  - Exp. 2: D4 (reflected) views for HP6, estimated 8%.
  - Dropped: 0↔7 specialist (Astra's fold-4 test gave 0 fixes, 1 harm); stacking (needs nested OOF); LoRA/full tuning.
- Exp. 2 running on X58 (src/hp_x58_hp6_d4.py in ~/hp_port; tmux x58-d4): wave5 fold checkpoints predict their held-out fold on the 4 rotations of the reflected image; C4 replay checked against archived probabilities.
  - First launch stopped by the thermal governor (nvidia-smi not on PATH in tmux; fixed, 90 °C limit unchanged).
  - A stray empty hp_port/.venv created by my uv call was removed.
- Exp. 1 = Kaggle k20 (TPU v5e-8, sha 8f586dda): HP6 recipe on torch_xla bf16, arms hp224 (matched control) / hp252, seeds 42–44 × folds 1–4 = 24 jobs over 8 cores, OOF only.
  - CPU smoke passed (252 positional interpolation OK). New dataset bundle10 = official ViT-B/14 weights (sha 0b8b82f8).
  - Kaggle allows 1 TPU batch session, so the queued probe k20p was deleted.
- Kaggle GPU quota: 0 h until 2026-12-05 00:00 UTC.
- Exp. 2 result (score_d4.py; outputs/runs/hp/x58_hp6_d4_20261202):
  - C4 replay vs archived wave5 max abs ≤ 3.6e-7.
  - HP6 standalone: C4 .8161, reflected-C4 .8146, D4 .8179 (41 argmax changes).
  - In 10c: .8499 → .8477 (d −.0022, P .14; folds −.0073 −.0029 −.0001 +.0014).
  - Pilot STOP (Astra rule d < .003). Mirrored views help HP6 alone but not the blend.

### 2026-12-02 15:05 CET — k20 still queued (TPU, more than 4 h); HP fallback pilot for exp. 1
- Kaggle k20 has been QUEUED for TPU v5e-8 since about 10:40 CET (TPU 0/20 h used, GPU 0 h left).
- Fallback: src/hp_252_pilot.py on the HP GTX 1050 (tmux hp252), arm hp252x.
  - Production HP6 recipe in FP32, micro-batch 16 × accumulation 2, at 252 px; seed 42, folds 1–4; thermal governor with the 90 °C limit unchanged.
  - Matched control = production HP6 seed 42 (224 px).
  - About 214 s per epoch, so roughly 72 min per fold and about 5 h in total.
- Decision rule (Astra): pilot d ≥ .003 in deployed 10c → seeds 43–44 (TPU k20 or Dell); otherwise stop.

### 2026-12-02 19:55 CET — exp. 1 pilot (HP6 at 252 px, HP FP32, seed 42) = STOP
- hp252x seed 42 standalone .8113 vs HP6 (224, same seed and recipe) .8161.
- In deployed 10c: .8499 → .8480 (d −.0019, P .31; folds −.0049 +.0009 −.0061 +.0030). Below Astra's .003 pilot rule, so stopped.
- Thermal: max 81 °C, 0 hard events (limit 90 °C unchanged).
- Kaggle k20 (TPU, same experiment) never left the queue (about 10 h, 0 TPU hours used). Deleted so it cannot spend quota on a stopped idea.
- Astra #7 experiments 1 and 2 are both negative. Combined with k16–k19: no measured lever left for the 10c blend. Final stays 10c (public 0.8688).
- X58: the unattended wave10 controller (w10_controller.py since 2026-11-29, custom-CNN family views) still occupies the GPU. Stopping it was blocked by the permission classifier and is left for the user to decide.

### 2026-12-03 01:00 CET — Dell back; HP6 seed bag (untested lever: the HP6 slot, weight .35, is a single seed-42 model)
- Hypothesis: averaging more HP6 seeds reduces variance in the .35 slot. LP3→LP7 helped only in the LPL context; HP6 seed bagging has never been measured.
- HP: src/hp_wave5_seed.py = exact production trainer (hp_wave5_train.py).
  - Changes: seed argument (init, order and views 42 → s), output wave5/train_s{s}, and the HP thermal governor added (90 °C unchanged).
  - Seeds 43–44, folds 1–4, tmux hp6seeds; 125 s per epoch, about 42 min per fold.
- Dell: src/dell_hp6_seed.py (copy at ~/hp6dell) = same recipe on Intel Arc XPU, FP32, on-the-fly 224 px, math SDPA (the fused XPU SDPA fails).
  - Seeds 45–46, tmux hp6dell; about 88 s per epoch.
  - Thermal: the first run hit 90 °C and the governor paused it. Restarted with a soft pause at ≥ 85 °C (until ≤ 78 °C); the hard limit of 90 °C is unchanged.
  - Each fold model also predicts the 14,736 test images (RGB-corrected, C4), so a fold-ensemble deployment needs no final fit.
- Predeclared scorer: outputs/runs/hp/kaggle_d2arms_20261130/score_hp6bag.py.
  - (A) mean of HP6 s42–44; (B) mean of all available seeds. Both replace the .35 slot.
  - Gate: d ≥ .003, P ≥ .9, ≥ 3/4 folds ≥ 0.

### 2026-12-03 06:30 CET — HP6 seed bag: STOP (gate fail)

- New strict OOF HP6 seeds 43/44 (exact production trainer `src/hp_wave5_seed.py`, HP CUDA, folds 1-4). Standalone weighted F1: s42 .8161, s43 .8127, s44 .8022; bag s42-44 .8167.
- Dell XPU seeds 45/46 (`src/dell_hp6_seed.py`) completed fold 1 only: the thermal governor hit 90-91 °C four times and aborted by design (THERMAL_STOP). Not used. The 90 °C limit was never relaxed.
- Predeclared scorer `score_hp6bag.py`, (A) HP6 slot = mean s42-44 in 10c: .8499 -> .8507, d +.0008, P .65, folds +.0004 +.0004 -.0020 +.0047. GATE fail (needs d >= .003, P >= .9). (B) identical (no further complete seeds).
- Single-seed swaps: s43 -.0008, s44 -.0057, so the 10c HP6 seed is not a lucky outlier, but bagging it does not move the blend.
- Decision: no submission; the final choice stays 10c (public 0.8688).

### 2026-12-03 09:40 CET — k21 (TPU v5e-8): logbook-hint arms for HP6, queued

- Rationale: the instructor logbook hints of 30/11 (fine-tune the whole network, lower lr for deeper/older layers), 01/12 (automated augmentation, not too strong)
  and 02/12 (noisy labels: "a crumb of doubt" ~ label smoothing) target exactly what HP6 does not do (6/12 blocks, flat block lr, C4 only, hard CE).
- Arms, seeds 42-44, strict folds 1-4, plus test predictions per fold model: ctl (HP6 as k20 hp224), llrd (full FT, lr 3e-5*0.8^(11-i)),
  llrdta (+ TrivialAugment without equalize/solarize, dropped after a pre-launch visual check), llrdtals (+ label smoothing .1).
- Kernel `kaggle_d2arms_20261130/kernel21/run.py` sha 91d7457a; CPU smoke passed (4 arms, finite loss, test probs sum to 1).
  Predeclared scorer `score_k21.py` (sha d213f83a): HP6 slot replaced (a) or averaged (b), standard gate vs deployed 10c.
- X58 (GTX 1050 Ti 4 GB, busy with wave10) and HP (GTX 1050 4 GB) are too small/slow for full ViT-B fine-tuning; Kaggle GPU quota is 0 until 2026-12-05.

### 2026-12-04 22:50 CET → 2026-12-05 — Weight-editing experiment (user idea): DEAD, nothing promoted

Folder `outputs/runs/hp/weight_edit_20261204/` (scripts `weight_edit.py`, `probe2.py`, `stack.py`, `w2_weightspace.py`, `score_w2.py`, `build_test.py`, `errors.py`; results `results_*.json`).
Protocol: strict OOF folds 1–4 (fold 0 sealed), reference = deployed S-next-13b structure (OOF .85196; 10c rebuild .8498566 exact), nested fit on 3 folds / score on the 4th, paired group bootstrap P.
- Exact final-layer edits (per-model temperature T and class bias; softmax(log p/T + δ) ≡ W/T, b/T+δ): bias only −.0010 (P .28); T+bias +.0015 (P .80, folds +.0075 +.0002 −.0040 +.0020); T only −.0006; shared wF1-optimised bias −.0026; blend decision bias −.0036. Same decision bias fitted and scored in-sample shows +.0062 → illusion from fitting known errors.
  Submitted as probe S-next-14 (T+bias fitted on folds 1–4 applied to the 13b member test probs; 141 labels changed): public **0.8694** vs 13b 0.8698 (neutral).
- Members are overconfident: fitted T ≈ 2.1–2.2 (HP6, ctl), 1.7 (LP), 1.5 (CNB, CNL), stable across folds.
- Nested multinomial stacker over 5 member log-probs: best +.0020 (P .70), folds inconsistent; equal weights remain near-optimal at n = 2,104.
- HP6 weight space (folds 1–4, seeds 43/44 fold models; on-the-fly frozen prefix reproduces stored view logits exactly): uniform seed soup standalone .8136 (s43 .8127, s44 .8022, 2× prob-ensemble .8122) but in the 13b blend −.0024 vs single seed (P .15) and −.0023 vs prob-ensemble; WiSE-FT α .5/.7/.85 standalone −.06/−.015/−.001 and no blend gain; nested α 0/−.001/−.002.
- Error anatomy (13b OOF): losses concentrated in classes 0/7/6 (0→7 32, 6→7 27, 7→0 25, 7→6 22; class 0 recall .42); 144 of 304 errors are unanimous across all 5 families (shared ceiling, consistent with known Galaxy-Zoo label ambiguity); oracle-any-member accuracy .912 vs .856.
Decision: no candidate passes the gate; 13b stays best. Do not use public Galaxy10-fine-tuned checkpoints (external data, possible test overlap).

### 2026-12-05 08:00–09:10 CET — Gap diagnosis: why the public score plateaus at ~0.870 (label-free test audit + HP6 blur probe)

Folder `outputs/runs/hp/blur_probe_20261205/` (`blur_probe.py`, `score_probe.py`, `score_all.txt`, `diag/*.py`, X58 inputs copied to `diag/x58/`, leaderboard snapshot `diag/public_leaderboard_20261205T0714Z.csv`). Inference only; strict folds 1–4; fold 0 untouched; no test labels exist, test used descriptively.
- Leaderboard 07:14 UTC: rank 55/173 at 0.8698. #1 0.8915 (142 submissions); #4–6 0.882–0.883 with ≤27 submissions; 20th 0.8773; median 0.8624. Public flat at 0.8682–0.8698 since 1 Dec.
- Logbook re-read (05/12 TTA, 04/12 report, 03/12 seeds, 02/12 noisy labels, 01/12 automated augmentation + regularisation): no new requirement.
- Test corruption audit (X58 khat, sky median, Dell RGB posterior): the corruptions co-occur. Blurred test images (khat > 1.6, 3,507) are flagged as permuted far less often (18.8% vs 36.5% of sharp ones) and the detector is unsure on 29.9% of them (vs 12.5%). A detector-independent colour-order estimator (galaxy-core|sky channel ordering; unpermuted train .667, flagged test .061; blur σ .8 moves it only to .653) gives **≈816 test images (5.5%) channel-permuted but not corrected**, ≈500 of them blurred.
- Predicted class mix, blurred minus sharp test images, size-matched by area quintile: class 3 +6.4 pts, 5 −3.8, 6 −3.0, 1 −1.8 (TV 9.1; khat > 2.2: TV 12.4). Same for every member (HP6, ctl, LP, CNB, CNL: TV 8.7–10.1) and also among images with certain RGB order (p_id ≥ .95: TV 10.0). Dark sky (< 30): TV ≈ 2 (negligible).
- HP6 blur probe (s43 fold models re-predict their own held-out fold, C4 TTA; identity reproduces stored logits exactly; blur strength matched to test noise ACF: khat 1.6–2.2 ≈ σ .5–.6, khat > 2.2 ≈ σ .8–.9 + fresh noise). n = 2,104: wF1 0.8127 → σ .5 0.8133 / σ .8 0.8060 / σ 1.2 0.7998; class-mix TV 0.5 / 0.9 / 1.8 pts, class 3 never increases; losses are 6→7 swaps (class-6 recall .74 → .66 at σ 1.2). **The test class-3 drift is not reproduced → selection effect of the blurred subgroup, not a model error.** Estimated test cost of blur for HP6 ≈ 0.001.
- k21 natural experiment (same DINOv2 ViT-B, 3 seeds × 4 folds): llrdta (full FT + LLRD + TrivialAugment) standalone bag 0.8258 vs ctl 0.8167 (+0.009); in the 13b blend replace +0.0002 (P .57), add to HP slot +0.0010 (P .83). Same blurred-test drift as ctl (TV 9.2 vs 10.1).
- 13b OOF: 186 of 304 errors are made by all five member bags (6→7 23, 0→7 22, 0→3 13, 7→6 13, 7→0 11, 0→2 10); 69 of them at blend confidence ≥ .9.
- Verdict: no hidden bug. Remaining measurable hole = RGB detector on blurred images (≈5.5% of test; scaled from the first RGB fix's +0.014 on 4,522 images ≈ +0.002–0.003). Blur, dark sky, prior shift, grey swap, test↔train copies (7) are not levers. Further gains need structurally new members (bigger/high-res ViT with full FT + auto-augment; real Noisy-Student SSL), not tuning.
