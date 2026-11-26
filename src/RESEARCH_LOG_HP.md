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
