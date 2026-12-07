# Dell research log — first wave, 2026-11-25

## Protocol and provenance

Branch exp/dell-modern-cnn-hybrid, base commit 8974d6869cd7fb2311c159a487bcf09aaf72e73a. Original integration branch and Opus log preserved. Official authenticated Kaggle rules checked: no external data, only general-purpose pretrained models, no space-specific models or cross-team sharing. Instructor logbook 25 November emphasizes understanding every line and using AI to learn/check. AI assistance: ChatGPT and Codex (review/implementation support). Team must review, understand, and reproduce all work. No Kaggle submissions or Git pushes. No external astronomical data. Course retrieval query completed using hybrid retrieval and neural reranking; 2026_AN2DL_08_CNN_TL_Data_Scarcity.pdf p.123 recommends small output layer, train it first, then low-LR fine-tuning; p.121 frozen CNN + trainable MLP example. Relevant motivation: ConvNeXt arXiv:2201.03545, EfficientNetV2 arXiv:2104.00298, rotation-aware galaxy morphology arXiv:1503.07077 and arXiv:2311.01500 (literature motivation, not competition performance predictions).

Manifest SHA256 99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9; split SHA256 bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db. Clean mask !grey && !blank && overlay_decision == clean. Fold 0 reserved; no fold 0 prediction, training or threshold tuning in this wave. Development folds 1–4 have 586/600/593/603 clean images. All duplicate groups stay within one fold.

## Data quality (dell_manifest_audit.py)

outputs/runs/dell/manifest_audit_direct_v1/: 333 manual files, 272 development files verified byte-for-byte, 61 outer manual decisions quarantined. 271 development automatic aliens all included in manual folder (including train_02047); 796 grey, one blank, 25 uncertain (13 grey). Conservative reviewed mask unchanged, 2382 clean. 721 potential grey corrections based on existing group membership, unanimous clean group label and hypothesized swap (2/3 or 5/6); no independent image pair verification; zero approved or used in training. No independent new visual review, no 100% recall claim. Original files untouched.

## Modern CNNs: DELL-001/002 (dell_modern_cnn_direct.py)

Hypothesis: general-purpose pretrained CNN feature extractors complement morphology features. Frozen encoders, full uncropped RGB 224x224 bicubic resize, model-specific published normalization (ConvNeXt ImageNet means/std; EfficientNetV2 mean/std .5), one view. EfficientNet native training resolution 300 differs; 224 intentionally matched screening. Verified exact checkpoint card via Hugging Face API (Apache-2.0); timm implementation Apache-2.0, ConvNeXt original MIT; ConvNeXt V2 official weights CC BY-NC, deferred. No external training data downloaded. Exact revision and weight SHA in config.json. Local isolated deps: torch 2.14.1+xpu from original lock; torchvision 0.29.1+xpu, timm 1.0.31, huggingface-hub 2.4.0, safetensors 0.8.0 installed --no-deps in direct_deps only. HF optional API import warns missing httpcore2, but local checkpoint path works and no model download through Python. Weights in direct_weights, do not commit.

Feature shapes: ConvNeXt [N,768], EfficientNet [N,1280], hybrid concatenate 36 scalar columns (804/1316). Train-fold standardization, linear or 128 hidden GELU/dropout .3 MLP, 10 logits, CE, AdamW lr=.001 wd=.01, batch64, 40 epochs, seed42, best weighted F1 selected on fold4. 1779 train, 603 validation. No augmentation or TTA; single view. These are selection scores, not independent estimates. Feature extraction FP32 XPU batch8; model head training CPU. All weights, metrics, probabilities, histories, scalers and configs saved.
 
| Encoder | Head | Data | Weighted F1 | Macro F1 |
|---|---|---|---:|---:|
| ConvNeXt Tiny | linear | image | .580456 | .566727 |
| ConvNeXt Tiny | MLP | image | .584314 | .541558 |
| ConvNeXt Tiny | linear | hybrid | .625591 | .598822 |
| ConvNeXt Tiny | MLP | hybrid | .633816 | .609475 |
| EfficientNetV2-S | linear | image | .644024 | .604432 |
| EfficientNetV2-S | MLP | image | .651196 | .616823 |
| EfficientNetV2-S | linear | hybrid | .654401 | .616196 |
| EfficientNetV2-S | MLP | hybrid | .664466 | .622316 |

ConvNeXt frozen parameters 27,820,128, EfficientNet 20,177,488. XPU FP32 batch8 microbenchmark 132.81 vs 89.84 images/s, allocated peak 212.69 vs 147.66 MiB. End-to-end extraction 27.68/36.96s (86.04/64.45 images/s), process peak RSS 2856/3422 MiB. FP32, BF16, FP16 forward finite; optimizer update on frozen features and checkpoint restore passed, full encoder backward/mixed precision training not yet verified. CPU benchmark batch4 28.39/38.01 img/s. Benchmarks brief and workload-dependent. No claim full training qualified. CNN job f489ab54 exit 0, 101.93s. Next: rotate folds with fixed or nested head selection, then qualify last-stage backward and fine-tune EfficientNet first, compare ConvNeXt for ensemble diversity. Do not select on fold0.

## HP integration: DELL-016 (dell_hp_fusion_screen.py)

Four-fold development CV: exact ID alignment, split/manifest/cache SHA, class and group validation. Physical feature ordering checked against galaxy_features.py; 36 scalars (no PSD/HOG), no fold0 fit. L2 logistic C=1.0, train-only scaling, seed42. OOF F1 weighted/macro:
physical .5913/.5659; Small CLS .5743/.5447 -> +physical .6022/.5755; Small radial .6000/.5653 -> .6267/.5950; Base CLS .6248/.5947 -> .6577/.6266; Base radial .6627/.6275 -> .6684/.6362. Paired group bootstrap 500 replicates (conditional on fitted models), deltas +.0279 [.0149,.0407], +.0267 [.0152,.0373], +.0329 [.0212,.0440], +.0058 [-.0032,.0139]. Last interval inconclusive; positive evidence other three, exploratory multiple comparisons. 36 fitted heads, numerical checkpoints/scalers, metrics, OOF p0..p9. Job 1bd9a851 exit 0 in 31.24s. No HP re-extraction. Results not comparable to outer 0.7454 CNN ensemble. Compare matched OOF CNN, DINO, then fusion/averaging.

## Reproduction

Run from isolated worktree with existing authorized competition data and shared read-only v1 outputs. Use uv run --locked --no-sync. For CNNs set PYTHONPATH="$PWD/outputs/runs/dell/direct_deps" and use src/dell_modern_cnn_direct.py --model convnext_tiny.fb_in1k or --model tf_efficientnetv2_s.in1k --batch 8. For fresh audit and HP fusion run their scripts only in fresh output directories (existing results are deliberately protected). Notebooks summarize and verify measured artifacts; helper modules and checkpoints must be packaged appropriately for final reproducibility. No production/integration changes, commits or pushes.

## Limitations and next decision

This wave establishes frozen representation baselines and morphology complementarity, not leaderboard performance or final model choice. No attention benchmark, full fine-tuning, extra seed, grey correction training, independent visual review, test predictions, calibration or final ensemble yet. Matched CNN fold4 head-selection results require rotation/replication. The code and data audit must be reviewed by the team. Prioritize EfficientNetV2-S hybrid fine-tuning after OOF confirmation, plus conservative duplicate-pair verification for candidate grey corrections.

# Wave 2 — 2026-11-25

## Protocol and qualification

Existing isolated worktree and base revision 8974d6869cd7fb2311c159a487bcf09aaf72e73a retained; Wave 1 outputs untouched. Official rules rechecked; no new pretrained checkpoints, external data, Kaggle submissions, commits, or pushes. Split and manifest hashes unchanged. HP Wave 1 frozen caches available; newer HP/X58 artifacts not present at initial inspection. The previous Codex review completed; the Wave 1 artifact CSV, not its transcription, is authoritative (EfficientNet image-only MLP .6512). No fold 0 tuning, fitting, or prediction.

Reused EfficientNetV2-S checkpoint tf_efficientnetv2_s.in1k, Apache-2.0, exact SHA b8a4b5462df66612e3c0e63781f73f7890ccdac8bcd950b4fc0ba0c0f29bda1f. Qualification passed FP32/BF16/FP16 last-stage backpropagation, optimizer updates, frozen parameter/BN buffer hashes and restoration. Batch 8, seven steps each: 24.49/28.14/31.10 images/s; peak XPU allocations 479/652/650 MiB. BF16 chosen for adaptation, not asserted to be more accurate. All backbone modules eval mode; only final stage, projection and BN affine trainable (14,892,072 encoder parameters). Cached deterministic FP32 frozen prefix [2382,160,14,14] and pooled features [2382,1280], no augmentation; exact cache SHA 58bccf2186dc90f522439bafa3058fdce377b1f66609fdaa85b591ba7a6bd119. Per-image embedding layer normalization and train-fold morphology StandardScaler; 128 GELU/dropout .3 head, AdamW head LR .001, backbone LR 3e-5, two-epoch warmup/cosine, batch16, 12 epochs, fixed final epoch, seed42, fold4. Short screen deliberately avoids a 30–50 epoch run until convergence evidence. All checkpoints resumable; no best checkpoint selected using evaluation fold. Training-only loss histories; held-out evaluation once at end.

Completed 001 frozen image .585312/.545350, 002 frozen hybrid .621847/.598189, 003 final-stage image .702796/.660545 (weighted/macro). Trainable params 165258/169866/15057330; times 1.10/.96/190.98s. 003 peak XPU 502 MiB, training loss .01025 at epoch12 signals potential overfit. Matched paired group bootstrap 003−001 +.11748 [.08184,.15622]; 002−001 +.03654 [.00828,.06236]. 004 running at log snapshot; final outcome recorded separately after completion. These are single-fold fixed-schedule results, not pooled OOF or outer validation.

## Grey pair verification and corruption

721/721 previously proposed candidates met direct per-pair criteria: smoothed clipped correlation >=.985, raw clipped RMSE <=12, per-channel gain 1.45–2.7/spread <=.35, offset -15 to 22, residual noise 3–12, identity best among D4 transforms (tolerance 1e-5). All same-fold/group and proposed label supported by clean group agreement. 179/183/181/178 per folds 1–4, no fold0; no labels changed. Direct evidence and manifest in wave2/grey_pair_audit_v2; SHA 34120ad241f6f008acbf76f4607fb373861cb6520c1f963289cbc2d8da9a97b1. Criteria based on earlier development evidence, not independently calibrated; accepted for experimental ablation only.

Corruption screen uses frozen EfficientNet image MLP; no morphology on transformed images, avoiding cached-feature inconsistency. 1779 clean train, 543 eligible grey train copies, 1771 groups; fold4 603 clean and 178 real-grey diagnostic examples. Fixed 12*ceil(1779/16) updates; uniform sampling or uniform group then within-group instance. Synthetic copies use matched train-only gain/offset/noise parameters at native resolution before resizing. Synthetic validation uses only randomly drawn train-pair photometry for all 603 clean fold4 records. Results (clean / real grey diagnostic / synthetic weighted F1):
- group clean .5841/.5693/.5419
- group corrected .5989/.6562/.5347
- group synthetic .5881/.6325/.5271
- uniform clean .5947/.6192/.5481
- uniform corrected .5832/.6626/.5055
- group corrected+synthetic .5813/.6376/.5222
- group half corrected .5976/.6289/.5597.
Clean paired group bootstrap full corrected vs group clean +.01477 [-.01185,.03972], half +.01346 [-.01216,.03900]. Uniform corrected synthetic robustness vs uniform clean -.04262 [-.08088,-.00829]. No sufficient evidence to adopt corrections as final data; half/group-balanced candidates warrant replication. Real grey labels are hypotheses and only four classes represented; not independent ground truth. Sampling weights and IDs stored per arm.

## Frozen representation fusion and ensembles

Four-fold group-disjoint development evaluation, train-only StandardScaler, logistic fixed C1; no eval-fold checkpoint selection. DINOv2-B radial 2304 dims .66267/.62754, EfficientNet 1280 .60715/.58276, Eff+36 morphology .62379/.60031, DINO+Eff 3584 .68192/.64694, DINO+Eff+physical 3620 .68604/.65085, DINO+ConvNeXt+physical .66638/.63036. Morphology delta on Eff +.01664 [.00485,.02656]; triple concat morphology delta +.00412 [-.00211,.01121]. Triple concat vs DINO paired CI [.00877,.03715].

Fixed equal probability averages (no learned weights): DINO+Eff .68448/.65466; DINO+Eff+physical independent classifier .70316/.67154; DINO+Eff+ConvNeXt .67990/.64372. Best triple independent ensemble delta vs DINO +.04049, paired group bootstrap [.02569,.05533]. DINO/Eff disagree .40260, error correlation .35913, 286 DINO errors rescued by Eff, 424 reverse, 505 both wrong. This is exploratory comparison of predeclared fixed combinations; strongest selected retrospectively, not independent final assessment. All OOF p0..p9 and per-class metrics saved. Nonlinear 30-epoch fixed-schedule fusion MLP screen launched; final results recorded separately.

## Reproduction and artifacts

All output paths relative to outputs/runs/dell/wave2. Use uv run --locked --no-sync, with PYTHONPATH="$PWD/outputs/runs/dell/direct_deps" for CNN-dependent scripts, limit CPU threads; fine-tune one XPU job at a time. Scripts: dell_wave2_finetune.py --qualify, then --fold 4 --epochs 12 --precision bf16 --batch 16; dell_wave2_grey_pairs.py; dell_wave2_corruption_ablation.py; dell_wave2_corruption_followup.py; dell_wave2_fusion.py; dell_wave2_ensemble.py; dell_wave2_fusion_mlp.py; dell_wave2_compare.py; dell_wave2_notebook.py. Separate fresh paths required for already completed runs. Notebook dell_wave2_finetuning_corruption.ipynb is an executed artifact audit rather than a self-contained training notebook. Existing Wave 1 code, checkpoints and docs preserved. Warnings: optional HF API import httpcore2 absent, CPU probe Level Zero Sysman warning; local checkpoint and XPU computation successful. Uncompleted optional branches (additional unfreezing, resolution, auxiliary families, gating, ConvNeXt fine-tuning) deferred pending first matched comparison and rotating confirmation.

## Completed fold4 matched comparison and follow-up

DELL-W2-004 final-stage hybrid completed .715204 weighted / .686412 macro F1, accuracy .718076, 15,061,938 trainable parameters, 178.29s train time, peak XPU 505.33 MiB. Paired group-bootstrap 004−002 +.09336 [.05988,.12841], 004−003 +.01241 [-.01113,.03803]: fine-tuning gains are supported in fold4, extra morphology after adaptation is inconclusive. Both training losses ~.01 at epoch12; defer greater unfreezing until independent rotating-fold confirmation. Frozen 30-epoch MLP OOF screen: EfficientNet .63796/.61037, Eff+physical .64903/.62797, DINO radial .67727/.64728, DINO+Eff .68545/.65310, DINO+Eff+physical .68499/.65548. Fixed equal-probability triple logistic ensemble .70316 remains stronger than either frozen concatenation head.

Rotating confirmation job 40e19722 launched serially on folds 1–3, same four matched arms, fixed 12 epochs and seed42, BF16 last-stage; no fold0. Fold1 frozen image/hybrid completed .60575/.62267 weighted F1 at snapshot; fine-tuned results pending. No claim of complete rotating fine-tuning or pooled fine-tuned OOF yet. Repeat seeds and paired pooled OOF comparisons after confirmation. No commits/pushes, unchanged original split/manifest, no submission.

# Wave 3 — 2026-11-25

## Wave 2 final rotating confirmation (completed)

Job 40e19722 exit 0, 1369.77 s for folds1–3. All 16 arms/folds completed seed42 fixed 12 epochs. Weighted F1 by fold1/2/3/4 and pooled weighted/macro:
- 001 frozen image .60575/.60220/.61955/.58531; pooled .604787/.576029, total training 4.22s.
- 002 frozen hybrid .62267/.62960/.64644/.62185; pooled .631571/.603975, total training 3.86s.
- 003 last-stage image .65994/.69826/.68475/.70280; pooled .687353/.662267, total training 848.98s.
- 004 last-stage hybrid .66060/.70735/.70693/.71520; pooled .697855/.678012, total training 819.43s.
Paired group bootstrap, 2000 replicates, recomputed Wave3: 003−001 +.082566 [.064101,.100697]; 004−002 +.066284 [.049286,.083756]; 004−003 +.010502 [-.001317,.022904]. Fine-tuning improves all four folds; morphology improvement after adaptation inconclusive. Single seed; fixed schedule, no eval checkpoint selection.

## Wave 3 reference audit

Existing worktree/branch and base revision 8974d6869cd7fb2311c159a487bcf09aaf72e73a retained. Original split and manifest SHA verified; correction manifest SHA 34120ad241f6f008acbf76f4607fb373861cb6520c1f963289cbc2d8da9a97b1. Official authenticated Kaggle rules rechecked 16:27; no external data, only general-purpose pretrained checkpoints, no new checkpoint or submission. Fold0 locked. Dell train IDs independently verified for all 16 models. HP received_wave2_rotation_20261125 IDs and compact cache SHA verified, fold metric identities match recomputed scores, checkpoint identity and preprocessing metadata present. HP transfer has only fold metrics, not classifier training ID lists or head checkpoints, hence fold-specific training provenance not independently fully auditable. No newer HP/X58 artifacts at initial inspection.

Reference output wave3/ensemble_reference_v1, 2382 records and 2370 groups; exact class order p0..p9, probabilities finite and normalized. HP C4 .714236/.691241; Dell image .687353/.662267; Dell hybrid .697855/.678012; HP+image .718366/.695550; HP+hybrid .727050/.703762; HP+image+physical .740340/.722166; HP+hybrid+physical .743839/.720833, folds .728653/.752201/.732811/.760173. All central results reproduced. 2000 group-bootstrap deltas: triple−HP +.029603 [.013938,.044545]; triple−HP+hybrid +.016790 [.007617,.025070]; triple−previous frozen ensemble +.040680 [.026008,.055147]. Fixed weights, retrospective composition screening on development OOF, not unbiased final assessment. Full member predictions, hashes, confusion, classification report, fold metrics and pairwise error correlation saved.

## Descriptor and augmentation protocol

dell_wave3_descriptor_audit.py: four training-fold samples/class (40, folds1–3), original 256 RGB exact D4 transforms, recomputed all 36 physical scalars. Original cache matches recomputed identity. Largest p95 absolute changes in training SD units: minor_width_centre .072991 (max .129221), m20 .001911 (max .003646); others p95 <1e-5. Canonical original-image descriptors remain measurements of the same object under exact D4; no claim exact numerical invariance. No photometric augmentation in hybrid runs; image-only for corruption. D4 prefix cache uses actual transformed 224 inputs, not rotated activations; identity Wave2 cache reused and checked. See wave3/descriptor_d4_audit.

Regularization screening: fixed 12 epochs, batch16, final stage+head, seed42, fold4. 011 random C4 exact per-image views; 012 stronger wd .05, label smoothing .1, dropout .4, backbone lr 1.5e-5 (bundle, not isolated individual effects); 013 combines both. 020–023 group-balanced corruption fine-tuning image-only, same step budget as clean, half/all corrected or synthetic training pairs, train-only photometry; clean and synthetic holdout plus real-grey diagnostic. No permanent label changes. Training scripts saved, actual completion status to be recorded separately. No commit/push.

## Completed Wave 3 rotation inference and fixed pooling

D4 cache finished, [8,2382,160,14,14], 2,390,384,768 bytes, SHA 05affd533f10efea6fa7a6b32b3079ba348f7915d814331e2e3890c0681432cc, 155.61s, peak XPU allocation 234.92MiB, RSS 3811.5MiB. Each actual transformed image passed through frozen prefix; identity reproduced. All 8 fold-specific Wave2 checkpoints loaded with training ID assertions. Identity maximum absolute probability difference <=4.12e-6. Eight-view tail inference ~80.1s image /79.4s hybrid over all development images, excluding prefix construction; no direct single-view timing claim.
Pooled weighted/macro: image single .687353/.662267, C4 .711805/.691226, D4 .714297/.690351; hybrid single .697855/.678012, C4 .706151/.688248, D4 .713981/.694737. Group-bootstrap deltas: image C4 +.024452 [.010939,.035830]; image D4 +.026944 [.014076,.038593]; hybrid C4 +.008296 [-.005640,.020644]; hybrid D4 +.016126 [.003794,.028818]. Both D4 gains supported; hybrid C4 inconclusive. Exact C4/D4 orbit aggregation invariant to permutation of its views, not a separate new-image test. Per-class and actual reflection consistency in rotation_diagnostics. Image D4 reduces NLL 1.5968→1.0744, ECE (15 equal-width bins) .2202→.1121; hybrid D4 NLL 1.5650→1.0594, ECE .2087→.1156. No fitted calibration.
Fixed equal-weight ensembles with original HP C4 and physical: image C4 .745428/.720000, image D4 .748854/.722957, hybrid C4 .746644/.720509, hybrid D4 .744644/.718516. Best exploratory fixed-schedule reference .748854, +.005015 [-.005888,.015608] vs .743839, not conclusive. Equal geometric pooling original members .742287, alternative HP family .738510, neither better. Removing HP/Dell/physical reduces original triple by .03836/.02052/.01679; all paired intervals exclude zero. All predictions, per-fold/per-class metrics and bootstrap outputs saved in wave3/rotation_inference and fixed_pooling. No fitted ensemble weighting.

## HP final bundle and checkpoint selection caveat

New bundle received_wave2_final_20261125 detected at 16:33. File hashes, source hashes and fold configuration identities verified against final_transfer_manifest.json. HP-W2-014 adapted ViT-B CLS model reports .777542/.762804 pooled OOF from best checkpoints. Source hp_wave2_train.py explicitly uses evaluation fold weighted F1 each epoch to select best.pt; best epochs 18/13/19/8 on folds1–4. Therefore these are selection-biased exploratory development scores, NOT equivalent to Dell fixed-final-epoch OOF. Final epoch20 per-fold historical weighted F1 .755376/.778841/.773643/.782412; final-epoch probability vectors not in transfer. Need HP to export last.pt epoch20 evaluation predictions, no checkpoint selection/retraining, before fixed-schedule integration. The verified source uses group-disjoint train/val masks, no evidence of gradient training on held-out fold; limitation is model selection, not label training. 
Exploratory selected-checkpoint HP alone .777542; +physical .777076, +Dell image D4 .770653, +Dell hybrid D4 .774901, +image D4+physical .772504, +hybrid D4+physical .771878; none improves HP alone. Save separate wave3/hp_final_integration_exploratory, never replace fixed-schedule reference. Newly available frozen HP source confirms train-only scaler and logistic C1 fitted on all four training views, probability mean on evaluation views. Independent float64 refit .708442 with 99.16% label agreement; source-matched float32/max_iter2000 refit .711026 with 99.54% agreement and mean absolute probability difference .001224, not bit-identical (potential numerical environment difference, exact cause unverified). Retain transferred .714236 frozen probabilities and document limits.
No X58 artifacts present at 16:36.

## Active execution and adaptive continuation

Job 0bc266c2 rotation completed. Job f35b6f51 serial fold4 screens 011/012/013 and 020/021/022/023 started after rotation completed, one XPU process at a time. 011 random C4 training, 012 regularization bundle, 013 combined, then corruption controls/half/all/synthetic. Fixed 12 epochs; matched step count; RNG reset after cache construction; group-level sampling RNG separate from within-group draws; save state/optimizer/RNG each epoch. Regularized hybrid evaluates single/C4/D4; corruption image-only single/C4 + real-grey diagnostic and synthetic eval. No correction default adoption.
Job c7787a67 waits for completed seven screen artifacts then uses predeclared gates in dell_wave3_promote.py: regularized hybrid D4 gain >=.01 on fold4 vs Wave2 hybrid D4 and macro nondecrease; corrected arm clean single gain >=.015 vs group-balanced clean and synthetic F1 nondecrease. At most one promising arm per category promoted; correction confirmation includes matched clean control. Seed43/44 repeat strongest eligible architecture, image D4 baseline unless promoted regularized pooled gain >=.005; fixed seed mean and HP/physical integration saved. If any screen missing, promotion stops explicitly. These are retrospective development decisions, not unbiased final evaluation. No concurrent XPU training.

## First rotation-training screen completed (16:38)

DELL-W3-011 fold4 seed42, hybrid final-stage, random C4 each example each epoch, 12 fixed epochs, 15,061,938 trainable parameters, 225.02s training, peak XPU allocation 501.66 MiB. Final training CE .22150 (Wave2 unaugmented ~.01131); not proof of generalization. Single .712701/.676966 weighted/macro, C4 .740523/.724042, D4 .740767/.719452. Matched Wave2 hybrid fold4 single .715204, C4 .728187, D4 .744608. Paired 1000 group bootstrap: single −.002502 [-.026969,.022602], C4 +.012336 [-.010339,.037124], D4 −.003842 [-.026164,.020329]; all inconclusive. HP+011 D4+physical fold4 .771751 (exploratory, not pooled). D4 gate not met by 011. 012 began 16:38:16, 013 and 020–023 queued serially; adaptive continuation waiting. Partial screen summary and bootstrap saved. Wave3 is not yet complete; do not infer results for pending arms, correction or additional seeds.

## Wave 3 adaptive confirmation and seed completion

{
  "regularized": null,
  "corrected": null,
  "gates": "regularized D4 +.01 vs Wave2 hybrid D4 fold4 with macro nondecrease; corruption clean single +.015 vs matched group-balanced clean and synthetic F1 nondecrease",
  "baseline_hybrid_fold4": 0.7446084014599796,
  "seed_selection": "highest pooled D4 among existing image baseline and promoted regularized hybrid, require >=.005 improvement to replace baseline; corrected-data confirmation separate due different inference protocol",
  "limitations": "post-screen model selection on development, no final unbiased claims",
  "seed_arm": "010i"
}

Completed OOF metrics:
name,weighted_f1,macro_f1,accuracy
image_d4_seed42,0.7142966540797593,0.690351354852625,0.7208228379513014
hybrid_d4_seed42,0.7139811606036988,0.6947372700172515,0.7208228379513014
seed42,0.7142966540797593,0.690351354852625,0.7208228379513014
seed43,0.7146080145173302,0.696932703353059,0.7195633921074727
seed44,0.7132242410895187,0.6893821298076916,0.7170445004198153
hp,0.7142364140221358,0.6912409941336102,0.7187237615449202
physical,0.5912623658170308,0.5658830123112921,0.5999160369437447
seed_mean,0.7185369143509879,0.697094597564265,0.7241813602015114
hp_seed_mean_physical,0.7502529060329294,0.7247447562181282,0.7590260285474392
hp_seed42_physical,0.7488544203732954,0.7229574753887108,0.7573467674223342

Paired bootstrap:
a,b,delta,low,high
seed42,seed_mean,0.004240260271228591,-0.004166905496295006,0.013524884116254673
hp_seed42_physical,hp_seed_mean_physical,0.0013984856596339634,-0.00485007196065605,0.007479770501319561

Seed variance:
{
  "arm": "010i",
  "seed_results": [
    0.7142966540797593,
    0.7146080145173302,
    0.7132242410895187
  ],
  "mean": 0.7140429698955361,
  "sample_sd": 0.0007259297306717199,
  "equal_seed_ensemble": {
    "weighted_f1": 0.7185369143509879,
    "macro_f1": 0.697094597564265,
    "accuracy": 0.7241813602015114
  },
  "seconds": 1826.9654607459997
}

# Wave 4 — central integration and submission preparation (2026-11-25)

No new EfficientNet training. Worktree exp/dell-modern-cnn-hybrid, base 8974d6869cd7fb2311c159a487bcf09aaf72e73a. Original split/manifest hashes unchanged. Authenticated official rules rechecked: general-purpose pretrained allowed, external data/space-specific checkpoints prohibited, individual submission requirement. No leaderboard tuning, new outer evaluation, test-image reads or submission.
HP received_wave3_inference_20261125: all 64 manifest files verified; four last.pt hashes match transferred Wave2 checkpoints/configs, training/eval ID hashes exactly reconstructed, fold/group separation, fixed final epoch20 and logits independently reaggregated for all five inference policies. HP-W3-002 .772774/.758408 reference; HP-W3-003 D4 .771977/.759280. Earlier evaluation-selected .777542 remains exploratory. HP final transfer c280009d still polling HTTPError, no partial files consumed. Dell three-seed D4 .718537/.697095 verified train-ID lists and checkpoint hashes. X58 fold4 complete archive hash and all extracted probability hashes verified; checkpoint/source not transferred, only metadata provenance. Full X58 OOF importer rejects missing folds; no extrapolation.
Full OOF fixed-weight grid: HP70/Dell30 .780907/.767039, +.008134 [-.000328,.016741] vs HP; HP80/Dell10/physical10 .778847/.765303, +.006073 [.000555,.011922]. Best HP70/Dell30 rescues 62, harms 41. Nominal intervals conditional on fitted predictions, retrospective selection, no multiplicity adjustment. HP-only fallback preserved. Fold4-only HP+X58 Shared C4+Dell equal .807819/.792958 vs HP .782412/.759832, +.025407 [.001228,.049293]; HP+X58 equal .806343. Promising but not pooled. Full OOF and fold4 outputs separated.
Development replay: Dell three-seed D4 actual 64 raw fold4 inputs, shared frozen prefix verified identical, 10.903s, max delta 2.805e-7, XPU 396.6MiB peak, RSS 1869.9MiB; estimated 14736 images ~2510s. Physical raw 64, 2.298s, exact replay, ~529s estimated. HP received raw reflection 4-view timing proxy ~4061s for 14736, X58 ordinary ~60s based on transferred 603-image measurement. Native machine parallel recommended. Central full OOF merge .7809074722, delta 1.11e-16. Official sample schema id,label 14736; negative checks and authorization gates pass. No test probabilities generated.
Development retention varies by class, class3 49.3% vs class7 93.2%; corruption/selection and calibration may contribute to historical .7454 outer vs .6661 public gap; no causal proof, no new test pixel analysis. HP class0 F1 .3305, class7 .6311. HP NLL .7273/ECE .0563; HP70/Dell30 .6711/.0301; HP80/Dell10/physical10 .6559/.0140.
Wave4 draft candidate selection and approval-gated final-training/native inference/outer evaluator/central merger/submission validator saved. Dell/physical raw inference validated; new training code not executed; HP native adapter syntax-checked only (native dependencies on HP); X58 final model source/checkpoint not available. Team review and authorization required, fold0 not pristine due prior historical assessments. See wave4/candidate_selection.md, submission_readiness.md, research_consolidation.md, model_provenance.json and draft JSON. No commit/push or new architecture training.

## Final integration gate (2026-11-25 18:01 CET)
Wave4 references preserved with SHA list. HP HTTP receiver c280009d intentionally stopped: sender code returns 503 until primary_complete; HP was still training. Private authenticated Tailscale SSH verified both machines; one-shot explicit-file SHA/atomic staging receiver used. HP seed43 all folds 30 files, X58 fold4 12 files, X58 folds1/2 14 files, native smoke artifacts transferred. No unrelated training interrupted. HP seed43 actual final.pt epoch20, configuration, training/eval hashes, history, logits and pooled probabilities verified; OOF .773112/.757981, seed42+43 .775061/.760277. Existing 70/30 weight with updated HP .783276/.766674, +.008215 vs two-seed HP, nominal CI [.000390,.016199], 55 rescued/35 harmed. HP80/Dell10/physical10 .780926/.764583, +.005865 CI [.000853,.011164]. No renewed weight search. X58 fold1 .697699, fold2 .760471, fold4 .737076, fixed epoch80 actual checkpoints/source hashes/external config/history verified; legacy ckpts lack embedded config and explicit train IDs, reconstruct membership via selection source and counts. No partial OOF reported.
Native smoke: four train fold1/four held-out fold4, one optimizer update each on Dell XPU, HP CPU (one-block and two-block CLS), X58 CPU, zero checkpoint restoration probability differences; AdamW states restored; HP frozen prefix reuse exact; X58 C4 delta 7.45e-9, original epoch80 probability replay max delta 4.3e-7. Legacy X58 checkpoint restricted loader initially rejected NumPy RNG metadata, fixed using explicit allowlist only for known verified hash; partial first smoke preserved. X58 SSH noninteractive PATH required explicit locked uv environment. Dell optional HF API httpcore2 import warning local weights unaffected. Physical 20 train, 4 held-out fit/restore delta zero. Native smoke outputs privately transferred, verified and merged; synthetic 14736 official IDs/argmax CSV validator passed, negative fixtures rejected and deleted, no real competition outputs. Smoke config cannot authorize outer/final/test. Native release adapters versioned, preserved old Wave4 scripts; HP two-block CLS tested, combined CLS-radial not yet verified. Full authorized training and outer/test runs not executed.
Predeclared final complete-artifact grid/one-shot collector, readiness check at 18:00 both HP/X58 false. Full-ready branch syntax checked, not executed. Provisional candidate document and exact commands final_gate/final_gate_execution.md. Proposed conservative outer rule max3 candidates, +.005 gain, macro nondecrease, positive lower CI preferred; crossing zero flagged for review, cost tie margin .002; team approval still mandatory. No fold0 images, test images, submissions, commits or pushes. Stop independent experiments now; await completion signals, no polling.

## Wave 5 — paired consistency learning (2026-11-25)
Authorized development-only research; independent Dell submission public 0.7074 reported by team. No new submission authorized. Original clean OOF 0.718537 weighted / 0.697095 macro and all approved final artifacts remain immutable. Review under original repository tmp/claude-independent-review cross-checked without adopting dataset-wide v2. Original 1470 edges classified 1249 confirmed, 208 overlay false, 13 weak edge-on false; 80 new links, 62 cross-fold. 996 grey observations have non-grey partners, 993 genuinely clean; 721/721 previous accepted sources verified. Development-only strict pair manifest: 735 eligible grey observations / 525 source groups, 14 new same-fold pairs; fold4 552 training pairs / 393 source groups and 183 evaluation pairs. All 735 eligible PNG pair scores independently replayed, max differences <5.5e-7. Genuine conflicting source groups 125/279/875 excluded from paired supervision; original clean labels retained. No fold0 or test pixels read. Reference equivalence 26/26 pass, objective unit tests 5/5 pass. Matched control + corrected-grey CE + detached embedding cosine and detached KL at .1/.3/1; r90 clean KL compute/exposure control .3. Same fixed 12 epochs and clean minibatches; one grey per group per epoch, normalized by expected groups per update. Fixed promotion >=.005 clean weighted gain, nondecreasing macro; at most two rotations. Learning curves fixed epochs versus matched full-data updates. See outputs/runs/dell/wave5/experimental_protocol.md, pair_manifest_report.json and executed src/dell_wave5_audit.ipynb. Codex CLI sol-6.2 rejected by account; implementation direct, isolated new files. No commit/tag/push.

Wave 5 completion: DEVELOPMENT_COMPLETE; 9 fold4 screening arms; promoted []; learning curve rows 8. See fold4_screening.csv, fold4_group_bootstrap.json, rotating_oof.json, learning_curves.csv, executed src/dell_wave5_results.ipynb. No new submission or fold0 evaluation.

## Wave 6 — heterogeneous integration and offline distillation pilot (2026-11-25)
Prepared integration command encountered pool-name shadowing (HP audit), retained original source unchanged; versioned dell_wave6_audit_complete.py and dell_wave6_integrate.py fixed it and ran unchanged predefined comparison plan. All 2382 development IDs/2370 groups, four fixed HP/X58 folds verified. HP two-block 0.785618 weighted/0.770535 macro, HP1block 3seed .774161/.761225, Dell .718537/.697095, X58 .736651/.706786. Best HP/X58 50:50 .804026/.788091, nominal group CI delta [.008812,.027939], 98 rescued/46 harmed. HP/X58/Dell 60/20/20 .802023/.783075, NLL .592467/ECE .014702. HP/Dell 70/30 .796385. No weight search, no new test access or upload. HP still running independent final inference. Teacher HP-W3-011 b2 CLS fold4 epoch20 seed42 verified train IDs exactly 1779 folds1–3 and disjoint 603 eval IDs/groups. Pinned DINO source+weights transferred privately; fused XPU SDPA failed; math backend CPU replay max logit delta 4.27e-5, extraction running locally. Opus proposal adapted to cheaper C4 tempered probability targets (not logit average), T4 alpha .7, Dell hard CE no smoothing, matched 12 epochs. Five CPU tests pass. See wave6/experimental_protocol.md and environment.json.

Wave6 KD completion: {'status': 'DEVELOPMENT_COMPLETE', 'promoted': False, 'no_fold0': True, 'no_test': True, 'no_submission': True, 'fold4_comparison_sha256': 'd14f8f3d0b862174d97b6c0ed2fed03fcc9f38d048324dee5a7ad787eb12efab'}; baseline weighted 0.7459782138018145; KD weighted 0.7528922754492996. No new submission.

## Wave 7 — 2026-11-26: competition release and morphology augmentation
Astra 6.2 independent Codex review job 0ad86418 examined (exit0); exact historical CLI version not established. Existing 0.7933 public HP2/Dell fallback unchanged. Prepared HP2/X58seed42 50/50 and HP2/X58seed42/Dell 60/20/20 using validated member probabilities only, exact 14736 ID order, native checkpoint and source verification, arithmetic replay max0; submissions f165953e60fd983c712cca58ac9ec2cc2c0a8c2a42884624513702c4cf0166cc and 128b233d350656ae8b4f4158d17dfe129c96ff8759a1c71fe355cd515c427886, no upload. HP4 development 2382/2370, four native final checkpoints and C4 per-view replay max2.39e-7; replicated weighted F1 HP4 .803721, HP4/Dell .803448, HP4/X58 .809445, three families .808319, HP4/HP2 .805652. Nominal group CI of all four blend deltas crosses zero; triple NLL .573662 ECE .011222. Fold1–3 pooled HP4 .799076, HP4/X58 .806159, triple .805322. KD Wave6 results notebook executed, original no-promotion unchanged. HP4 V2 still training; X58 seed43 fold1 training; one-shot guarded scripts prepared, no polling. New rotation protocol fixed before results: matched identity/D4/continuous, seed42, folds1–3 train, fold4 eval, 8-view finite bank rotated raw RGB pixels prior to prefix, no new eval augmentation, fixed12 epochs, CE, matched exposure. Job b3caf829 launched; results pending. See wave7/augmentation_protocol.md and hp4_development. No fold0 or test pixel reads, no new weights search, commits, or push. Existing research snapshot branch untouched.

Wave 7 measured augmentation completion: {"promoted": false, "standalone_gate": false, "ensemble_gate": false, "standalone_delta": -0.02381005654758872, "ensemble_delta": -0.0032013334898781665, "rule": "against matched finite D4: +.010 standalone and macro nondecrease, ensemble decline <=.002; or +.005 ensemble and macro nondecrease; must also not underperform identity on corresponding metric; nominal screening"}
               name  weighted_f1  macro_f1  accuracy      nll    brier    ece15  high_confidence_wrong_ge_09     delta    ci_low   ci_high  rescued  harmed
                 d4     0.749985  0.725479  0.756219 0.803687 0.371717 0.088759                           26  0.000000  0.000000  0.000000        0       0
         continuous     0.726175  0.698530  0.733002 0.794503 0.379342 0.074291                           23 -0.023810 -0.045377 -0.001981       13      27
           identity     0.752330  0.729137  0.759536 0.925015 0.385738 0.118224                           36  0.002345 -0.019307  0.023530       22      20
        ensemble_d4     0.819902  0.807390  0.824212 0.530326 0.258053 0.027563                           14  0.000000  0.000000  0.000000        0       0
ensemble_continuous     0.816701  0.798209  0.820896 0.533127 0.259290 0.028635                           14 -0.003201 -0.010996  0.004491        2       4
  ensemble_identity     0.815060  0.802896  0.819237 0.540518 0.260418 0.031426                           14 -0.004842 -0.011585  0.001617        1       4
     ensemble_dell3     0.816273  0.804003  0.820896 0.539287 0.260510 0.028952                           12 -0.003629 -0.011383  0.004199        2       4
No final fit or upload; executed results notebook SHA-256 292a699e8ee3011b46613312923160599a1f3b6e91c0082ba40a20294a717ebd.


## Wave 9 — overnight strict robustness (2026-11-26)

{
  "pooled_results": [
    {
      "comparison": "primary_oof",
      "arm": "none",
      "seed": 42,
      "clean": 0.700700510906378,
      "macro": 0.6822686215144963,
      "mixed": 0.6157729326176484,
      "ece": 0.12124163198734958,
      "scope": "complete strict OOF"
    },
    {
      "comparison": "primary_oof",
      "arm": "perm",
      "seed": 42,
      "clean": 0.7285668264189329,
      "macro": 0.7137044255421243,
      "mixed": 0.7000626669330571,
      "ece": 0.06936447550633475,
      "scope": "complete strict OOF"
    },
    {
      "comparison": "seed43_oof",
      "arm": "none",
      "seed": 43,
      "clean": 0.702968539615214,
      "macro": 0.6843900976629897,
      "mixed": 0.6080918044408231,
      "ece": 0.11848583455448661,
      "scope": "complete strict OOF"
    },
    {
      "comparison": "seed43_oof",
      "arm": "perm",
      "seed": 43,
      "clean": 0.7214626625996627,
      "macro": 0.7035512192245688,
      "mixed": 0.6955457461446128,
      "ece": 0.0694888260905342,
      "scope": "complete strict OOF"
    },
    {
      "comparison": "seed44_oof",
      "arm": "none",
      "seed": 44,
      "clean": 0.7069206150221473,
      "macro": 0.6907173364635709,
      "mixed": 0.61807269173167,
      "ece": 0.11291279257412706,
      "scope": "complete strict OOF"
    },
    {
      "comparison": "seed44_oof",
      "arm": "perm",
      "seed": 44,
      "clean": 0.7255786298169006,
      "macro": 0.7070060446679819,
      "mixed": 0.6860479662379725,
      "ece": 0.07209777328180263,
      "scope": "complete strict OOF"
    }
  ],
  "best_fold_results_scope": "single fold, not pooled or leaderboard; not model selection",
  "elapsed_seconds": 8451.70017170906,
  "counts": {
    "complete": 28,
    "failed": 0,
    "skipped": 9,
    "running": 0
  },
  "completed_training_runs": 27,
  "training_seconds": 5025.547021635008,
  "best_clean": {
    "run": "perm_fold2_seed42",
    "arm": "perm",
    "seed": 42,
    "fold": 2,
    "clean": 0.7440222540329108,
    "macro": 0.7425180999054981,
    "mixed": 0.7046204802883304,
    "perm_mean": 0.7118601438955425,
    "perm_pooled": 0.7121684266327457,
    "blur": 0.5802144481023832,
    "nll": 0.869777582966455,
    "ece": 0.0724331595126049,
    "brier": 0.3769540886692939,
    "seconds": 176.5825961499795,
    "peak_xpu_mib": 501.58544921875,
    "updates": 1188,
    "exposure": 18876,
    "checkpoint": "/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/dell/wave9_overnight_robustness_20261126/runs/perm_fold2_seed42/final.pt"
  },
  "best_mixed": {
    "run": "perm_fold4_seed42",
    "arm": "perm",
    "seed": 42,
    "fold": 4,
    "clean": 0.7320214887551831,
    "macro": 0.7144716738014589,
    "mixed": 0.7240837592339132,
    "perm_mean": 0.7271954033780071,
    "perm_pooled": 0.7275127900981854,
    "blur": 0.600376475830074,
    "nll": 0.7707641472923844,
    "ece": 0.06970147961611996,
    "brier": 0.36819175661107056,
    "seconds": 186.7216631770134,
    "peak_xpu_mib": 501.58544921875,
    "updates": 1188,
    "exposure": 18948,
    "checkpoint": "/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/dell/wave9_overnight_robustness_20261126/runs/perm_fold4_seed42/final.pt"
  },
  "best_macro": {
    "run": "perm_fold2_seed42",
    "arm": "perm",
    "seed": 42,
    "fold": 2,
    "clean": 0.7440222540329108,
    "macro": 0.7425180999054981,
    "mixed": 0.7046204802883304,
    "perm_mean": 0.7118601438955425,
    "perm_pooled": 0.7121684266327457,
    "blur": 0.5802144481023832,
    "nll": 0.869777582966455,
    "ece": 0.0724331595126049,
    "brier": 0.3769540886692939,
    "seconds": 176.5825961499795,
    "peak_xpu_mib": 501.58544921875,
    "updates": 1188,
    "exposure": 18876,
    "checkpoint": "/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/dell/wave9_overnight_robustness_20261126/runs/perm_fold2_seed42/final.pt"
  },
  "decisions": [
    {
      "comparison": "balanced_screen",
      "passed": false,
      "folds": [
        4
      ],
      "seed": 42,
      "clean": 0.0015059273250735972,
      "macro": -0.0038871301439964423,
      "mixed": -0.008176323653355744,
      "clean_ci": [
        -0.019057216517016817,
        0.021865360142235654
      ],
      "mixed_ci": [
        -0.028372780378375363,
        0.011411822893546045
      ],
      "minority_classes": [
        0,
        1,
        5,
        8
      ],
      "recall_delta": [
        -0.057142857142857134,
        0.0,
        0.0,
        0.0,
        0.0,
        0.03703703703703709,
        -0.0535714285714286,
        0.04878048780487809,
        0.022222222222222254,
        0.017857142857142794
      ],
      "per_fold": [
        {
          "fold": 4,
          "baseline_clean": 0.7320214887551831,
          "candidate_clean": 0.7335274160802567,
          "mixed_delta": -0.008176323653355744
        }
      ]
    },
    {
      "comparison": "js_matched_screen",
      "passed": false,
      "folds": [
        4
      ],
      "seed": 42,
      "clean": -0.0008070509371809198,
      "macro": -0.007969608427668695,
      "mixed": 0.003068020530417437,
      "clean_ci": [
        -0.009254146524440173,
        0.00765314047770381
      ],
      "mixed_ci": [
        -0.0055249124436156875,
        0.01179315944048601
      ],
      "minority_classes": [
        0,
        1,
        5,
        8
      ],
      "recall_delta": [
        0.0,
        0.019607843137254832,
        0.0,
        0.0,
        -0.125,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
      ],
      "per_fold": [
        {
          "fold": 4,
          "baseline_clean": 0.7210562933707622,
          "candidate_clean": 0.7202492424335812,
          "mixed_delta": 0.003068020530417437
        }
      ]
    },
    {
      "comparison": "js_vs_perm_screen",
      "passed": false,
      "folds": [
        4
      ],
      "seed": 42,
      "clean": -0.011772246321601898,
      "macro": -0.01608084248440722,
      "mixed": -0.023214699809239847,
      "clean_ci": [
        -0.03624848666431322,
        0.010882099117113457
      ],
      "mixed_ci": [
        -0.04575844737372939,
        -0.0018670786936779242
      ],
      "minority_classes": [
        0,
        1,
        5,
        8
      ],
      "recall_delta": [
        -0.14285714285714285,
        0.0980392156862745,
        0.0,
        0.016393442622950727,
        0.0,
        -0.03703703703703698,
        -0.0714285714285714,
        0.0,
        0.0,
        0.0535714285714286
      ],
      "per_fold": [
        {
          "fold": 4,
          "baseline_clean": 0.7320214887551831,
          "candidate_clean": 0.7202492424335812,
          "mixed_delta": -0.023214699809239847
        }
      ]
    },
    {
      "comparison": "primary_oof",
      "passed": true,
      "folds": [
        1,
        2,
        3,
        4
      ],
      "seed": 42,
      "clean": 0.027866315512554918,
      "macro": 0.03143580402762802,
      "mixed": 0.08428973431540865,
      "clean_ci": [
        0.014017455560037579,
        0.042103655927775444
      ],
      "mixed_ci": [
        0.06665207914861951,
        0.10121873137760923
      ],
      "minority_classes": [
        0,
        4,
        6,
        8,
        9
      ],
      "recall_delta": [
        -0.007518796992481203,
        -0.0045045045045044585,
        0.02631578947368418,
        0.02066115702479332,
        0.07894736842105265,
        0.025210084033613467,
        0.04739336492890989,
        0.0771604938271605,
        0.029239766081871288,
        -0.018099547511312264
      ],
      "per_fold": [
        {
          "fold": 1,
          "baseline_clean": 0.6886275681728208,
          "candidate_clean": 0.7053134960710095,
          "mixed_delta": 0.07737274527185645
        },
        {
          "fold": 2,
          "baseline_clean": 0.7072892518567033,
          "candidate_clean": 0.7440222540329108,
          "mixed_delta": 0.08891053390496817
        },
        {
          "fold": 3,
          "baseline_clean": 0.7002369758022373,
          "candidate_clean": 0.7310058121773111,
          "mixed_delta": 0.05228898245629354
        },
        {
          "fold": 4,
          "baseline_clean": 0.7048907275233113,
          "candidate_clean": 0.7320214887551831,
          "mixed_delta": 0.11714496532209451
        }
      ]
    },
    {
      "comparison": "primary_screen",
      "passed": true,
      "folds": [
        4
      ],
      "seed": 42,
      "clean": 0.02713076123187186,
      "macro": 0.0260351402917548,
      "mixed": 0.11714496532209451,
      "clean_ci": [
        -0.0003369092734960221,
        0.054297715325489576
      ],
      "mixed_ci": [
        0.07831308895795874,
        0.15507172379093426
      ],
      "minority_classes": [
        0,
        1,
        5,
        8
      ],
      "recall_delta": [
        0.0,
        0.019607843137254832,
        0.012987012987012991,
        0.016393442622950838,
        0.0,
        0.01851851851851849,
        0.0892857142857143,
        0.08536585365853655,
        0.022222222222222143,
        -0.0535714285714286
      ],
      "per_fold": [
        {
          "fold": 4,
          "baseline_clean": 0.7048907275233113,
          "candidate_clean": 0.7320214887551831,
          "mixed_delta": 0.11714496532209451
        }
      ]
    },
    {
      "comparison": "seed43_oof",
      "passed": true,
      "folds": [
        1,
        2,
        3,
        4
      ],
      "seed": 43,
      "clean": 0.018494122984448746,
      "macro": 0.01916112156157901,
      "mixed": 0.08745394170378973,
      "clean_ci": [
        0.005626425669540544,
        0.03148608060346734
      ],
      "mixed_ci": [
        0.0704795625582042,
        0.10502637707558911
      ],
      "minority_classes": [
        0,
        4,
        6,
        8,
        9
      ],
      "recall_delta": [
        -0.045112781954887216,
        -0.0045045045045045695,
        0.02631578947368418,
        0.02892561983471076,
        0.05263157894736836,
        0.050420168067226934,
        0.033175355450236976,
        0.021604938271604923,
        0.029239766081871288,
        0.004524886877828038
      ],
      "per_fold": [
        {
          "fold": 1,
          "baseline_clean": 0.6784122162696838,
          "candidate_clean": 0.7284317188191943,
          "mixed_delta": 0.10064291749494758
        },
        {
          "fold": 2,
          "baseline_clean": 0.7080124939139479,
          "candidate_clean": 0.7087764691365872,
          "mixed_delta": 0.07321848195188074
        },
        {
          "fold": 3,
          "baseline_clean": 0.7222604661111006,
          "candidate_clean": 0.7256513881292745,
          "mixed_delta": 0.0829747024466515
        },
        {
          "fold": 4,
          "baseline_clean": 0.7006536836059456,
          "candidate_clean": 0.7156020286669071,
          "mixed_delta": 0.09162487011155995
        }
      ]
    },
    {
      "comparison": "seed43_screen",
      "passed": true,
      "folds": [
        4
      ],
      "seed": 43,
      "clean": 0.014948345060961543,
      "macro": 0.006047597262204496,
      "mixed": 0.09162487011155995,
      "clean_ci": [
        -0.011254730645280275,
        0.04137889916519063
      ],
      "mixed_ci": [
        0.05239279745295748,
        0.12780606659625085
      ],
      "minority_classes": [
        0,
        1,
        5,
        8
      ],
      "recall_delta": [
        -0.08571428571428572,
        -0.05882352941176472,
        0.0,
        0.049180327868852514,
        0.0,
        -0.03703703703703698,
        0.1071428571428571,
        0.09756097560975607,
        0.0444444444444444,
        0.0
      ],
      "per_fold": [
        {
          "fold": 4,
          "baseline_clean": 0.7006536836059456,
          "candidate_clean": 0.7156020286669071,
          "mixed_delta": 0.09162487011155995
        }
      ]
    },
    {
      "comparison": "seed44_oof",
      "passed": true,
      "folds": [
        1,
        2,
        3,
        4
      ],
      "seed": 44,
      "clean": 0.018658014794753264,
      "macro": 0.016288708204410973,
      "mixed": 0.06797527450630247,
      "clean_ci": [
        0.005217991290656474,
        0.03273147987438729
      ],
      "mixed_ci": [
        0.050976493968968244,
        0.08487673824562754
      ],
      "minority_classes": [
        0,
        4,
        6,
        8,
        9
      ],
      "recall_delta": [
        0.03759398496240601,
        -0.05855855855855863,
        0.042763157894736836,
        0.05371900826446285,
        0.02631578947368418,
        0.03361344537815125,
        0.023696682464455,
        0.015432098765432167,
        -0.005847953216374213,
        0.009049773755656076
      ],
      "per_fold": [
        {
          "fold": 1,
          "baseline_clean": 0.6772528875163949,
          "candidate_clean": 0.702077408997426,
          "mixed_delta": 0.03689079546006957
        },
        {
          "fold": 2,
          "baseline_clean": 0.7180501622051036,
          "candidate_clean": 0.7432299983006673,
          "mixed_delta": 0.06637109623365511
        },
        {
          "fold": 3,
          "baseline_clean": 0.7181649363015102,
          "candidate_clean": 0.7272584778410763,
          "mixed_delta": 0.07759061569007608
        },
        {
          "fold": 4,
          "baseline_clean": 0.7119278822373813,
          "candidate_clean": 0.7252553047449888,
          "mixed_delta": 0.08727148786395889
        }
      ]
    },
    {
      "comparison": "seed44_screen",
      "passed": true,
      "folds": [
        4
      ],
      "seed": 44,
      "clean": 0.013327422507607434,
      "macro": 0.014221098050455905,
      "mixed": 0.08727148786395889,
      "clean_ci": [
        -0.011762052332513259,
        0.03938339265672674
      ],
      "mixed_ci": [
        0.05004297893245014,
        0.12534566003135358
      ],
      "minority_classes": [
        0,
        1,
        5,
        8
      ],
      "recall_delta": [
        -0.02857142857142858,
        0.0,
        0.012987012987012991,
        0.0491803278688524,
        0.125,
        0.01851851851851849,
        0.017857142857142905,
        0.024390243902438935,
        0.022222222222222254,
        0.0
      ],
      "per_fold": [
        {
          "fold": 4,
          "baseline_clean": 0.7119278822373813,
          "candidate_clean": 0.7252553047449888,
          "mixed_delta": 0.08727148786395889
        }
      ]
    }
  ],
  "recommendation": "Propose strict identity EfficientNet with p=.5 uniform nonidentity RGB permutations for team review",
  "protected_mismatches": [],
  "remaining_dependencies": [
    "complete compatible HP/X58 OOF unavailable; do not claim pooled ensemble",
    "corrupted ensembles deferred unless same corruption and view semantics are supplied by each member; never combine clean and corrupted predictions"
  ]
}

Full report: outputs/runs/dell/wave9_overnight_robustness_20261126/REPORT.md. No final training or inference.

## Wave 11 — pretrained CNN diversity and foreground-aware two-view (2026-11-27/28)

Strict folds 1–4 (2,104 rows / 2,097 families, manifest 2bca20c6…); fold 0 and test never read; no final fit, upload, commit or push. Logbook checked 23:05 (27/11 "Validation Split" advice; no architecture prescription). Protocol frozen before fitting (`protocol.json` + addenda 1–3, all timestamped before the results they govern). New backbones: timm DINOv3 ConvNeXt-T LVD-1689M @39c7bb32 (sha a7637753…, DINOv3 License — team must accept; satellite variant excluded) and ConvNeXt V2-T FCMAE→IN22k→IN1k @b1dd4623 (sha 6652fd90…, CC-BY-NC-4.0); both match Hub LFS hashes; existing direct_deps reused. XPU qualified (CPU/XPU cosine ≥ 0.9999999; 163/103 img/s; ≤683 MiB).
Frozen (pooled OOF): DINOv3 linear 0.6851 vs EfficientNetV2-S 0.6641 (+0.021 [0.001, 0.041]) vs ConvNeXt-T IN1k 0.6035; ConvNeXt V2 failed the fold-4 gate (0.645/0.668) and was stopped. Stage-2 feature fusion +0.0017 n.s. Promoted DINOv3 last-stage fine-tuning (stage 3 + head, 15.7 M params, cached FP16 stage-2 activations, fixed 12 epochs, BF16, ~65 s/fold): full view **0.7686** [0.750, 0.787] (folds .723/.788/.782/.779), +0.034 [0.017, 0.052] vs Dell-perm 3-seed, +0.037 vs X58; class-6 F1 equals HP6, class-0 F1 0.38 (X58 0.24); error correlation with HP6 0.557 (X58 0.459).
Foreground crop (image-only, training-fold min_side, audited on training rows; v0 rejected for absorbing field stars; an fg-extraction NaN bug caught by a pair-count check before any fit and quarantined): frozen fg improves smallest-quartile accuracy +0.079 [0.033, 0.125] (central zoom +0.052), but after fine-tuning fg − full on Q1 is −0.010 n.s. Two-view: frozen D − max(A,B) +0.001, fine-tuned D − A +0.0001 → fusion not supported; D ≈ centre-crop control; fixed probability average of the two fine-tuned views 0.7731 (+0.0045 n.s.). Attention fusion not run (gate unmet).
Heterogeneous: neutral. No predefined blend gains ≥ +0.003 with CI excluding 0 vs B0 0.8244 / B1 0.8251 (best cells B1+.2 FT +0.0038 [−0.002, 0.010]; .5 HP6 + .5 FT-avg +0.0035 [−0.005, 0.011]); additive into B0 negative. In the same slot FT beats Dell-perm in 11/13 slots (50/50 with HP6 +0.0115 [0.002, 0.021]) without class-0 cost. Corruption: FT blur σ1.5 0.745 (Dell-perm 0.600, X58 0.420), permutation mean 0.693; blends never lose robustness. HP6-s43 anchor (HP Wave 7, verified) gives larger gains, but Dell-perm gains too — not candidate-specific.
Decision: promote fine-tuned DINOv3 ConvNeXt-T (full view) as the Dell representation for team review; no deployment change justified. Abandon ConvNeXt V2, frozen heads as members, separate fg view / two-view fusion after fine-tuning, stage-2 fusion, fixed zoom. Process RSS 4.8–7.1 GB during fine-tuning (memmap pages) exceeded the 4 GiB target — reported. Full report: outputs/runs/dell/wave11_multiscale_foundation_20261127/REPORT.md.


## Wave 12 — adaptation depth and ResGC4 integration (2026-11-28)

Strict 2104/2097, original reference B=.824357, ResGC4 N0/N2 equal HP6 .828280/.828397 (nominal CI spans zero; original screen failures retained); D1 full .768630, fixed .5HP6/.25ResN2/.25D1 .830240, vs N2 gain .001843 <.003. All 1920 X58 transfer hashes verified, 12 checkpoints/memberships checked, earliest rerun w8_common.py source version missing. XPU render permission temporarily unavailable, restored externally; D2 qualification finite, 122/122 tensors updated, frozen prefix unchanged, peak 1085MiB, 15.30 img/s. D2 protocol frozen, controller pending launch. No final fit, test, upload, commit or push. Full report under outputs/runs/dell/wave12_adaptation_integration_20261128/REPORT.md.

### Wave12 adaptation completion (2026-11-28)

## D2 execution outcome

Controller status: complete. Elapsed seconds: 1918.2.
Registry: {"4": {"state": "complete", "started": 1795859345.3872716, "log": "/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/dell/wave12_adaptation_integration_20261128/logs/D2_fold4.log", "exit_code": 0, "seconds": 475.6518785953522}, "1": {"state": "complete", "started": 1795859822.932847, "log": "/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/dell/wave12_adaptation_integration_20261128/logs/D2_fold1.log", "exit_code": 0, "seconds": 481.98934984207153}, "2": {"state": "complete", "started": 1795860304.923292, "log": "/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/dell/wave12_adaptation_integration_20261128/logs/D2_fold2.log", "exit_code": 0, "seconds": 472.36794114112854}, "3": {"state": "complete", "started": 1795860777.2922986, "log": "/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/dell/wave12_adaptation_integration_20261128/logs/D2_fold3.log", "exit_code": 0, "seconds": 480.07912158966064}}.

| Scope | Candidate | wF1 | macro | NLL | ECE |
|---|---|---:|---:|---:|---:|
| [1, 2, 3, 4] | D2 | 0.811118 | 0.793164 | 0.628781 | 0.069475 |
| [1, 2, 3, 4] | D1 | 0.768630 | 0.746446 | 0.735241 | 0.075549 |
| [1, 2, 3, 4] | B | 0.824357 | 0.808180 | 0.578684 | 0.053584 |
| [1, 2, 3, 4] | D1_triple | 0.826647 | 0.813305 | 0.545338 | 0.022629 |
| [1, 2, 3, 4] | D2_triple | 0.829471 | 0.816824 | 0.527718 | 0.012506 |
| [1, 2, 3, 4] | D1_res_triple | 0.830240 | 0.817551 | 0.530026 | 0.022543 |
| [1, 2, 3, 4] | D2_res_triple | 0.833365 | 0.819292 | 0.511483 | 0.018757 |

Paired comparisons: {"D2_vs_D1": {"delta": 0.04248774745565953, "ci95": [0.027384734651394186, 0.05751723437066496], "reps": 2000, "seed": 20261128, "unit": "safety family, stratified by fold"}, "D2_triple_vs_B": {"delta": 0.005114534323204523, "ci95": [-0.000940558384035542, 0.011623688208255756], "reps": 2000, "seed": 20261128, "unit": "safety family, stratified by fold"}, "D2_triple_vs_D1_triple": {"delta": 0.00282472562660796, "ci95": [-0.002171160898769628, 0.0077614380813843436], "reps": 2000, "seed": 20261128, "unit": "safety family, stratified by fold"}, "D2_res_triple_vs_D1_res_triple": {"delta": 0.0031245400654921207, "ci95": [-0.0025098152360074925, 0.00860315739160546], "reps": 2000, "seed": 20261128, "unit": "safety family, stratified by fold"}}

Corruption metrics: {"D2": {"mixed": 0.7546094354175216, "blur": 0.804474302071708, "perm_mean": 0.7391941842825785}, "D1": {"mixed": 0.7117694710159782, "blur": 0.7445968034664964, "perm_mean": 0.6930134708028601}, "D2_triple": {"mixed": 0.7869205395374816, "blur": 0.8192247936498755, "perm_mean": 0.7782564625748156}, "D1_triple": {"mixed": 0.7878460282681121, "blur": 0.8100284397178104, "perm_mean": 0.7769302681352819}, "B": {"mixed": 0.7756105408085694, "blur": 0.8000336441909955, "perm_mean": 0.7686512161065434}, "D2_res_triple": {"mixed": 0.7861219851501341, "blur": 0.8204164187079023, "perm_mean": 0.7795440949393965}, "D1_res_triple": {"mixed": 0.7866433598660866, "blur": 0.8128443318305953, "perm_mean": 0.7794222186782626}}

Gate: {"robustness": true, "benefit_B": true, "benefit_slot": false, "macro": true, "class0_f1": true, "class0_recall": true, "fold_guard": true}; passed=False

Conclusion: D2 does not establish a qualifying heterogeneous improvement; retain existing reference.

## Final fits and HP6 XPU seeds (2026-12-01 / 12-03)

- Log-polar ConvNeXt-Tiny finals s42-44 (`final_lp_20261201`, `s10lp.py`) became the LP member of the final blend 10c
  = .35 HP6 + .65 (LP s42-44 + ConvNeXt-B s42-43 + ConvNeXt-L s42-44)/3: deployed strict OOF .8499, public 0.8688 (final choice).
- Log-polar ConvNeXt-L finals s42-44 (`final_lpl_20261201`, `s10lpl.py`) fed S-next-11/11b/11c/12 (public .8652/.8665/.8670/.8685);
  OOF gains (+.0023..+.0033, P .85-.88) never passed the predeclared gate, so LPL was not adopted.
- Dell was off from 2026-12-02 05:00 until the night of 2026-12-03; the HP-side combiner reproduced the 10c sha in the meantime.
- 2026-12-03: HP6 seed-bag arm on the XPU (`hp6_xpu_seeds/dell_hp6_seed.py`, seeds 45/46, ~87 s/epoch). The thermal governor
  hit 90-91 C four times and stopped the run by design after fold 1 of each seed (limit never relaxed); the partial seeds were
  not used. The HP-trained seeds 43/44 already showed the bag does not move 10c (d +.0008, P .65; see the HP log).
