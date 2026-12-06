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
