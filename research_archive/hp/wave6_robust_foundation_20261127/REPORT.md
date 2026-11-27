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
