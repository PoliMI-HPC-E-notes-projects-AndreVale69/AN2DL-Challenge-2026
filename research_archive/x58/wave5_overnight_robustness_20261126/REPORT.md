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
<PROJECT_ROOT>/outputs/runs/x58/wave5_overnight_robustness_20261126
Full per-condition metrics, probability CSVs, training membership, checkpoint hashes and provenance under runs/ and metrics/. Exact protocol in configs/protocol.json; source hashes in transfer manifests. Model assistance GPT-6.2; actual independent CLI reviewer identity recorded only if available.
