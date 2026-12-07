# Wave 9 — ResGC4 fresh-seed confirmation

Strict development only. No external data, no test-driven tuning, no fold-0 evaluation, no final fit, no competition inference or upload. No Git write.

Updated UTC: 2026-11-28T18:51:12.341858+00:00
Execution state: **finished**

## Design and historical context
Wave 8 D (ResGC4/N2) was not promoted: all original fold-4 screens failed; later H_D evidence was a post-screen hypothesis on folds 1–3. The new seeds are independent initialisations, not independent validation data. The exact Wave 8 trainer, architecture, normalisers, corruption rendering and benchmark implementations are preserved.
A: Shared C4/N0, 584170 parameters; C: ResGC4/N0, D: ResGC4/N2, E: ResGC4/N2 with max pooling instead of anti-aliased pooling, each 602074 parameters.
The primary fixed blend is 0.5 HP6 + 0.5 candidate. Fresh 42/44 probability mean is primary; historical seed 43 and three-seed mean are secondary. Both matched fresh A sets are required for readiness.
Historical A43 fold4 had an earlier w8_common.py hash, so it is excluded from exact-source matched seed43 comparisons. Its original reported screen result remains historical evidence.

## Execution
Completed fresh fold benchmarks: 16; completed fold sets: ['D42', 'D44', 'A42', 'A44'].
GPU allocation consumed (fit/benchmark subprocess wall seconds including validation): 32246.2 of 36000.
Active: None. Skipped: [{'set': 'C42', 'reason': 'complete fold set exceeds conservative remaining GPU or wall budget', 'estimated_seconds': 9116.0}, {'set': 'C44', 'reason': 'higher-priority set could not be completed'}, {'set': 'E42', 'reason': 'higher-priority set could not be completed'}]. Errors: [].

Input audit: PASS, 2104 strict rows, 2097 families. Replayed archived HP6+Shared C4 = 0.824356910. Historical exact-source verified runs: 11.

Equivariance qualification (FP64 feature/output, FP32 and GPU invariance, checkpoint round trip, finite gradients): see qualification/equivariance.json. The ordinary-max control retains C4 equivariance.

## Complete OOF sets (all four folds only)
| Model | Clean F1 | Macro | Class-0 F1 | Class-0 recall | Blur σ0.7 | Sky blur | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| archived | 0.731748 | 0.707276 | 0.240838 | 0.172932 | — | — | 0.056251 |
| HP6 | 0.816131 | 0.803430 | 0.427984 | 0.390977 | — | — | 0.106566 |
| HP6+archived | 0.824357 | 0.808180 | 0.438596 | 0.375940 | — | — | 0.053584 |
| C43 | 0.764209 | 0.744380 | 0.275510 | 0.203008 | 0.661147 | 0.664382 | 0.072449 |
| D43 | 0.760441 | 0.733909 | 0.265957 | 0.187970 | 0.723546 | 0.745865 | 0.065153 |
| A42 | 0.736260 | 0.707317 | 0.223350 | 0.165414 | 0.605966 | 0.629760 | 0.053928 |
| A44 | 0.733412 | 0.711116 | 0.254902 | 0.195489 | 0.651801 | 0.660964 | 0.048179 |
| A_fresh_mean | 0.743036 | 0.719934 | 0.277228 | 0.210526 | 0.652482 | 0.654445 | 0.064353 |
| D42 | 0.756106 | 0.734503 | 0.229508 | 0.157895 | 0.710422 | 0.743003 | 0.063481 |
| D44 | 0.762643 | 0.739226 | 0.264550 | 0.187970 | 0.710777 | 0.733643 | 0.061714 |
| D_fresh_mean | 0.767764 | 0.745988 | 0.247312 | 0.172932 | 0.722696 | 0.751115 | 0.078629 |
| D_three_seed_mean | 0.774490 | 0.747788 | 0.258427 | 0.172932 | 0.740865 | 0.763555 | 0.088823 |
| HP6+C43 | 0.828280 | 0.814991 | 0.424779 | 0.360902 | — | — | 0.048794 |
| HP6+D43 | 0.828397 | 0.816154 | 0.438596 | 0.375940 | — | — | 0.044237 |
| HP6+A42 | 0.821431 | 0.806306 | 0.415929 | 0.353383 | — | — | 0.046955 |
| HP6+A44 | 0.821697 | 0.809096 | 0.421053 | 0.360902 | — | — | 0.045503 |
| HP6+A_fresh_mean | 0.822216 | 0.808806 | 0.419214 | 0.360902 | — | — | 0.047061 |
| HP6+D42 | 0.827076 | 0.813390 | 0.439462 | 0.368421 | — | — | 0.044608 |
| HP6+D44 | 0.825409 | 0.809742 | 0.449339 | 0.383459 | — | — | 0.038295 |
| HP6+D_fresh_mean | 0.828344 | 0.814873 | 0.442478 | 0.375940 | — | — | 0.044779 |
| HP6+D_three_seed_mean | 0.830205 | 0.816396 | 0.440529 | 0.375940 | — | — | 0.045972 |

## Fold-specific clean results (including the historical screen fold)
| Model | F1 fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 4 class-0 F1 | Fold 4 recall | Fold 4 ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| archived | 0.718828 | 0.730033 | 0.735943 | 0.739037 | 0.313725 | 0.228571 | 0.060948 |
| HP6 | 0.785452 | 0.813631 | 0.829924 | 0.833884 | 0.406780 | 0.342857 | 0.079081 |
| HP6+archived | 0.802772 | 0.818957 | 0.830352 | 0.842643 | 0.407407 | 0.314286 | 0.074257 |
| C43 | 0.768095 | 0.754806 | 0.785178 | 0.745805 | 0.264151 | 0.200000 | 0.083834 |
| D43 | 0.766525 | 0.761042 | 0.760832 | 0.751250 | 0.255319 | 0.171429 | 0.100326 |
| A42 | 0.717093 | 0.742718 | 0.745333 | 0.737342 | 0.274510 | 0.200000 | 0.081642 |
| A44 | 0.732067 | 0.729444 | 0.738129 | 0.731422 | 0.222222 | 0.142857 | 0.062640 |
| A_fresh_mean | 0.733314 | 0.740373 | 0.752681 | 0.744233 | 0.297872 | 0.200000 | 0.077700 |
| D42 | 0.758379 | 0.742497 | 0.764004 | 0.758671 | 0.177778 | 0.114286 | 0.079407 |
| D44 | 0.748120 | 0.764930 | 0.770451 | 0.766664 | 0.222222 | 0.142857 | 0.087538 |
| D_fresh_mean | 0.754241 | 0.756636 | 0.777860 | 0.782101 | 0.260870 | 0.171429 | 0.108824 |
| D_three_seed_mean | 0.775175 | 0.771662 | 0.778850 | 0.770946 | 0.186047 | 0.114286 | 0.109639 |
| HP6+C43 | 0.807499 | 0.815401 | 0.847007 | 0.841191 | 0.400000 | 0.314286 | 0.080686 |
| HP6+D43 | 0.806228 | 0.812860 | 0.841223 | 0.851681 | 0.428571 | 0.342857 | 0.086406 |
| HP6+A42 | 0.806614 | 0.802122 | 0.830171 | 0.844626 | 0.407407 | 0.314286 | 0.083729 |
| HP6+A44 | 0.801161 | 0.803782 | 0.841970 | 0.837633 | 0.400000 | 0.314286 | 0.078103 |
| HP6+A_fresh_mean | 0.804936 | 0.808339 | 0.834274 | 0.839336 | 0.400000 | 0.314286 | 0.077200 |
| HP6+D42 | 0.810144 | 0.812699 | 0.841299 | 0.842638 | 0.407407 | 0.314286 | 0.068749 |
| HP6+D44 | 0.801137 | 0.816342 | 0.831362 | 0.851168 | 0.436364 | 0.342857 | 0.073858 |
| HP6+D_fresh_mean | 0.806574 | 0.822398 | 0.839653 | 0.842856 | 0.407407 | 0.314286 | 0.070289 |
| HP6+D_three_seed_mean | 0.808235 | 0.820103 | 0.841785 | 0.849261 | 0.436364 | 0.342857 | 0.092281 |

## Matched contrasts and paired 95% family-bootstrap intervals
These intervals condition on fitted models. They do not quantify training-seed or model-selection uncertainty. The folds 1–3 subset is reported separately, not as new independent data.
| Contrast (candidate minus control) | Clean delta [CI] | Folds 1–3 delta [CI] | Blur delta [CI] | Sky blur delta [CI] |
|---|---|---|---|---|
| HP6+archived__vs__HP6+C43 | +0.00392 [-0.00233, +0.01013] | +0.00588 [-0.00101, +0.01350] | — | — |
| HP6__vs__HP6+C43 | +0.01215 [+0.00410, +0.02086] | +0.01373 [+0.00390, +0.02452] | — | — |
| HP6+archived__vs__HP6+D43 | +0.00404 [-0.00261, +0.01122] | +0.00253 [-0.00573, +0.01079] | — | — |
| HP6__vs__HP6+D43 | +0.01227 [+0.00433, +0.02109] | +0.01038 [+0.00054, +0.02091] | — | — |
| HP6+archived__vs__HP6+A42 | -0.00293 [-0.00877, +0.00316] | -0.00456 [-0.01214, +0.00306] | — | — |
| HP6__vs__HP6+A42 | +0.00530 [-0.00278, +0.01414] | +0.00329 [-0.00648, +0.01364] | — | — |
| HP6+archived__vs__HP6+A44 | -0.00266 [-0.00895, +0.00356] | -0.00170 [-0.00941, +0.00591] | — | — |
| HP6__vs__HP6+A44 | +0.00557 [-0.00202, +0.01374] | +0.00614 [-0.00304, +0.01553] | — | — |
| HP6+archived__vs__HP6+A_fresh_mean | -0.00214 [-0.00729, +0.00310] | -0.00166 [-0.00833, +0.00466] | — | — |
| HP6__vs__HP6+A_fresh_mean | +0.00609 [-0.00170, +0.01442] | +0.00619 [-0.00208, +0.01577] | — | — |
| HP6+archived__vs__HP6+D42 | +0.00272 [-0.00388, +0.00941] | +0.00380 [-0.00446, +0.01189] | — | — |
| HP6__vs__HP6+D42 | +0.01095 [+0.00290, +0.01965] | +0.01165 [+0.00178, +0.02143] | — | — |
| HP6+archived__vs__HP6+D44 | +0.00105 [-0.00487, +0.00728] | -0.00120 [-0.00843, +0.00593] | — | — |
| HP6__vs__HP6+D44 | +0.00928 [+0.00123, +0.01761] | +0.00665 [-0.00321, +0.01662] | — | — |
| HP6+archived__vs__HP6+D_fresh_mean | +0.00399 [-0.00198, +0.01032] | +0.00537 [-0.00148, +0.01222] | — | — |
| HP6__vs__HP6+D_fresh_mean | +0.01221 [+0.00463, +0.02046] | +0.01321 [+0.00386, +0.02295] | — | — |
| HP6+archived__vs__HP6+D_three_seed_mean | +0.00585 [-0.00014, +0.01228] | +0.00579 [-0.00139, +0.01312] | — | — |
| HP6__vs__HP6+D_three_seed_mean | +0.01407 [+0.00627, +0.02272] | +0.01364 [+0.00397, +0.02416] | — | — |
| A42__vs__D42 | +0.01985 [+0.00441, +0.03493] | +0.01932 [+0.00174, +0.03679] | +0.10446 [+0.08565, +0.12320] | +0.11324 [+0.09421, +0.13239] |
| HP6+A42__vs__HP6+D42 | +0.00564 [-0.00096, +0.01199] | +0.00836 [+0.00024, +0.01640] | — | — |
| A44__vs__D44 | +0.02923 [+0.01331, +0.04468] | +0.02754 [+0.00989, +0.04524] | +0.05898 [+0.04002, +0.07805] | +0.07268 [+0.05413, +0.09148] |
| HP6+A44__vs__HP6+D44 | +0.00371 [-0.00336, +0.01083] | +0.00051 [-0.00745, +0.00858] | — | — |
| A_fresh_mean__vs__D_fresh_mean | +0.02473 [+0.01028, +0.03935] | +0.02054 [+0.00430, +0.03741] | +0.07021 [+0.05291, +0.08676] | +0.09667 [+0.07894, +0.11407] |
| HP6+A_fresh_mean__vs__HP6+D_fresh_mean | +0.00613 [+0.00029, +0.01208] | +0.00702 [-0.00011, +0.01417] | — | — |
| C43__vs__D43 | -0.00377 [-0.01742, +0.00983] | -0.00690 [-0.02244, +0.00869] | +0.06240 [+0.04440, +0.08160] | +0.08148 [+0.06221, +0.10161] |
| HP6+C43__vs__HP6+D43 | +0.00012 [-0.00588, +0.00649] | -0.00335 [-0.01044, +0.00386] | — | — |

## Between-seed variability
Two fresh initialisations are insufficient for a precise population variance estimate. Reported sample SDs are descriptive.
- A: clean values [0.7362604467152758, 0.733411858786001], SD 0.002014; HP6 blend values [0.8214313252682538, 0.8216969987878205], SD 0.000188.
- D: clean values [0.7561055835527367, 0.762643282261188], SD 0.004623; HP6 blend values [0.8270758963205855, 0.8254093676670287], SD 0.001178.

## Frozen practical gates (not statistical equivalence)

### D: FAIL
{
  "status": "fail",
  "ready_for_authorisation": false,
  "clean_comparator_supported": false,
  "checks": {
    "42": {
      "clean": true,
      "macro": true,
      "class0_f1": true,
      "class0_recall": true,
      "other_classes": true,
      "nll": true,
      "ece": true,
      "brier": true,
      "blur": true,
      "skyblur": true,
      "matched_blend_macro": true,
      "matched_blend_class0_f1": true,
      "matched_blend_class0_recall": true,
      "archived_blend_macro": true,
      "archived_blend_class0_f1": true,
      "archived_blend_class0_recall": true,
      "fold4_class0_f1": false,
      "fold4_class0_recall": false,
      "fold4_ece": true,
      "fold_blend": true,
      "matched_gain": true,
      "archived_gain": true
    },
    "44": {
      "clean": true,
      "macro": true,
      "class0_f1": true,
      "class0_recall": true,
      "other_classes": true,
      "nll": true,
      "ece": true,
      "brier": true,
      "blur": true,
      "skyblur": true,
      "matched_blend_macro": true,
      "matched_blend_class0_f1": true,
      "matched_blend_class0_recall": true,
      "archived_blend_macro": true,
      "archived_blend_class0_f1": true,
      "archived_blend_class0_recall": true,
      "fold4_class0_f1": true,
      "fold4_class0_recall": true,
      "fold4_ece": true,
      "fold_blend": false,
      "matched_gain": true,
      "archived_gain": true
    },
    "_fresh_mean": {
      "clean": true,
      "macro": true,
      "class0_f1": true,
      "class0_recall": true,
      "other_classes": true,
      "nll": true,
      "ece": true,
      "brier": true,
      "blur": true,
      "skyblur": true,
      "matched_blend_macro": true,
      "matched_blend_class0_f1": true,
      "matched_blend_class0_recall": true,
      "archived_blend_macro": true,
      "archived_blend_class0_f1": true,
      "archived_blend_class0_recall": true,
      "fold4_class0_f1": true,
      "fold4_class0_recall": true,
      "fold4_ece": true,
      "fold_blend": true,
      "matched_gain": true,
      "archived_gain": true
    },
    "mean_effect": {
      "vs_matched": true,
      "vs_archived": false
    }
  },
  "effects": {
    "42": {
      "vs_matched": 0.005644571052331737,
      "vs_archived": 0.0027189860723993986
    },
    "44": {
      "vs_matched": 0.0037123688792081166,
      "vs_archived": 0.0010524574188425229
    },
    "_fresh_mean": {
      "vs_matched": 0.006127384707312444,
      "vs_archived": 0.003986775746182891
    }
  },
  "mean_seed_effects": {
    "vs_matched": 0.004678469965769927,
    "vs_archived": 0.0018857217456209607
  },
  "failed": [
    "42:fold4_class0_f1",
    "42:fold4_class0_recall",
    "44:fold_blend",
    "mean_effect:vs_archived"
  ]
}

### C: INCOMPLETE
{
  "status": "incomplete",
  "missing": [
    "C42",
    "C44",
    "C_fresh_mean"
  ],
  "ready_for_authorisation": false
}

## Readiness decision
D is NOT ready for separate final-fit authorisation under the frozen protocol.
C has not passed complete fresh-seed clean comparator gates; retain its verified historical evidence without claiming fresh confirmation.
The anti-aliasing contrast is descriptive and requires a complete E42 set matched to D42. No width, depth or augmentation search is run.

## Artifacts and reproduction
Protocol, code, audit, equivariance qualification, per-run config/membership/history/checkpoint/snapshot, corruption probabilities, OOF probabilities, results.json, metrics/trajectories.json and SHA256SUMS. Reused cache files are excluded from transfer; the audit records their verified hashes. See reproduce.md.
