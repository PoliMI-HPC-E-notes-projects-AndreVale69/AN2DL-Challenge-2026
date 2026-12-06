# Dell Wave 9 — overnight robustness report

## Executive summary and execution
Elapsed controller time: 2.347 h. Completed training runs: 27. Queue counts: {'complete': 28, 'failed': 0, 'skipped': 9, 'running': 0}. Training seconds (sum): 5025.5. No final competition training, test reads, inference canonicalizer, submission, or leaderboard selection.

## Research context and data
Opus found strong synthetic permutation benefits on historical D4-training controls, but no proven clean improvement; broad tone/blur and continuous rotation were not promoted. Astra's verified 2104 eligible sources / 2097 safety groups, 278 embargoed historical development rows, no new verified labels. The strict manifest, source ledger and evidence hashes are under manifests/ and protocols/. The historical original independent Dell used identity input training, frozen prefix, last-stage BF16 AdamW and fixed12 epochs, D4 inference; this programme uses that recipe (new deterministic per-epoch shuffling, matched across arms), not the Opus random-D4 training control. Raw image transforms precede frozen-prefix extraction. Only strict rows enter the new caches; original clean D4 bank reused by verified ID mapping. Corrupted C4 benchmarks and clean D4 are different view policies; identity C4 is the corresponding benchmark reference. Five permutation mean and pooled F1 are separate statistics.

## Qualification and programme
XPU qualification and cache replay records are in qualification.json and cache/*/metadata.json. Fixed protocol: configs/protocol.json. Registry and decision_log.jsonl record all executions and gates. Minority recall guard conditions on supported lower-than-median support classes; rare classes still reported individually. No broad architecture search. Consistency if executed uses JS plus two-view CE versus equal-exposure two-view CE control; compared with primary single-view policy as well. Extra views imply extra computation. Balanced scheduling if executed has six permuted exposures per source and twelve total epochs. Failed attempts remain logged; resumed checkpoint restores optimizer, epoch and RNG.

## Measured training results
```
                  run      arm  seed  fold    clean    macro    mixed  perm_mean  perm_pooled     blur      nll      ece    brier    seconds  peak_xpu_mib  updates  exposure
balanced_fold4_seed42 balanced    42     4 0.733527 0.710585 0.715907   0.703593     0.703706 0.615315 0.790457 0.062579 0.379085 178.065714    501.585449     1188     18948
      js_fold4_seed42       js    42     4 0.720249 0.698391 0.700869   0.709003     0.709021 0.591222 0.824283 0.080732 0.386815 277.766817    769.094727     1188     37896
multi_ce_fold4_seed42 multi_ce    42     4 0.721056 0.706360 0.697801   0.702715     0.702592 0.585357 0.830931 0.083649 0.388034 288.881288    769.100586     1188     37896
    none_fold1_seed42     none    42     1 0.688628 0.666108 0.604814   0.575594     0.577958 0.609307 1.161301 0.140537 0.462162 183.954067    501.585449     1200     19068
    none_fold1_seed43     none    43     1 0.678412 0.651191 0.588805   0.565895     0.569298 0.592852 1.175543 0.144938 0.467933 176.283771    501.585449     1200     19068
    none_fold1_seed44     none    44     1 0.677253 0.660631 0.621221   0.564832     0.567424 0.608903 1.158376 0.141725 0.473308 181.489684    501.585449     1200     19068
    none_fold2_seed42     none    42     2 0.707289 0.707635 0.615710   0.584712     0.588001 0.530567 1.048382 0.124839 0.421219 177.036161    501.585449     1188     18876
    none_fold2_seed43     none    43     2 0.708012 0.704538 0.624805   0.571000     0.572869 0.529621 1.070263 0.127083 0.421769 173.838787    501.585449     1188     18876
    none_fold2_seed44     none    44     2 0.718050 0.717604 0.636712   0.578651     0.580921 0.550293 1.010248 0.099980 0.405735 175.126320    501.585449     1188     18876
    none_fold3_seed42     none    42     3 0.700237 0.659392 0.634096   0.588513     0.593715 0.570379 1.040028 0.124905 0.415502 178.595638    501.585449     1188     18852
    none_fold3_seed43     none    43     3 0.722260 0.696674 0.615470   0.572902     0.577498 0.553656 1.005492 0.106839 0.401586 175.660741    501.585449     1188     18852
    none_fold3_seed44     none    44     3 0.718165 0.688115 0.616149   0.595223     0.599013 0.569489 1.064030 0.110775 0.414167 172.572429    501.585449     1188     18852
    none_fold4_seed42     none    42     4 0.704891 0.688437 0.606939   0.564312     0.566228 0.564933 0.985152 0.107576 0.418456 179.947560    501.585449     1188     18948
    none_fold4_seed43     none    43     4 0.700654 0.676745 0.600921   0.552276     0.554337 0.614376 1.025515 0.116046 0.432823 183.739955    501.585449     1188     18948
    none_fold4_seed44     none    44     4 0.711928 0.689746 0.599136   0.555953     0.557727 0.553722 0.996946 0.107853 0.419978 177.314594    501.585449     1188     18948
    perm_fold1_seed42     perm    42     1 0.705313 0.679305 0.682187   0.694268     0.694762 0.596253 0.927818 0.093702 0.420904 183.733825    501.585449     1200     19068
    perm_fold1_seed43     perm    43     1 0.728432 0.708172 0.689448   0.691585     0.691956 0.613386 0.907186 0.071735 0.411403 175.798444    501.585449     1200     19068
    perm_fold1_seed44     perm    44     1 0.702077 0.684270 0.658112   0.674799     0.675162 0.590925 0.973964 0.100921 0.437116 178.948187    501.585449     1200     19068
    perm_fold2_seed42     perm    42     2 0.744022 0.742518 0.704620   0.711860     0.712168 0.580214 0.869778 0.072433 0.376954 176.582596    501.585449     1188     18876
    perm_fold2_seed43     perm    43     2 0.708776 0.707949 0.698023   0.703478     0.703520 0.545931 0.871507 0.077768 0.385067 173.888580    501.585449     1188     18876
    perm_fold2_seed44     perm    44     2 0.743230 0.735774 0.703083   0.723942     0.724385 0.571565 0.828394 0.061951 0.369398 174.216890    501.585449     1188     18876
    perm_fold3_seed42     perm    42     3 0.731006 0.710163 0.686385   0.714452     0.714830 0.598353 0.802386 0.087387 0.378111 184.635379    501.585449     1188     18852
    perm_fold3_seed43     perm    43     3 0.725651 0.701468 0.698444   0.725320     0.725468 0.581195 0.761838 0.090937 0.371533 177.163252    501.585449     1188     18852
    perm_fold3_seed44     perm    44     3 0.727258 0.698039 0.693739   0.716431     0.716862 0.607848 0.820139 0.093252 0.384890 168.193909    501.585449     1188     18852
    perm_fold4_seed42     perm    42     4 0.732021 0.714472 0.724084   0.727195     0.727513 0.600376 0.770764 0.069701 0.368192 186.721663    501.585449     1188     18948
    perm_fold4_seed43     perm    43     4 0.715602 0.682792 0.692546   0.702480     0.702661 0.596359 0.825764 0.082174 0.387691 184.514677    501.585449     1188     18948
    perm_fold4_seed44     perm    44     4 0.725255 0.703967 0.686407   0.693151     0.693185 0.591541 0.775132 0.073135 0.370141 180.876092    501.585449     1188     18948
```

## Statistical comparisons and decisions
```json
[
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
]
```
Intervals are nominal and conditional on fitted checkpoints, reuse of development and screening. A CI including zero is not proof of equivalence. Negative results and minority recall/confusions preserved per condition in runs/*/metrics.json. Do not extrapolate to public leaderboard.

## Heterogeneous integration
```json
{
  "hp": {},
  "x58": {
    "4": {
      "bundle": "received_wave4_screening_20261126",
      "config_sha256": "8b1c15d15d79e9adacc1d6f713d2827c0e224c1ffdb9d30877b167e35ed096b8",
      "checkpoint_sha256": "3f2a8c2448598afe9214dfe98b40acc6ada6085c21cf3983c2947256c1ef89cf",
      "probabilities_sha256": "9dc31ffebc2c845d0dbdfabda384513a78c4291f02cb5069627e6aba381a06b8"
    },
    "1": {
      "bundle": "received_wave4_final_20261126",
      "config_sha256": "5409a0b5193ad5d804d23b50cd669ba051637b875b4e56d3874e829da764d273",
      "checkpoint_sha256": "159274ca0a5cec265f0cf7463ee5694efbc415a046feb5c3cc7995d8a007590f",
      "probabilities_sha256": "979599fda9872ea9f0f99fd22c11e2b11a909af2ea7ddf69eb961e405e0ab2b8"
    },
    "3": {
      "bundle": "received_wave4_final_20261126",
      "config_sha256": "8bec223512d00ed43fbbde06fd42f452400694e791ceee2ca506d11f06129b20",
      "checkpoint_sha256": "f308cde3f886204214c1e786e65f57c278929aec08273ce29d2b97ee35493bdb",
      "probabilities_sha256": "bd8e0dbf4dc1b9fd5fd854c9af5920dd578c510425bd8a18e296f96d43bdac9e"
    },
    "2": {
      "bundle": "received_wave4_final_20261126",
      "config_sha256": "9bd89be53c6cd94d0bb9af376236960f7d274f7466ff1caf1f83607c511538fc",
      "checkpoint_sha256": "ad0003a121cc2be4701eac8b8f8c5424da7f9fcff1aa2389b558cae97ca6e851",
      "probabilities_sha256": "2afe142710e7756528dd014ae65c6aef1ea3d06ce551efec093a83bb711fe85c"
    }
  }
}
```
Limitations: ['complete compatible HP/X58 OOF unavailable; do not claim pooled ensemble', 'corrupted ensembles deferred unless same corruption and view semantics are supplied by each member; never combine clean and corrupted predictions']. Fixed recipes only, exact strict memberships and verified completed transfers. No mixing incompatible historical OOF or different corruption conditions. See metrics/integration.json for eligible fold diagnostics.

## Seed robustness, conditional experiments and compute
Seed-specific predictions and measurements are in the aggregate and comparison records. No experiment is implied complete merely because it was queued. Unexecuted stages are documented in registry/decisions. Per-run elapsed, memory, optimizer updates, source and view exposure recorded. Cache FP32 bytes, replay and runtime in metadata. No upgrades or CPU fallback.

## Independent review
AI review is optional; see reviews/ for any invocation and result. Primary deterministic checks are mandatory. Codex CLI availability alone is not proof of model identity or quota.

## Recommendation and next steps
Propose strict identity EfficientNet with p=.5 uniform nonidentity RGB permutations for team review. The strict development protocol is not a final-data authorization. Additional HP/X58 compatible strict predictions and corruption matrices are required for complete ensemble validation. No test-dependent fitted preprocessing. Final training/inference requires separate team authorization. The historical .8282 public result is not a selection signal.

## Reproduction and delivery
Run only inside the existing Dell research worktree with locked environment and recorded direct dependencies, source hashes and strict manifests. See reproduce.md. All checkpoints, IDs, predictions and generated caches stay off Git. Existing artifact integrity: 173 checked, 0 mismatches. No self-contained academic training notebook is claimed; controller source and logs document actual training.
