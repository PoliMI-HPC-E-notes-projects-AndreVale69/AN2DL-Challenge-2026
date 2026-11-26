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
