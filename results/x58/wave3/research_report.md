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
