# HP6 training diagnostics

The primary endpoint is clean weighted F1 on the existing strict development split. The four folds comprise 2,104 images from 2,097 acquisition groups. Fold 4 has 525 images and has been used repeatedly for screening. Treat it as exploratory. The public leaderboard and the 603-image outer fold played no part in selection.

## Controlled comparisons

- **Training trajectory.** Replay seed 42 on folds 1–3 with the original DINOv2-B/14 six-block recipe, warmup and cosine decay. Save four-rotation probability means on fold 4 at epochs 4, 8, 12, 16 and 20. Compare the fixed equal-weight average of the trainable parameters at epochs 12, 16 and 20 with the last epoch. Train and score a second trajectory with uniform label smoothing of 0.1 on X58. Initialization, data, permutations, rotations, optimizer and updates match. The two GPUs are different Pascal models. One run per arm leaves seed variability unresolved.
- **Data volume and objective.** Fit a new linear head to frozen DINOv2 CLS and radial features in every strict fold. Use a nested random half of training groups or all groups. Hold total exposures, steps, learning rate, initialization and evaluation fixed. For the full-data objective comparison use hard targets, 10% uniform smoothing, or 10% mass distributed by labels of the eight nearest training neighbors in view-averaged feature space. Exclude the source group from its neighbor search. Only the head is trained in these comparisons.
- **Representation change.** Interpolate the six adapted backbone blocks between their pretrained and fold-4-trained endpoints. Fit the same standardized multinomial logistic regression to identity-view normalized CLS features at strengths 0, 0.5 and 1. This controls for the classifier and tests retention of task-relevant linear separability. It cannot evaluate forgetting on unrelated pretraining tasks.
- **Complementary errors.** Fit an ImageNet ResNet-18 linear probe on four rotations per training image and average probabilities per evaluation image. Mix the resulting predictions with HP6 at a fixed 25% probe weight. Repeat the mixture with frozen DINOv2 probes. Different head procedures preclude ranking backbone quality from the standalone ResNet and DINO scores. The ensemble comparison uses the same held-out examples.
- **Confidence.** Apply temperature 2 before or after rotation averaging, with no fitting. After averaging it preserves all argmax predictions by construction. Before averaging it can change classifications. Evaluate F1, negative log likelihood (NLL), Brier score and 15-bin expected calibration error.
- **Uncertainty.** Resample acquisition groups with replacement, paired across predictions, 2,000 times (seed 42). Intervals describe these held-out groups conditional on fitted models. They exclude training-seed uncertainty and selection across experiments.

## Four-fold findings

| Intervention | Weighted F1 | Difference from comparator | Paired 95% interval |
|---|---:|---:|---:|
| Half training groups, frozen base probe | 0.6532 | −0.0307 vs full (0.6839) | [−0.0454, −0.0162] |
| Uniform smoothing, frozen base probe | 0.6919 | +0.0080 vs hard targets | [+0.0011, +0.0153] |
| Neighbor smoothing, frozen base probe | 0.6825 | −0.0014 vs hard targets | [−0.0065, +0.0037] |
| Frozen small probe, same head | 0.6242 | −0.0597 vs base | [−0.0783, −0.0428] |
| HP6 with 25% frozen base probe | 0.8144 | −0.0017 vs HP6 | [−0.0057, +0.0023] |
| HP6 with 25% frozen ResNet-18 | 0.8179 | +0.0018 vs HP6 | [−0.0025, +0.0060] |

ResNet-18 alone scored 0.5619. The mixture corrected 13 HP6 errors and introduced eight. Historical X58 Wave 6 corrected pooled analysis found 0.8244 for the original CNN mixture with HP6. The exploratory 60/20/20 HP6/original/mild mixture scored 0.8251. A different feature extractor can contribute despite lower standalone accuracy, but the available evidence favors the team's trained CNN over either new frozen probe.

HP6 made 381 strict OOF errors. Its median confidence on those errors was 0.8901 and 181 errors exceeded 90% confidence. Classes 0 and 7 accounted for 61 bidirectional confusions, and classes 6 and 7 accounted for 60. Those counts describe model errors. Verifying label ambiguity requires independent morphology judgments.

| Calibration | Weighted F1 | NLL | ECE | Brier |
|---|---:|---:|---:|---:|
| Original | 0.8161 | 0.8190 | 0.1066 | 0.2951 |
| Temperature 2 after rotation average | 0.8161 | 0.5724 | 0.0348 | 0.2717 |
| Temperature 2 before rotation average | 0.8149 | 0.5795 | 0.0453 | 0.2730 |

## Reproduction

Run from the HP foundation worktree at base commit 010bc440, with its prepared root environment and private Wave 4/5 caches. Prefix every invocation below with `uv run --locked --no-sync python`.

| Script and arguments | Output |
|---|---|
| `src/hp6_trajectory_diagnostic.py` | Original training, individual and averaged checkpoints scored on fold 4 |
| `src/hp6_trajectory_diagnostic.py --label-smoothing .1` | Smoothed training under the same protocol |
| `src/hp6_probe_diagnostic.py` | Four-fold OOF probabilities for data and objective contrasts |
| `src/hp6_representation_diagnostic.py` | Fold 4 refitted readouts on interpolated representations |
| `src/hp6_architecture_diagnostic.py` | Four-fold ImageNet ResNet-18 readout and blend |
| `src/hp6_calibration_diagnostic.py` | Confidence controls |
| `src/hp6_diagnostic_summary.py` | Paired uncertainty from saved predictions |

The architecture screen expects the official [PyTorch ResNet-18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) under `outputs/runs/hp/hp6_architecture_diagnostic/resnet18.pth` and verifies the full SHA-256. The representation screen ran on CPU with CUDA hidden. Generated arrays stay in the ignored HP outputs directory. Codex designed and ran these diagnostics.

## Fold-4 training results and decision

The original run reproduced all 525 archived epoch-20 classifications. The maximum absolute difference from the archived CSV probabilities was 0.000000197. All six probability arrays from X58 passed SHA-256 verification after transfer. The analysis notebook is executed at `src/hp_06_training_diagnostics.ipynb`.

| Checkpoint | Hard-target F1 | Smoothed F1 | Hard-target NLL | Smoothed NLL |
|---|---:|---:|---:|---:|
| 4 | 0.7233 | 0.7726 | 0.7573 | 0.6939 |
| 8 | 0.7975 | 0.7941 | 0.6813 | 0.6527 |
| 12 | 0.7658 | 0.7810 | 0.8367 | 0.6695 |
| 16 | 0.8312 | 0.8070 | 0.6173 | 0.5967 |
| 20 | 0.8339 | 0.8145 | 0.6293 | 0.5833 |
| Average weights at 12, 16 and 20 | 0.8250 | 0.8141 | 0.6592 | 0.5906 |

The original objective achieved its highest measured F1 at epoch 20. From 16 to 20 the model corrected six classifications and lost five, mean confidence rose from 0.9087 to 0.9154, and errors above 90% confidence rose from 31 to 36. The paired F1 difference for epoch 16 minus 20 was −0.0027 [−0.0150, +0.0093]. The 16-epoch checkpoint is the strongest measured option for saving training updates. It truncates the existing 20-epoch schedule. A rescaled 16-epoch cosine schedule would be a different experiment.

Averaging weights cost 0.0089 F1 [−0.0246, +0.0073] relative to the final model. Averaging the three probability vectors scored 0.8275, a difference of −0.0064 [−0.0204, +0.0081]. Fixed 10% label smoothing improved early learning and terminal NLL but changed epoch-20 F1 by −0.0194 [−0.0452, +0.0045]. These comparisons give no F1-based reason to replace the current objective or checkpoint. A schedule that starts smoothed and returns to hard targets is motivated by the epoch-4 gain of +0.0494 and its subsequent reversal. Its performance remains unknown.

On the same fold, the refitted identity-view readout scored 0.6379, 0.7984 and 0.8216 at adaptation strengths 0, 0.5 and 1. Full adaptation gained 0.1837 [0.1429, 0.2255] over pretraining. It rescued 116 classifications and lost 22. This supports useful specialization while leaving room for complementary cues. The earlier strict HP4 control scored 0.7896 across all folds. The earlier HP8 fold-4 screen gained only 0.0011 over HP6.

For competition F1, retain the hard-target epoch-20 baseline. The strongest evidence of a constraint comes from the independent-group learning curve, conditional on frozen features. The archive does not identify the proportion of HP6 errors attributable to limited data. Independent annotator disagreement, a multi-seed HP6 learning curve, and confirmation of checkpoint effects on additional folds would distinguish remaining explanations. The measured X58 ensemble is the better-supported route to higher strict F1 with the existing models.
