# AN2DL galaxy morphology — consolidated research record (Wave 4)

This is a team-facing research summary, not an assertion that all experiments succeeded. Primary evidence is original src/RESEARCH_LOG.md, src/RESEARCH_LOG_DELL.md, received HP source and reports, X58 fixed-schedule fold4 metadata, and saved run outputs. Development OOF means each image's classifier was trained on the other folds; selected architectures/weights remain exploratory. Do not compare historical outer, fold4-only and full OOF scores as if identical.

## 1. Dataset investigation
4,328 labeled training images, 14,736 competition test images. Duplicate-aware stratified group split locks fold0; development clean 2,382 images/2,370 groups. Historical clean outer 603, total conservative clean 2,985. A near-duplicate group must never span training/evaluation.

## 2. Alien corruption
Original template matching found 332 overlay-corrupted images. Estimated overlay opacity ~.998; strong masks often cover central galaxy. Exclude rather than reconstruct invisible features. Calibration and manual review done on development; previous decisions preserved, no new outer review.

## 3. Blank images
One confirmed blank, train_03848, excluded. A missing galaxy contains no useful morphology information.

## 4. Grey corruption and suspected label swaps
996 grey train images; gain ~2, added noise/clipping; strongly supported class swaps 2↔3 and 5↔6. Original near-duplicate audit 1,857 images in 751 groups, 731 conflicting groups. 721 development hypotheses passed direct geometric/photometric pair verification (Wave2); not ground truth. No permanent relabeling.

## 5. Conservative data selection
Exclude grey, blank and non-clean overlay decisions. Development 2,382/3,462 retained, class3 only 49.3% vs class7 93.2%; filtering changes class composition. Original all-clean 2,985 remains proposed final training selection. Keep groups disjoint. Alternative label corrections not default.

## 6. Classical ML
Original logistic/RF/SVM/HGB on interpretable morphology, HGB historical clean outer ~.620, public .5741. Independent 36-feature logistic OOF .591262; useful complementary errors, not strong standalone. Standardization fitted only on training folds.

## 7. CNN baselines
Original 580k-parameter custom CNN historical three-seed outer ensemble .7454, public .6661 (historical, not tuning feedback). X58 fixed-epoch Shared C4 584,170 params fold4 .737076; ordinary already uses four internal shared views. Full rotating confirmation pending.

## 8. Modern CNN transfer learning
General-purpose ImageNet ConvNeXt-T and EfficientNetV2-S frozen features. Wave1 fold4 EfficientNet hybrid .6645, ConvNeXt .6338 under that protocol. Wave2 matched fixed-12-epoch final stage adaptation gives pooled image .687353, hybrid .697855; frozen controls .604787/.631571. Adaptation supported; morphology after adaptation uncertain. No new expensive CNN architecture training in Wave4.

## 9. Foundation model transfer
HP DINOv2 B/14 (general-purpose Apache-2.0) frozen radial .6627, rotation-aware frozen C4 .714236; adapted last block CLS fixed epoch20 C4 .772774/.758408. Earlier .777542 selected evaluation-best checkpoints, selection-biased. Last epoch per-view logits/IDs/checkpoint hashes verified. D4 .771977 macro .759280; extra reflection views not obviously useful for HP.

## 10. Morphology-aware fusion
36 descriptors: brightness/shape/concentration/asymmetry/colour/Fourier/pitch; useful with frozen embeddings, uncertain incremental gain after adaptation. D4 audit on 40 training images: most features numerically stable, minor-width largest deviation .073 training SD p95, canonical original descriptors justified only for geometry. No cached inconsistent photometric features in correction experiments.

## 11. Rotation inference
Dell image single .687353 → C4 .711805 → D4 .714297; D4 gain +.026944 CI [.014076,.038593]. Hybrid single .697855 → D4 .713981. Rotation training/regularization fold4 did not meet promotion gates. Three Dell D4 seeds .714297/.714608/.713224, ensemble .718537, SD .000726. Rotation averaging also improves NLL and ECE.

## 12. Explicit invariance
C4 uses exact 90-degree transforms, D4 adds reflections; complete probability orbit averaging invariant to view permutation. Shared C4 CNN applies the same weights to rotated inputs and aggregates representations; internal invariance is different from additional external TTA. No claim arbitrary-angle invariance or equivalence to every possible image transform.

## 13. Group-equivariant CNNs
X58 is exploring group-aware models independently. Shared C4 fixed epoch80 fold4 metadata verified, ordinary .737076. Equivariant architecture results and complete OOF not yet transferred; do not invent numbers or claim that learned feature maps are group-equivariant without testing.

## 14. Fine-tuning/domain adaptation
EfficientNet final stage and HP last transformer block. Freeze rest of backbone; train fixed schedule. Frozen prefix cache only valid for exact actual transformed input and matching frozen weights. Strong HP last-block model is reference. No further Dell capacity expansion justified.

## 15. Corruption-aware training
Wave3 group-balanced clean control .698411 clean/.616780 real-grey diagnostic/.604959 synthetic on fold4. All corrected .691227/.755923/.577786. Half and synthetic arms also do not improve clean and synthetic jointly. All-corrected real-grey +.13914 CI [.05722,.23367], diagnostic hypotheses only; possible specialist later, not approved general training policy.

## 16. Statistical evaluation
Weighted F1 primary, macro F1 secondary; per-class metrics, calibration, confusion, group bootstrap saved. Fixed final epochs avoid checkpoint-selection optimism. Paired bootstrap conditional on fitted models, no multiplicity adjustment. Historical outer fold reused before, not pristine. No new outer access. Class0 HP F1 .3305, class7 .6311, classes8/9 >.91. Selection bias/photometry/overconfidence/sampling may explain historical outer-public gap, no causal attribution.

## 17. Ensemble complementarity
Wave3 frozen HP + Dell three-seed + physical .750253. Wave4 adapted HP alone .772774; HP70/Dell30 .780907 (+.008134, CI [-.000328,.016741]); HP80/Dell10/physical10 .778847 (+.006073, CI [.000555,.011922]). Best fold4 HP+X58+Dell equal .807819 vs HP .782412, not complete OOF. Best asymmetric HP/Dell rescues 62 and harms 41 HP decisions. HP70/Dell30 NLL .6711 vs HP .7273, ECE .0301 vs .0563; third physical branch ECE .0140. Fixed candidate grid exploratory, no fitted weights.

## 18. Final selection and reproducibility
Candidate draft HP-only fallback, 70/30 Dell and 80/10/10 physical challenger; pending new HP and X58. Team freezes approval before one consolidated outer assessment; no further tuning. Final train all approved clean rows only after authorization. Native inference parallel and private probability transfer; central validator exact IDs, class order, argmax. Code and readiness commands in submission_readiness.md, draft not authorized.

## 19. Negative results and limitations
Frozen convolutional features inferior to adaptation, stronger regularization/rotation training did not improve D4 over baseline convincingly, corrected grey harms or fails clean robustness gate, geometric pooling not beneficial, equal adapted HP mixtures often weaker, additional seeds small uncertain improvement. X58 fold4 only, HP new native adapter not run, final training not executed, no new outer/test predictions. Historical public score gap is not proof of any single explanation. Team should review and understand every source change, explain convolution vs transformer features, fixed schedules, D4 aggregation, training-only transformations and error complementarity before report/submission.
