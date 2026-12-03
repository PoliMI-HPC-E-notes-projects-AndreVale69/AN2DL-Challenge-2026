# Architecture contract

All scratch group representations; see src/w10_models.py and frozen architecture_addendum.json. C4/D4 exact lattice actions; higher orders interpolate kernels and do not imply exact equivariance. Parameter-only width sizing, no validation-derived dimensions.
| Arm | Hypothesis | Parameters | Qualification |
|---|---|---:|---|
| resgc4_max | remove aligned anti-aliasing; exact C4 | 602074 | passed |
| resgc4_avg | ordinary average pooling, exact lattice | 602074 | passed |
| resgc4_blur | aligned binomial blur without max prefilter | 602074 | passed |
| resgc4_avgblur | centered average3 + aligned blur | 602074 | passed |
| resgc4_localglobal | invariant local max plus global mean | 602714 | passed |
| resgc4_asym | opposite-position contrast and orientation-relative correlation retain asymmetry | 603354 | passed |
| resgc4_stagefusion | stage2 invariant statistics plus final representation | 602394 | passed |
| resgc4_orientation | cyclic relative-orientation moments, invariant to global rotation | 602714 | passed |
| resgd4 | exact D4 regular group, parameter-matched | 568633 | passed |
| resgc8 | approximate interpolated C8, capacity-matched; qualify numerical error before training | 632341 | passed |
| resgd8 | approximate interpolated D8 | — | pending |
| resgc16 | approximate interpolated C16 | — | pending |
| resgd16 | approximate interpolated D16 | — | pending |
| resgc4_groupmax | max over orientation then mean over space | 602074 | passed |
| resgc4_grouplearn | shared orientation score, softmax aggregation | 602139 | passed |
| resgc4_channelattn | invariant channel gate | 603170 | passed |
| resgc4_spatialattn | shared spatial attention | 602139 | passed |
| resgc4_multiorient | stagewise orientation moments | 603674 | passed |
| resgc4_multikernel | parallel 3x3/5x5 group conv, matched capacity | 598283 | passed |
| resgc4_dilated | dilated equivariant second conv | 602074 | passed |
| resgc4_pyramid | multi-stage feature fusion | 603194 | passed |
| resgc4_frequency | isotropic high-pass residual branch | 602506 | passed |
| resgc4_haar | aligned Haar detail energy invariant to component sign/permutation | 602506 | passed |
| resgc4_haarres | residual high-frequency Haar energy branch | 602506 | passed |
| resgc4_haarmulti | two-level aligned Haar fusion | — | pending |
| resgc4_narrow | capacity curve lower width | 339046 | passed |
| resgc4_wide | capacity curve higher width | 940110 | passed |
| resgc4_deep | extra residual block, width reduced for budget | 564145 | passed |
| resgc4_bottleneck | 1x1 group bottleneck, width adjusted | 396294 | rejected |
| resgc4_aux | conditional stage2 auxiliary morphology head using derived 0/6/7/other label, CE weight 0.15; separate objective intervention, not architecture-only | — | pending |
| resgc4_stageconfig | redistribute later width at fixed approximate capacity | 576250 | passed |
