# Research index — snapshot 25 November 2026

This branch is a preservation snapshot, not a new training run or a redesigned library. All original v1 data/validation contracts are retained; data v2 remains a proposal. The [experiment registry](experiment_registry.csv) distinguishes historical outer validation, fixed checkpoint OOF, screening, best-checkpoint selection and actual public competition scores. Blank fields mean not recorded, not zero.

## Current results

| Model | Development OOF weighted F1 | Public Kaggle weighted F1 |
|---|---:|---:|
| HGB | — | 0.5741 |
| Original CNN ensemble | — | 0.6661 |
| Dell EfficientNetV2-S 3-seed D4 | 0.718537 | 0.7074 |
| X58 Shared C4 | 0.736651 | — |
| HP one-block 3-seed C4 | 0.774161 | — |
| HP two-block DINOv2 | 0.785618 | 0.7846 |
| HP70/Dell30 | 0.796385 | 0.7933 |
| HP60/X58 20/Dell20 | 0.802023 | — |
| HP50/X58 50 | 0.804026 | — |

Public scores verified using the authorized read-only Kaggle submissions command at 22:55 CET; no new upload. Development estimates use 2,382 clean examples / 2,370 original groups, folds 1–4. The original HGB/CNN historical outer scores are 0.620 and approximately 0.7454, respectively; do not compare them directly with pooled OOF. The HP two-block architecture was screened on fold 4; ensemble weights were selected from a fixed grid evaluated on the same OOF data. All bootstrap intervals are conditional and nominal, not independent confirmation.

## Initial research
[Research log](../../src/RESEARCH_LOG.md) and notebooks [01](../../src/01_dataset_reading.ipynb), [02](../../src/02_corruption_analysis.ipynb), [03](../../src/03_corruption_detection.ipynb), [04](../../src/04_data_preprocessing.ipynb), [05](../../src/05_feature_engineering.ipynb), [06](../../src/06_classical_baseline.ipynb), [07](../../src/07_cnn_baseline.ipynb), [08](../../src/08_cnn_long_training.ipynb) cover EDA, photometric grey copies and overlays, grouping, split v1, descriptors, HGB and CNN. Conservative clean selection retains 2,985 of 4,328 training images; 603 fold-0 images are excluded from development. Final approved fits use all 2,985 clean observations. Earlier outer evaluation is historical, not pristine. Test has 14,736 records; no new test data inspected in consolidation.

## Dell
[Research log](../../src/RESEARCH_LOG_DELL.md) contains chronology and negative findings. Source stays in original paths.
- [Wave 1](../../src/dell_wave1_results.ipynb): frozen ConvNeXt and EfficientNet features, physical fusion and DINO radial complementarity.
- [Wave 2](../../src/dell_wave2_finetuning_corruption.ipynb): final-stage EfficientNet fine-tuning, frozen BN, matched clean vs hybrid and corruption hypotheses. Adapted image-only pooled 0.687353 and hybrid 0.697855 before rotation.
- [Wave 3](../../src/dell_wave3_integration_rotation.ipynb): C4/D4 inference, three-seed image ensemble 0.718537. No corrected-grey training promotion.
- [Wave 4](../../src/dell_wave4_integration_readiness.ipynb): fixed-schedule cross-family integration, protected contracts, independent Dell final fit and validated predictions.
- [Wave 5 audit](../../src/dell_wave5_audit.ipynb) and [results](../../src/dell_wave5_results.ipynb): 735 eligible verified pairs, group-aware matched controls; corrected-grey CE improved diagnostic grey F1 but reduced clean performance. Cosine/KL increase invariance but no clean gain. At matched updates, learning curves 0.6311 / 0.6730 / 0.7264 / 0.7456 for approximately 25/50/75/100% reliable training data. No consistency promotion.
- [Wave 6 integration](../../src/dell_wave6_integration.ipynb): best predefined HP50/X5850 OOF 0.804026 / macro 0.788091, +0.018408 versus HP alone (nominal paired group CI [0.008812, 0.027939]); HP60/X5820/Dell20 OOF 0.802023 with NLL 0.592467 and ECE 0.014702. HP70/Dell30 candidate validated, public 0.7933. [Executed KD results notebook](../../src/dell_wave6_kd.ipynb): offline fold-safe KD T=4, alpha=.7: matched 0.745978 -> 0.752892, CI [-0.013299, 0.026775], below predeclared +0.01 gate; no rotation.
- Wave 7: no completed Dell Wave 7 artifact found at snapshot. No new experiment launched.

## HP
[Research log](../../src/RESEARCH_LOG_HP.md), [Wave 1](../../src/hp_01_foundation_model_wave1.ipynb), [Wave 2](../../src/hp_02_foundation_model_wave2.ipynb), [Wave 3](../../src/hp_03_foundation_model_wave3.ipynb).
Frozen small/base CLS and radial pooling; rotation-aware frozen representations; last-block adaptation; fixed epoch 20 versus earlier evaluation-selected best checkpoints; one-block seed ensemble; two-block adaptation. Independent two-block final model seed42, 20 epochs, C4, public 0.7846. Wave 4 is active; four-block fold-4 screen 0.8161505 (promoted by predeclared rule); no complete Wave 4 OOF yet. Stable source and the contemporaneous log are preserved; active notebook and partially written training artifacts deliberately excluded. Teacher generation completed according to its marker, but no new student-training programme is started by consolidation.

## X58
[Research log](../../src/RESEARCH_LOG_X58.md), [Wave 1](../../src/09_x58_wave1.ipynb), [Wave 2](../../src/10_x58_wave2.ipynb), source [x58](../../src/x58).
Custom CNNs at 128/192/256, residual/wide and group-C4; larger resolution and width were not useful in screening; Group C4 did not beat matched conventional control. Shared C4 (584,170 parameters) leads fixed 80-epoch development confirmation at 0.736651 pooled. Parameter-matched smaller Shared C4 was not faster enough under the prespecified gate; original Shared architecture selected for replication. Seed-42 independent final candidate is validated; seed43 still fitting, no public score observed. No partial checkpoints imported. Opus's KD design is preparation only; no X58 KD outcome claimed.

## Independent verification
- [Duplicate review](opus_duplicate_detection_review.md), [v2 proposal](opus_dataset_v2_proposal.md), [statistics](opus_statistical_clarification.md), [error complementarity](opus_model_error_complementarity.md), [Wave 5 review](opus_wave5_consistency_review.md), [KD design](opus_knowledge_distillation_design.md).
- [Equivalence verification](../../tests/independent_review/README.md), [artifact management](../reproducibility/ARTIFACTS.md), [environment](../reproducibility/ENVIRONMENTS.md), [academic requirements](../academic/opus_academic_requirements_verification.md).
- The Opus documents are historical evidence, not instructions to migrate or retrain. Their earlier missing X58 fold3 and HP final-fit statements are superseded by the current results above. All original review evidence, including exact binary golden fixtures and ID-level tables, remains private and off Git.
