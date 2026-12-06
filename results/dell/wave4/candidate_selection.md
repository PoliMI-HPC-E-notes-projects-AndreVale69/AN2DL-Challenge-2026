# Wave 4 candidate selection — DRAFT, NOT AUTHORIZED

Prepared before any new outer-fold assessment. Fold 0 remains locked. This is a proposed selection record, not authorization. Await HP additional seeds and X58 complete OOF before the team freezes choices.

## Reference and challengers

- Reference: HP-W3-002, DINOv2 ViT-B/14, last transformer block and CLS classifier, seed 42, 20 predetermined epochs, C4 random training views and C4 probability inference. General-purpose Apache-2.0 checkpoint SHA 0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73. Full bicubic RGB 224, ImageNet normalization. AdamW backbone LR 3e-5, head LR .001, weight decay .01, dropout .1, effective batch32, per-update two-epoch warmup then cosine.
- Challenger A: .7 HP + .3 Dell. Dell = equal three seeds 42/43/44, EfficientNetV2-S ImageNet checkpoint SHA b8a4b5462df66612e3c0e63781f73f7890ccdac8bcd950b4fc0ba0c0f29bda1f, last block group + conv_head + bn2 affine + 128 GELU MLP, BN running stats and stochastic depth frozen, single view 224 .5/.5 training, 12 fixed epochs, batch16, AdamW LR .001/head and 3e-5/backbone, wd .01, dropout .3, 2-epoch warmup cosine floor .1; D4 probability average.
- Challenger B: .8 HP + .1 Dell + .1 independent 36-scalar morphology L2 logistic C1, seed42, train-only standardization, native 256 RGB. Nominal development bootstrap CI excludes zero, but retrospective selection caveat.
- X58 Shared C4 is promising on fold4 only; no candidate promoted on that basis. Complete OOF and source/checkpoint provenance required.
- HP additional-seed artifacts not yet complete; no weight grid fitted on pooled labels.

## Frozen protocol proposal
Train on original clean development 2,382 images (folds1–4) for authorized outer assessment; evaluate once on 603 original clean fold0 images. No corrected grey, overlays, uncertain or blank images by default. After decision and distinct authorization, fit only selected members on the approved clean 2,985 images; alternative original-clean subsets require explicit manifest SHA. No checkpoint selection based on evaluation fold; no outer/test use now. Fold0 is not pristine (historical CNN/HGB results already measured). Primary metric weighted F1, secondary macro F1, 2,000 paired group bootstrap. Proposed conservative decision: challenger must gain at least .005 weighted F1, not reduce macro F1, and paired 95% lower bound >0; otherwise HP alone. If multiple qualify select highest weighted F1. Team may revise once before outer access; no tuning after outer evaluation. Separate test authorization mandatory. No Kaggle submission automatically.

## Development evidence
HP fixed epoch .772774/.758408, HP70/Dell30 .780907/.767039 (+.008134 CI [-.000328,.016741]), HP80/Dell10/physical10 .778847/.765303 (+.006073 CI [.000555,.011922]). Fold4 HP+X58+Dell .807819/.792958, HP alone .782412/.759832; single-fold exploratory only. All selection comparisons retrospective, no multiplicity adjustment; group bootstrap conditional on fitted predictions, not training-seed uncertainty.
