# Review brief (AN2DL galaxy challenge, team Al Dente Layers) — 2026-12-01

## Task and rules
See CHALLENGE.md. 10 galaxy classes (0 disturbed "tangled mess", 1 merging, 2 round smooth, 3 in-between smooth, 4 cigar, 5 barred spiral, 6 tight spiral, 7 loose spiral, 8 edge-on no bulge, 9 edge-on with bulge). Weighted F1. 256x256 RGB.
Rules we follow: no external data (public pretrained weights OK), no training on test images (no pseudo-labels, no test-time fitting), strict grouped CV: development population 2,104 images (2,097 duplicate-safety groups) in folds 1-4; fold 0 sealed; final fits use an approved 2,979-image population (of 4,328 train images; the rest excluded by curation: corrupted/duplicates/unsafe). Test: 14,736 images; ~38% have permuted RGB channel order, some blur/noise/tone variants (the "disturbances" of the story).

## Current system (public LB 0.8646)
p = 0.35*HP6 + 0.65*D2, D2 = (Tiny + Base + Large)/3.
- HP6: own CNN trained from scratch on 224 inputs, 4-rotation TTA.
- Tiny/Base/Large: DINOv3-pretrained ConvNeXt (timm convnext_*.dinov3_lvd1689m), all stages fine-tuned: AdamW wd .05, LR 2e-5 stem+stages 1-3, 5e-5 stage 4 + norm, 1e-3 head (MLP 256 GELU dropout .3), 1-epoch warmup + cosine, 12 epochs, batch 32, random D4 (rot90 x flip), 256->224 bicubic resize, ImageNet normalisation, plain cross-entropy, 8-view D4 TTA (mean softmax). Final test predictions average 5 Tiny, 2 Base, 3 Large final fits.
- Test-time RGB fix: logistic on colour features gives a six-order posterior; if max>=.80 and non-identity, predictions are soft-marginalised over orders.

## Files here
- oof_members.csv: per strict OOF row (2,104): id, label, fold, group, per-member probabilities (hp6, tiny [8-seed bag], base [6-seed bag], large [8-seed bag], d2, blend) and argmax, plus image_path (PNG readable on this machine).
- summary.txt: per-member per-class F1, blend confusion matrix, calibration bins, all-members-wrong counts, per-fold.
- Code of the training kernels: /home/andre/AN2DL-HP-foundation/src/kaggle_d2arms_20261130/kernel6/run.py (Large), kernel11/run.py (log-polar variant), research log /home/andre/AN2DL-HP-foundation/src/RESEARCH_LOG_HP.md (long; tail has the latest).

## Measured dead ends (paired multi-seed OOF, gate = bag +.003, all seeds >0, bootstrap P>=.9)
ConvNeXt-S; DINOv2 ViT-S/14, Swin-T IN22k, CLIP B/32 as extra members; dual-view full + centre crop; asinh stretch input; wd .1; 24 epochs; label smoothing; class weights; rotation-aug variants; per-class decision offsets/bias (nested); logistic stacker with classic morphology statistics; Tiny at 256/320 px; log pooling; extra seeds (~+.0005); late checkpoint averaging; Large +3 epochs at 288 px (+.0016, consistent but small); lower RGB-posterior threshold; Large weighted 2x. In flight: log-polar Tiny (kernel11).
Oracle ceilings on the blend: fixing only 0<->7 errors +.030; all errors inside {0,6,7} +.054.
