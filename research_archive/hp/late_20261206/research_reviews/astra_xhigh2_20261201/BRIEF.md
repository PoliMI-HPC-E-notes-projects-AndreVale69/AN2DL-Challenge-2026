# Brief for Astra 6.2 (xhigh) — 2026-12-01 afternoon. Goal: public weighted F1 0.868 -> 0.90

Task: Galaxy10-DECaLS-like 10-class galaxy morphology (256x256 RGB PNG), metric weighted F1.
Classes (Galaxy10 DECaLS convention): 0 disturbed, 1 merging, 2 round smooth, 3 in-between round smooth, 4 cigar smooth,
5 barred spiral, 6 unbarred tight spiral, 7 unbarred loose spiral, 8 edge-on no bulge, 9 edge-on with bulge.
Train 4,328 images, of which approved population 2,979 (aliens + duplicated "bright copies" with conflicting labels removed).
Test 14,736 images; the test set carries acquisition shifts (tone/gamma, blur+noise, shuffled RGB channel order in ~1/3; we handle
channel order with a frozen posterior and selective RGB-permutation inference on 4,522 images).

HARD CONSTRAINTS: strict grouped 5-fold CV, fold 0 sealed (never used); OOF on folds 1-4 (2,104 rows). No external data, no
pretrained weights beyond public ImageNet/self-sup backbones already used, NO training on test images (no pseudo-labelling,
no transductive fitting on test), no leaderboard-driven tuning. Compute: Kaggle T4x2/P100 (30 GPU-h/week), Dell Intel XPU,
an RTX laptop GPU (HP, 90 C thermal limit), CPU server.

## Current best (public 0.8683 = S-next-10a)
P = .35*HP6 + .65*(LP + B + L)/3
- HP6: DINOv2 ViT-B/14, last 6 blocks adapted, 4 rot TTA. OOF wF1 .8161
- LP: DINOv3 ConvNeXt-Tiny on a LOG-POLAR resampling of the image (224x224 grid, radius log 1.5..128 px, angle 0..2pi about the
  image centre; rotation becomes a cyclic roll, random roll + flip aug, TTA 4 rolls x 2 flips). OOF .8412 (8-seed bag). Replacing
  the Cartesian Tiny (.8285) by LP gave +.012 in the blend (P .98, NLL better 8/8 seeds) and +.0037 public.
- B / L: DINOv3 ConvNeXt-Base / Large, recipe AdamW wd .05, LR groups 2e-5/5e-5/1e-3, 12 ep, random D4, 224 bicubic, 8-view D4 TTA.
  OOF .8399 / .8467.
Blend OOF wF1 .8538, acc .8569, 301 errors / 2104. Per-fold .8233/.8601/.8695/.8602.
Per-class F1: [0 .500, 1 .916, 2 .932, 3 .907, 4 .829, 5 .860, 6 .802, 7 .766, 8 .935, 9 .952]
support      [133, 222, 304, 242, 38, 238, 211, 324, 171, 221]
Top confusions true->pred: 0->7 31, 6->7 25, 7->0 24, 7->6 22, 0->3 16, 5->7 14, 7->5 10, 0->2 10, 7->1 8, 6->2 8, 3->0 8, 2->6 8.
190 of 301 errors are wrong in ALL 5 members (HP6, LP, B, L, Cartesian T). Errors by blend confidence: >.95: 43, .8-.95: 65,
.5-.8: 137, <.5: 56. Top-2 acc .958, top-3 .981.

## What failed (do not re-propose without a new angle)
More seeds (variance only, ~+.0005); log pooling; late checkpoint averaging; EMA; SWA; 288px continuation of L (+.0016, P .92 fail);
RGB policy threshold tuning; decision offsets / per-class bias (nested: dead); label smoothing 0.1; class-weight sqrt; rotation
heads; asinh stretch; gain aug; wd .01; 24 epochs; ConvNeXt-S; asymmetry channel |I - R180(I)| as extra stem input (-.0056);
log-polar ConvNeXt-B adds nothing over LP-Tiny in the blend; family weights 1:1:2 worse than 1:1:1; specialist triplet re-mixing
{0,6,7} conditional ½/½ with a new member; Galaxy-specific heuristics. Prior xhigh review (REVIEW.md in ../astra_review_20261201)
found: 0/6/7 = 2/3 of errors, oracle ceilings 0<->7 +.030, 6<->7 +.023, triplet +.054; errors associated with asymmetry and
off-centre galaxies; overconfidence; fold 1 hardest. Running now: log-polar ConvNeXt-L (Kaggle), more LP seeds.

## Teammate branch
A from-scratch small CNN "learning ladder" (public .657), with a frozen "test-like" validation protocol: each scored validation
image gets 3 copies that borrow the look of a random test image (tone gain/gamma, blur sigma + noise 3, channel order). Their
finding: tone + channel-order augmentation destroys class 0 ("disturbed") for their small CNN.

## Questions
1. Where is the ceiling? Galaxy10 labels come from Galaxy Zoo volunteer votes; how much of the 0/6/7 error is irreducible label
   noise vs model failure? How would you estimate it with our data (no external labels)?
2. What concrete, high-expected-value techniques could move OOF wF1 from .854 toward .88+ (public .90)? Rank by expected gain /
   cost, give the exact recipe (what to train, resolution, aug, loss, how to integrate), and the cheapest falsification test.
   Consider e.g.: higher input resolution / native 256 without downsampling, multi-scale crops of the centre, other polar
   parameterisations (centroid-centred, linear radius), fine-grained losses, knowledge distillation of the blend into one model,
   training on folds-1-4-OOF-derived soft labels, mixup/cutmix, longer training on full data, stronger backbones (ViT-L DINOv2/v3,
   EVA), test-like augmentation, hierarchical heads (smooth / spiral / edge-on), metric-learning, ordinal structure 6<->7.
3. Is the test-set shift costing us much (public .868 vs OOF .854 suggests not)? Anything to exploit safely?
4. Is anything in the teammate's approach worth importing into our pipeline?
Be concrete and quantitative. Files you may read: ./diag_best.py, ../astra_review_20261201/{REVIEW.md,BRIEF.md,summary.txt},
../kaggle_d2arms_20261130/kernel11/*.py (log-polar code).
