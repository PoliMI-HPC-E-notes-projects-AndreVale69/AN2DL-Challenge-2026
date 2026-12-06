# Brief for Astra 6.2 (xhigh) — 2026-12-01 16:10 CET. Semi-supervised / transductive use of the unlabelled test set

## New rule situation
Instructor answer on the course forum (verbatim Q/A): Q "are we allowed to use our own models to generate pseudo-labels for the test
set and use them for self-training, without using any external data?" A "Yes, we confirm that pseudo labeling is allowed."
The team also considers transductive use of test PIXELS without labels (kNN / label propagation over embeddings) permitted (not
explicitly banned). Still forbidden: external data, space/astronomy-specific pretrained models. General-purpose pretrained OK.

## Where we are (read ../astra_xhigh2_20261201/{BRIEF.md,REVIEW.md} for full context and your previous plan)
- Public best 0.8688 (S-next-10c) = .35 HP6 (DINOv2 ViT-B/14) + .65 mean(log-polar ConvNeXt-T, DINOv3 ConvNeXt-B, ConvNeXt-L).
  OOF strict folds 1-4 (2,104 rows, fold 0 sealed) wF1 .8538. Leaderboard top: 0.8811 (gap .012). Public = 40% of test.
- Train approved 2,979 images; TEST 14,736 unlabelled images (5x train), with acquisition shifts (tone, blur+noise, 4,522 images with
  shuffled RGB order, corrected with a frozen posterior). Scarcity curves: classes 6/7 still data-limited; class 0 not.
- Compute: Kaggle 2xT4 (max 2 concurrent GPU sessions; LP-Tiny fit on 1,578 imgs x 12 ep ~2.5 min), Dell Intel XPU (LP-T final fit
  2,979 imgs 14 min; 4,522-image 8-view test inference 40 min), HP RTX laptop (busy), CPU server.
- No model weights are kept from the Kaggle fold runs (only OOF probabilities); final full-data members on Dell/HP have weights.
- In flight: k16 = honest self-training probe: per seed (42,43) and fold f, teacher LP-T on folds!=f -> labels all 14,736 test images
  (RGB-corrected, 4 TTA) -> student LP-T (fresh init) on folds!=f + test pseudo-labels with conf>=.90 (hard), 6 epochs over the
  combined set -> OOF fold f scored (teacher OOF = paired control). k14 log-polar ConvNeXt-L, k15 re-centred/hybrid-radius LP.

## Ideas to plan (user wants all of them, in this order)
1. Plain pseudo-labelling (k16).  2. kNN / label propagation in embedding space (train + test graph).
3. Noisy Student with SOFT labels from the full ensemble, strong noise, iterated.  4. Co-training between views (log-polar vs Cartesian
   ConvNeXt vs DINOv2 ViT), each learning from the others' confident test predictions.
(Also considered: FixMatch/Mean Teacher, EM label-shift prior correction, TENT, SSL continued pretraining on train+test pixels.)

## Questions
A. For each idea: exact implementation recipe for OUR pipeline (teacher(s), thresholds or soft targets, temperature, class balancing /
   distribution alignment, loss weights, epochs, which backbone/features for kNN, graph construction, alpha), and above all an HONEST
   validation design on strict folds 1-4: pseudo-labels / graph labels for OOF fold f must not carry fold-f label information
   (production final models saw all folds). Give the cheapest falsification test and the promotion rule.
B. Expected gain ranges (OOF and public) and the main failure modes (confirmation bias on 0/6/7, class-prior drift, shifted images).
C. How to move from a validated probe to a production submission (final teacher = full ensemble? which members to retrain as students?
   compute plan on our machines within ~24-48 h).
D. Honest assessment: can these techniques plausibly close the .012 gap to the top (0.8811) or exceed it? What else would you combine?
E. kNN specifics: frozen general-purpose features (which?) vs features of our fine-tuned final models (leakage?), cosine kNN k, label
   propagation (Zhou et al.) vs kNN smoothing of blend probabilities, how to weight test nodes, how to validate.
Be concrete and quantitative; read our code if useful (../kaggle_d2arms_20261130/kernel16/run.py, diag_best.py, score_arm.py).
