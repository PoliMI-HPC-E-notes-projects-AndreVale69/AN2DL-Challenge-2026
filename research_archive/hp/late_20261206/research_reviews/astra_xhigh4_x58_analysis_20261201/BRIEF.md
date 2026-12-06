# Brief for Astra 6.2 (xhigh) — 2026-12-01 17:40 CET. Error forensics + a useful job for an idle machine (X58)

## Context (read first: ../astra_xhigh2_20261201/{BRIEF,REVIEW}.md and ../astra_xhigh3_semisup_20261201/{BRIEF,REVIEW}.md)
- Public best 0.8688 (S-next-10c). Leaderboard top 0.8811. Goal: beat it, ideally approach 0.90.
- Incumbent OOF (strict folds 1-4, 2,104 rows, fold 0 sealed): .35 HP6 + .65 (LP + B + L)/3 = .8538; NEW: log-polar ConvNeXt-L (k14, 4 seeds)
  standalone .8455 (best single model); replacing L by LPL -> .8568 (+.0029, all 4 seeds positive, P .85). Dell is fitting LPL finals now.
- Running on Kaggle: k15 (re-centred LP, hybrid-radius LP; seeds 42-44), k16 v2 (honest pseudo-label self-training probe with matched control).
- Rules: no external data; no space-specific pretrained models; general-purpose pretrained OK; pseudo-labelling of test confirmed allowed
  by the instructor; transductive use of test pixels considered OK by the team.
- Files: OOF per member/seed in ../kaggle_d2arms_20261130/kaggle_out/out/<arm>_s<seed>/fold<f>.csv (id,label,fold,group,p0..p9);
  arms: base (Cartesian ConvNeXt-T), cnb, cnl, lp, lpb, lpl, asym, ...; HP6 OOF via score_t4.HP6; diagnostics diag_best.py, score_lpl.py.
  Train images: /home/andre/AN2DL-HP-foundation/data/train/<id>.png (256x256 RGB); train.csv; test images data/test.
  Human-review set (blinded, pending): ../human_review_20261201 (private_key.csv lists the 103 {0,6,7} errors + 102 controls).

## The idle machine: X58
GPU GeForce GTX 1050 Ti 4 GB (Pascal, no tensor cores, fp16 slow), CPU Xeon X5675 12 threads, 11 GB RAM, 270 GB disk, no internet
restriction issues, Python env with torch (CUDA), timm available on HP (can copy). It is also the Kaggle gateway (kaggle-cli). Kaggle: 2x T4
sessions max, ~30 GPU-h/week. Dell: Intel XPU, busy tonight with LPL finals (~10 h). HP: GTX 1050 4 GB, busy with a scarcity study.

## Questions
1. ERROR FORENSICS: design (and where possible run, read-only, on cached OOF predictions/images) analyses that explain HOW and WHY the
   models fail: e.g. per-error image statistics (size/extent of the galaxy, surface brightness, S/N, off-centre, colour, companions,
   stars near the galaxy, axis ratio, Gini/M20/asymmetry/concentration-like morphology statistics computed from pixels), which statistics
   separate errors from correct predictions within class 0/6/7, calibration/overconfidence by slice, label-noise detection by
   cross-validated disagreement (confident-learning style), near-duplicate / same-object detection between train and test or across folds,
   Grad-CAM/occlusion where models look. Report concrete findings you can compute now and what they imply.
2. Concrete jobs for X58 (4 GB Pascal GPU + 12 CPU threads) that move the target in the next 24-48 h: e.g. CPU morphology-feature
   model as a complementary blend member, kNN graph on CPU, test-time corruption replay, small-model distillation, label-noise audits,
   pseudo-label bookkeeping, Grad-CAM. Rank by expected gain / cost, with exact recipe and validation gate.
3. Any other technique (literature-grade) you believe could give us +.01 that we have not tried (see the dead-ends lists in the earlier briefs).
Be concrete and quantitative.
