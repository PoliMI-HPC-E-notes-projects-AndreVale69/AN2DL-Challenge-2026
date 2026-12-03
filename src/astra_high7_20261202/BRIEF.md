# Astra consultation #7 (high effort): how do we reach the best possible weighted F1?

Read-only. Context: read ../astra_high6_20261201/BRIEF.md and REVIEW.md (your last answer), the last ~150 lines of
~/AN2DL-HP-foundation/src/RESEARCH_LOG_HP.md (entries from 2026-12-01/02) and CHALLENGE.md. Same constraints: strict
grouped OOF folds 1-4 (2,104 rows), fold 0 sealed, gate = >=3 paired seeds, bag d >= .003, all per-seed d > 0, fold-stratified
group bootstrap P >= .9; no external data, no space-specific pretrained models (general-purpose ones OK), own-model test
pseudo-labels allowed (instructor), no test-label use. Final choice stays 10c unless a candidate passes the gate.

## Where we are
- Production 10c: .35 HP6 (DINOv2 ViT-B/14, last 6 blocks) + .65 mean(LP log-polar DINOv3 ConvNeXt-T s42-44, ConvNeXt-B s42-43,
  ConvNeXt-L s42-44). Deployed OOF .8499, public 0.8688. Leaderboard top 0.8811. Public spread of 10c-family variants .8652-.8688.
- Per-class OOF F1 (HP6 alone): [.43 .88 .91 .89 .81 .81 .75 .70 .93 .94]; class 0 and class 7 are the weak ones (0<->7 confusion).
- Dead ends since your #6 (all strict-scored): group DRO (k17); prior-shift EM; hard and soft pseudo-labelling (k16/k16b/k18:
  gains = seed-count effect); more LP seeds in the 10c context (+.0008, P .76; only helps in the LPL context);
  DINOv2 ViT-L/14 HP6-style (k19, today): standalone .808 vs ViT-B .816; every blend use negative (-.001 to -.005).
- New scripts: outputs/runs/hp/kaggle_d2arms_20261130/score_k19.py, score_lp7.py; kernel19/run.py (ViT-L, fp16 T4).

## Resources until the 2026-12-08 deadline
- Kaggle: GPU quota 0 h until 2026-12-05 00:00 UTC (then 30 h); TPU v5e-8 20 h now + 20 h from 2026-12-05 (torch_xla; 8 cores
  can each train an independent fold model; a feasibility probe k20p is queued). HP (local, small), X58 (one GPU), Dell
  (Intel XPU, off today, back tomorrow). Notebooks + report still to produce, so research time is limited.

## Question (answer concretely, <= 1,000 words)
1. Given everything measured, which 2-3 experiments have the highest expected gain in weighted F1 on the test set, ranked,
   with your honest probability that each passes the gate? Be specific: what to change (code paths), how to score, cost.
   Consider e.g.: higher input resolution / native 256 px or multi-scale for ViT-B; full fine-tuning or LoRA of HP6 rather than
   last-6-blocks; better use of the 0<->7 confusion (specialist / pairwise head trained on folds); stacking (fold-honest
   logistic regression on member probabilities) instead of fixed .35/.65; test-time augmentation beyond C4 (D4 flips);
   anything we have missed. Say which would run well on TPU v5e-8 and which should wait for GPU/Dell.
2. Is 0.88-0.90 public realistic with our constraints, or should we stop research and freeze? Explain from the evidence.
3. If TPU is worth using: the minimal safe porting checklist for our kernel style (kernel19/run.py) to torch_xla.
