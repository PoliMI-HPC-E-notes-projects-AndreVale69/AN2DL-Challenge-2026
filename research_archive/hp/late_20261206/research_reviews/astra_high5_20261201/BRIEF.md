# Astra consultation #5 (high effort) — AN2DL galaxy 10-class, weighted F1

Read-only. Repo: ~/AN2DL-HP-foundation (research log src/RESEARCH_LOG_HP.md, last ~15 entries are today; scoring scripts in outputs/runs/hp/kaggle_d2arms_20261130/score_*.py; earlier Astra reviews in outputs/runs/hp/astra_xhigh{2,3_semisup,4_x58_analysis}_20261201/REVIEW.md).

Constraints: strict grouped OOF folds 1-4 (2,104 rows), fold 0 sealed; gate = >=3 paired seeds, bag delta >= +.003, all per-seed deltas > 0, bootstrap P >= .9. No external data, no space-specific pretrained models. Test pseudo-labelling with OUR OWN models is allowed (instructor-confirmed). Kaggle: ~9h GPU left this week, 2 concurrent sessions; local GPUs are 4 GB GTX 1050-class; Dell (Intel XPU) trains ConvNeXt finals.

State: public best 0.8688 (S-next-10c = .35 HP6 + .65 (LP+B+L)/3; HP6 = DINOv2 ViT-B/14 6 adapted blocks; LP = log-polar DINOv3 ConvNeXt-T; B/L = DINOv3 ConvNeXt-B/L; selective RGB-order inference). LB top 0.8811; we want 0.90.
OOF: incumbent bag .8538 (deployed replay .8499). LPL (log-polar ConvNeXt-L) standalone .8455 best single; L->LPL in blend .8568 (+.0029, P .85, seeds all +) = formal FAIL but being shipped as S-next-11 tonight (Dell finals). LP->LPL instead loses -.0029.
Dead today: re-centred log-polar (-.0026), hybrid log/linear radius (+.0011 P .75), morphology GBT member (-.0026), Zhou kNN label propagation with test nodes on HP6 features (fold 4: -.0093 in the LPL context, +.0038 in the old context), desaturation rule (+.0004), group DRO on your 3 error-risk slices (k17: bag +.0008 P .73; class-0 F1 .504->.494), extra seeds = variance only.
Error profile: class 0 F1 ~.50, 6 ~.80, 7 ~.76; confusions 0<->7, 6<->7 dominate; 190/301 blend errors wrong in all 5 members (looks like label noise / irreducible ambiguity; Galaxy10 literature tops at ~89%).
Pending: k16 = log-polar-T teacher -> pseudo-label test (conf>=.90) -> student vs matched control (2 seeds); X58 producing fold-honest HP6 test probs/feats for folds 1-4 (fold 4 done).

Questions (be concrete, ranked, with expected OOF gain and cost on our hardware):
1. Honest opinion: is 0.90 public reachable, or is the realistic ceiling ~.87-.88? What does the gap to 0.8811 most likely consist of?
2. Given ~9h Kaggle GPU + Dell + two 4GB GPUs, what are the 2-3 highest-EV experiments for the next 48h? Consider: Noisy Student with ensemble soft labels, LPL in more seeds / higher res, blend weight re-fit (stacking with strict nesting), class-prior / threshold calibration for weighted F1 (decision-theoretic argmax adjustment), test-time adaptation (BN/LN stats), anything we have missed.
3. Should we submit S-next-11 (formal FAIL, P .85) or keep 10c as the final choice? How to pick final submissions without leaderboard overfitting.
Answer in <= 900 words.
