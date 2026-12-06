# Astra consultation #6 (high effort) — follow-up doubts

Read-only. Context: read ../astra_high5_20261201/BRIEF.md and REVIEW.md first (your previous answer), plus src/RESEARCH_LOG_HP.md and CHALLENGE.md in ~/AN2DL-HP-foundation. Same constraints (strict OOF folds 1-4, fold 0 sealed, gate >=3 paired seeds / bag d>=.003 / all seeds>0 / P>=.9; no external data; own-model test pseudo-labels allowed). Metric: weighted F1 on the test set (public part on LB).

Doubts (answer each concretely, with what to measure and how, and cost; <= 900 words total):

1. Label/prior shift. Weighted F1 weights classes by their test support, and argmax decisions depend on the class prior. Estimate whether the test class prior differs from dev: e.g. Saerens-Lipton EM prior re-estimation on our blend's test probabilities (or BBSE with OOF confusion matrix). Do it if data are available locally (test probability CSVs of the deployed blends exist under the Dell/HP output folders; dev OOF in kaggle_out/out). Report the estimated prior vs dev prior, and how many test argmax labels would change. Is a prior-corrected argmax a legitimate, gateable candidate (how to validate it on OOF without leakage, e.g. simulated prior shift inside folds)? Distinguish clearly from the label-free weighted-F1 adjustment you already rejected.

2. Validation proxy. Public 0.8688 > OOF ~.850-.854 for the same recipe. Plausible reasons (final fit on all data vs 4/5, selective RGB-order inference only at test, public subset composition, test duplicates)? Is OOF still a faithful ranking proxy between candidates? Any cheap check (e.g. rank correlation of our past submissions' OOF vs public, from the log)?

3. Deliverable risk. The challenge requires executed, reproducible notebooks + report. Our production pipeline spans HP (HP6 DINOv2), Dell (ConvNeXt finals on Intel XPU), Kaggle kernels and X58. What is the minimal freezing plan now so the final submission is reproducible and explainable (which artifacts, seeds, hashes, notebooks), without losing time we need for experiments?

4. Anything else you see as a risk or blind spot in what we're doing.

## Update 21:15 CET (do not redo)
- Doubt 1 already done by us: outputs/runs/hp/kaggle_d2arms_20261130/prior_shift.py. BBSE test prior matches dev within .008 per class; EM lowers class 0 only because the blend under-predicts class 0 (argmax share .045 vs prior .063); EM per OOF fold −.0026. Just comment briefly if you disagree; do not recompute.
- S-next-11 public 0.8652 (< 10c 0.8688); final choice already frozen to 10c.
- k16 finished (see last entries of src/RESEARCH_LOG_HP.md, scorer score_k16.py): pseudo-label student beats matched control +.017 standalone; in LP+B+LPL blend +.0035 (P .91, 2 seeds). k16b (seeds 44-45) pushed. Add a 5th point: given this, the best concrete design of the soft-label ensemble-teacher follow-up kernel (what to change in kernel16/run.py), and how to fix class-0 under-representation in pseudo-labels.
Prioritise doubts 2, 3 and point 5. Keep it short; you have limited quota.
