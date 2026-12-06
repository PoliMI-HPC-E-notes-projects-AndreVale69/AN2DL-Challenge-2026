# Independent scientific and software audit — AN2DL 2026 galaxy morphology

Reviewer: Claude (independent AI review requested by the team), 2026-11-25, 18:10–18:45 CET.
Scope: main repo `AN2DL-Challenge-2026` and sibling worktree `AN2DL-Challenge-2026-dell-modern-cnn-hybrid` (branch `exp/dell-modern-cnn-hybrid`, base `8974d68`).
All verification was CPU-only, run under `nice -n 19` with 2 threads. Training-set images were read only by T02. No test images, no fold-0 outcomes, no competition prediction files, no leaderboard and no network were used. Nothing in either repository was modified, and no process was interrupted. Every new file is under `tmp/claude-independent-review/`.

Line references point to the worktree copies under `src/` unless another path is given. Several research files are single-line scripts with lines of 300–1,500 characters, so a line number identifies a statement rather than a short span.

---

## 1. Executive summary

**Overall assessment.** The engineering is careful. Hash-pinned approvals, fixed-epoch policies, exact frozen-prefix replays and group-aware bootstraps are applied consistently. I re-derived every headline development number I checked from the saved probabilities, and each matched to full floating-point precision (T05). I did **not** find a correctness bug in the code that is producing the current submission. Most of the research conclusions are stated with appropriate caution. A few are stated *more* cautiously than the evidence requires (HP70/Dell30), and one is less supported than it looks (the fold-4 three-family ensemble).

**Most serious problems found**

1. **F01 (medium, reproduced).** The duplicate grouping missed 76 grey copies whose clean source galaxy sits in a *different* duplicate group. In 59 of these the two images are in *different folds*. All 76 pairs show the deterministic 2↔3 / 5↔6 label swap, and a visual check confirms they are the same galaxy. The invariant "a galaxy never spans folds" therefore holds for clean images only, not for the full dataset. **It does not affect** the clean-only training and evaluation, the 721 accepted corrections, or the running submission. I checked each of these directly.
2. **F02 (medium, statistical).** The fold-4-only result "HP+X58+Dell 0.8078 (+0.025)" is scored on the fold that every machine used for screening. That includes the X58 architecture search (`train.py --inner` defaults to 4), the HP two-block screen and the Dell promotion gates. Fold 4 is also HP's easiest fold (0.7824 vs 0.7728 pooled). The number is optimistic and should not drive the final choice until X58 fold 3 exists.
3. **F03 (medium, decision).** The candidate being produced right now is **Dell-only** (EfficientNetV2-S, dev OOF 0.7185). That is about 0.054 below HP alone (0.7728) and about 0.065 below HP70/Dell30 (0.7809) on the same OOF protocol. This is a candidate-choice issue, not a bug. If the run is the team's main leaderboard entry rather than a required individual submission, it is not the strongest supported candidate.
4. **F04 (medium, deliverable).** Every training and inference adapter exists only as an untracked file in the worktree (58 untracked paths). They are written in a dense one-line style (103 lines over 300 characters; up to 828 characters per line in `dell_submit_v1_native.py`). The course requires well-commented, reproducible notebooks and an oral defence. Right now that is a reproducibility and loss risk, not a score risk.

**Is the current Dell pipeline ready?** For what it claims to do, yes. I traced `run_pipeline.sh` end to end against the code:

- Training matches the validated research recipe exactly: preprocessing, frozen modules, BN/stochastic depth in eval mode, AdamW parameter groups, LR formula, BF16 autocast, gradient clipping, dropout and fixed epoch 12.
- The provenance chain is consistent. `training_approval_sha256` in the test authorization matches the training approval, so the inference provenance check at `dell_submit_v1_native.py:106` will pass.
- The merger and validator reject all 22 malformed or partial inputs I built (T04).
- The prefix cache was rebuilt and replays exactly (`replay_max_delta 0.0`; 3.5e-5 against the Wave-2 cache).
- Seed 42 finished with training loss 0.0075, comparable to the research runs (~0.01). Seed 43 is complete and seed 44 was running at 18:21.

**Should a running process be stopped?** **No.** Nothing I found affects the correctness of the running Dell job.

**Highest-value next action.** Keep the Dell-only run as an independent entry if that is its purpose. Make the team's main candidate **HP (two seeds) 70% + Dell 30%**. It is the best complete fixed-schedule configuration, and nested selection (T05c) shows that choice is not an artefact of picking the best arm in hindsight. For the report, temper the fold-4 X58 claim (F02) and commit the adapter code (F04).

---

## 2. Findings

Severity scale: critical / high / medium / low / informational. "Reproduced" means I confirmed it with my own test or by tracing the code; it does not mean I re-ran training.

### F01 — Missed clean↔grey duplicate links across groups and folds (medium)
- **Location:** `src/01_dataset_reading.ipynb` cells 29 and 31 (duplicate search: top-10 coarse retrieval, then band-pass DoG σ 1.5–6 verification at 0.6, then connected components). The result is the `group` column of `outputs/manifests/data_manifest_v1.csv` and `outputs/splits/split_v1.csv`.
- **Description:** 76 grey images form groups with no clean member: 48 singletons, plus 28 in grey-only groups of size 2 or 4. A clean image of the *same galaxy* exists elsewhere for all 76 (62 distinct clean sources). In 59 pairs the grey and clean images are in different folds; 26 pairs involve a fold-0 image (22 of them cross-fold).
- **Evidence (T02):** I used an independent duplicate metric (sky-subtracted asinh, 32×32, maximum over D4). Known accepted duplicates score ≥ 0.971 (1st percentile 0.978). The 99.99th percentile of 9.36 M cross-group pairs is 0.940. Every pair above 0.978 is clean↔grey, with labels 2-3 (23), 3-2 (10), 5-6 (21) and 6-5 (22), which is exactly the documented swap pattern. A visual contact sheet (`artifacts/t02_top_pairs_sheet.png`) confirms identity. No clean↔clean pair crosses groups above the threshold.
- **Reproduced:** yes.
- **Impact:** zero on clean-only training, clean OOF and the current submission. None of the 76 greys is in the 721 accepted corrections, so the corrected-grey ablations had no train→eval leakage. It does affect any analysis that uses grey images with split folds: historical VAL-ALL, the E12 T0 "all images" models, and statements that grey copies never cross folds. Likely root cause (hypothesis): the σ 1.5 band of the DoG verifier is dominated by the extra noise (σ≈7.7) of grey copies, so faint pairs fall below 0.6.
- **Proposed correction:** if grey images are ever used again, merge each grey-only group into its best clean match when the noise-robust similarity is at least the known-duplicate 1st percentile, and write `split_v2` with new hashes. Do not change v1.
- **Regression test:** `tests/t02_cross_fold_duplicates.py`. Assert `cross_group_pairs_above_known_p01 == 0` on the new grouping.
- **Fix before submission:** no.

### F02 — Fold-4 three-family ensemble claim is selection-contaminated (medium)
- **Location:** `outputs/runs/dell/wave4/final_gate/x58_native_fold4/src/x58/train.py:93` (`--inner ... default=4`); claims in `src/RESEARCH_LOG_DELL.md:181,187` and `final_gate/candidate_selection_provisional.md`.
- **Description:** X58 architectures (baseline / wide / residual / multiview / c4 / c4_matched) were compared on inner fold 4, and Shared C4 was promoted from that comparison. The HP two-block screen (0.799977) and the Dell regularisation and corruption gates also used fold 4. The headline "HP+X58+Dell equal 0.807819, +0.025 [0.001, 0.049]" is computed on the same 603 images. HP's own fold-4 score (0.7824) is above its pooled score (0.7728), and the X58 per-fold spread is large (0.698 / 0.760 / 0.737 on folds 1/2/4).
- **Reproduced:** the default fold and per-fold numbers were checked in source and artifacts. The size of the optimism is not quantifiable without fold 3.
- **Impact:** the +0.025 is likely optimistic. The lower CI bound (0.001) leaves no margin for that optimism.
- **Correction:** report it only as a screen; decide only on complete OOF across folds 1–4.
- **Regression test:** the collector should refuse any ensemble claim whose members lack all four folds. The existing importer already does this for pooling; extend the rule to the report text.
- **Fix before submission:** only if the team intends to choose an X58-containing candidate.

### F03 — The running candidate is the weakest complete deep member (medium, decision)
- **Location:** `outputs/runs/dell/independent_submission_v1/candidate.md`, `final_training_authorization.json` (`weights: {dell: 1.0}`).
- **Evidence (T05a):** on the same 2,382-image fixed-schedule OOF, Dell 3-seed D4 scores 0.7185, HP seed 42 scores 0.7728 and HP70/Dell30 scores 0.7809. HP two-seed + Dell scores 0.7833 according to the team's artifact, which I did not recompute. Under every alternative class prior I tried, the ordering is unchanged (T05e).
- **Impact:** if used as the team's primary entry, the expected public score is several points below the HP-inclusive candidate. If it is an individual "at least one submission" entry, it is fine.
- **Correction:** keep the run; label it as an independent entry; prepare HP70/Dell30 for the main slot.
- **Fix before submission:** decide the purpose explicitly.

### F04 — Final-pipeline code is untracked and very hard to review or defend (medium, reproducibility/deliverable)
- **Location:** worktree `git status`: 58 untracked paths including `src/dell_submit_v1_native.py`, `dell_submit_v1_cache.py`, `dell_wave4_contract.py`, `final_inference.py`, `submission_validation.py`, and all `dell_wave*` and `dell_gate*` scripts. 103 lines over 300 characters; the longest line in `dell_submit_v1_native.py` is 828 characters.
- **Impact:** the scripts' SHA-256 values are pinned in the approvals, which protects integrity, but nothing is versioned. `CHALLENGE.md` asks for commented, reproducible notebooks, and every member must explain every line at the oral exam.
- **Correction:** with team authorisation, commit the exact pinned versions on the research branch. Then refactor the submission path into a readable, commented notebook and check that it reproduces the pinned probabilities bit-for-bit or within 1e-6.
- **Regression test:** a notebook cell that recomputes the SHA-256 values listed in `final_training_authorization.json → script_sha256`.
- **Fix before submission:** not for the CSV; yes before the report/ZIP deliverable.

### F05 — Six duplicate groups contain clean members with conflicting labels (low)
- **Location:** manifest groups 125 (2 vs 0), 279 (7 vs 9), 466 (8 vs 9), 787 (9, 9, 8), 875 (2 vs 6) and 1059 (8, 9, 8, 8). 9 groups have more than one clean member, about 24 images in all.
- **Evidence:** T01 and the listing in the verification report. Clean-member NCC values are typical, and several groups join visually similar edge-on 8/9 galaxies.
- **Interpretation:** most are probably false-positive links among similar morphologies, which is conservative and harmless. Any true duplicates among them carry label noise in the final training set (about 0.4% of 2,985).
- **Correction:** visually review the 9 groups (about 1 minute). No change is needed for the current submission.
- **Fix before submission:** no.

### F06 — HP adapter rebuilds an identical ~9.4 GB C4 prefix cache per seed (low, efficiency)
- **Location:** `src/dell_gate_hp_native_v2.py:51-57`.
- **Description:** `cache=np.lib.format.open_memmap(out/'prefix.npy', shape=(len(d),4,257,768))` is written inside each seed's output directory: 2,985 × 4 × 257 × 768 × 4 B ≈ 9.43 GB per seed, about 28 GB for three seeds. Each copy repeats the same frozen forward passes (12 − blocks ViT-B blocks × 4 views), and nothing removes the cache afterwards. The Dell adapter already shares one verified cache (`dell_submit_v1_cache.py`).
- **Reproduced:** computed from the code; not executed (HP hardware).
- **Equivalence check:** inference already asserts identical `frozen_digest` across seeds (`:88`). Assert the same before reuse, and compare `sha256(prefix.npy)` between two seeds.
- **Fix before submission:** no, unless HP disk space is short.

### F07 — HP adapter defaults to micro-batch 16 × 2 accumulation; research used batch 32 × 1 (low)
- **Location:** `src/dell_gate_hp_native_v2.py:18` (`--batch` default 16) and `:44`; research configs `HP-W3-010_*/config.json` record `batch 32, accum 1`.
- **Impact:** mathematically equivalent in expectation (no BatchNorm in ViT, per-sample LayerNorm, identical normalisation by `n`), but not bit-identical, because the dropout RNG stream and floating-point summation order change. Negligible effect on F1.
- **Correction:** pass `--batch 32` if memory allows, so the final fit matches the validated recipe exactly.

### F08 — Dell checkpoints serialise the full frozen backbone and AdamW state every epoch (low, efficiency)
- **Location:** `src/dell_submit_v1_native.py:58`.
- **Description:** each `last.pt` is 202.8 MB and is rewritten 12 times per seed (about 7.3 GB written per 3-seed run). Only about 15 M of about 35 M stored parameters are trainable. This is harmless at the current scale.
- **Equivalence check:** save trainable plus head only, rebuild from the hash-pinned pretrained weights, and compare D4 probabilities on 64 development images (`benchmark` mode, atol 1e-6).

### F09 — Final fit uses about 1.7× more optimizer steps than the validated folds (informational)
- **Location:** `src/dell_submit_v1_native.py:48-56`.
- **Description:** the schedule is defined per epoch. Final training has 187 steps/epoch (2,244 total) versus about 112 (about 1,340) in the 4-fold runs. This is standard practice and the training loss trajectory is comparable, but the 12-epoch choice was not validated at this dataset size. The same applies to the HP (20 epochs) and X58 (80 epochs) adapters.
- **Not a defect.** Mention it in the report as an assumption.

### F10 — Validation checks class-column names, not class semantics (informational)
- **Location:** `src/dell_wave4_contract.py:99`.
- **Description:** a member exporting `p0..p9` in a different internal class order would pass. I verified that all three adapters write `p{i}` = softmax column `i` of a head trained with integer labels 0–9, so no current path is affected. The Dell benchmark replay against OOF is the effective semantic check, and it passed (max delta 2.8e-7).

### F11 — Review directory is not git-ignored (informational)
- `tmp/` is not in the main repo's `.gitignore`. Delete this review directory or ignore it before staging anything.

---

## 3. Verified-correct subsystems (what was checked, and what was not)

| Subsystem | Verified | Method | Not verified |
|---|---|---|---|
| Manifest/split/labels | hashes; manifest = split = official `train.csv` labels; no group spans folds; clean 2,985/603/2,382; 2,370 dev groups | T01 | grey-detection threshold itself |
| Final training set | `final_train.csv` = conservative clean set; prefix `ids.csv`, seed 42 and seed 43 `train_ids.csv` identical | T01 | seed 44 (still training) |
| Corrections | 721 accepted: dev-only, same fold and group as source, maps 2↔3 / 5↔6 only | T01 | correctness of corrected labels (still hypotheses) |
| Selection independence | grey (sky level), overlay (NCC) and blank flags do not use labels; review app refuses fold-0 images (log E09) | code and log reading | human review precision |
| Dell final vs research | resize 224 bicubic RGB /255, (x−.5)/.5; frozen stem/bn1/blocks[:-1]; trainable blocks[-1], conv_head, bn2; `m.eval()` (BN stats and drop-path frozen), head in train mode (dropout .3); AdamW groups .001 / 3e-5, wd .01; LR `min(1,ep/2)·(.1+.9·cos)` identical; BF16 autocast training as in research; FP32 inference as in research; clip 5; no label smoothing; fixed epoch 12; D4 prob mean then equal seed mean | line-by-line comparison with `dell_wave2_finetune.py`, `dell_wave3_seed_train.py`, research `config.json` | bitwise reproducibility on XPU |
| Dell provenance | approval SHA chain, `training_approval_sha256`, epoch == 12 required, frozen-prefix digest equal across seeds | code reading | — |
| HP adapter vs HP source | same `AdaptedClassifier`, `prefix`/`tail`, ImageNet mean/std, bicubic 224, C4 `rot90` on normalised tensor, AdamW groups, warm-up and cosine `LambdaLR`, accumulation normalisation, clip 1, `seed_all(seed+ep+1000)`, epoch 20, C4 prob mean | comparison with `hp_wave3_train.py`, `hp_wave2.py`, `hp_wave2_train.py` | not executed (native HP environment) |
| X58 adapter vs X58 source | same preprocessing (noise-norm, asinh /3, 2×2 box), augment (D4 + shift 8), AdamW .002 / 1e-4, `lr_at` warm-up 3 epochs, effective 64 / micro 16, smoothing .1, epoch 80, last checkpoint (not `best.pt`) | comparison with `train.py`, `predict_release.py`, `symmetry.py` | not executed |
| Rotation maths | `view` = D4 (8 distinct, closed, identity, C4 subgroup); HP replay ordering spans the same set; orbit-averaged probabilities invariant (≤1.5e-8); logit ≠ prob averaging (1.1e-4) | T03 | — |
| X58 Shared C4 | 584,170 params; eval-mode C4 invariance 7e-9; train-mode BN invariance 1.5e-7 (orbit in one BN batch); **not** reflection-invariant (by design) | T03 | — |
| Group C4 CNN | features equivariant, `f(rx)[g] = rot(f(x)[g−1])` (6e-7); logits C4-invariant (3e-8) at even sizes; invariance breaks when a pooling stage sees odd size (66 px: 3.8e-5) — 128 px input is safe | T03 | not used in any candidate |
| Validator/merger | 22 negative fixtures rejected; shuffled rows realigned; weighted sum exact; argmax; F1 matches sklearn; partial, tampered, wrong-scope and wrong-weight inputs rejected | T04 | real test scope (not run, by design) |
| Metrics/statistics | weighted/macro F1, group bootstrap (resamples groups, paired), ECE-15 (bin edges correct), NLL all reproduced | T05 | — |
| Historical test path (nb 08) | test rows follow `sample_submission`; image cache built from the same table; submission re-indexed to the template; same `preprocess` for val/test | code reading | test images (not authorised) |

---

## 4. Scientific assessment

### Supported conclusions
- **Last-stage adaptation beats frozen features** for EfficientNet (+0.083 pooled, CI excludes 0, all 4 folds).
- **D4 probability averaging helps the EfficientNet image model** (+0.027 [0.014, 0.039]) and improves NLL and ECE. T03 confirms the averaging is mathematically exact.
- **Adapted DINOv2-B (fixed epoch 20) is the strongest single member** (0.7728; seed 43: 0.7731). The two seeds agree closely.
- **HP70/Dell30 > HP alone.** The team called this "inconclusive" because the 95% CI is [−0.0004, 0.0162]. My additional evidence: (i) nested leave-one-fold-out selection over the exact 22-arm grid picks HP70/Dell30 in **4/4 folds**, with **zero** selection optimism (T05c); (ii) the gain is positive in **every fold** (+0.0008, +0.0101, +0.0166, +0.0045). Conclusion: a small, consistent gain whose size is uncertain (≈0.004–0.012).
- **The conservative clean training policy is justified.** Corrected greys did not improve clean F1 (+0.015, CI crosses 0) and harmed synthetic-photometry robustness. Overlays are absent from the test set and only about 2.75% of test images are grey. Back-of-envelope: even the large real-grey diagnostic gain of the corrected arm (+0.139) would move overall weighted F1 by only about 0.0275 × 0.139 ≈ +0.004, and only *if* test grey labels follow the corrected convention. If they follow the swapped convention, the sign flips. The decision has a small expected effect either way.
- **Fixed-epoch policies remove checkpoint-selection optimism** for Dell, HP-W3 and X58 (last checkpoints verified in code).

### Promising but inconclusive
- HP+X58(+Dell) three-family ensemble (fold 4 only, and selection-contaminated: F02).
- HP two-block adaptation (0.79998 on fold 4 only, the same screening fold).
- Physical morphology as a third member after adaptation (HP80/Dell10/phys10: +0.0059, CI excludes 0 but within grid selection; best calibration, ECE 0.014).
- Additional Dell seeds (+0.004, CI crosses 0).

### Unsupported or overstated
- "Fold-4 HP+X58+Dell 0.8078" as evidence of a **0.025 gain** (F02).
- Any statement or implication that grey copies never cross folds (F01). It is true for clean images only.
- Implicit expectation that development OOF ≈ public score. Historically the clean validation proxy over-estimated public F1 by 0.046 (HGB) and 0.079 (CNN), and no mechanism has been shown that would make the gap smaller now.

### Historical generalization gap (0.7454 clean outer → 0.6661 public)
- **Concrete software bug:** none found in the notebook 08 test path (ID ordering, preprocessing, TTA and ensembling are consistent with validation).
- **Label shift:** re-weighting the HP OOF to training-derived priors moves weighted F1 between 0.7515 (uniform prior) and 0.7872 (all-4,328-label prior); Dell moves between 0.688 and 0.729 (T05e). Prior shift of this order explains at most about 0.02–0.03, not 0.08.
- **Grey test images:** 2.75% of test; bounded effect ≤ about 0.03 even in the worst case.
- **Validation selection on fold 0:** fold 0 was reused for E12–E15 decisions. The plausible optimism is about 0.01, not 0.08.
- **Overconfidence:** affects NLL, not argmax F1.
- **Unexplained remainder:** about 0.04–0.06, consistent with genuine train→test covariate shift (e.g. photometric or source-population differences) that cannot be measured without inspecting test images. The research log recorded a shifted *predicted* class mix on test (class 7: 18.6%). The clean training prior for class 7 is 14.8%, so the shift is smaller than the "vs 11.0%" comparison in the log implies, because that figure uses the full set including grey duplicates.
- **Practical implication:** expect the public score of any current candidate to sit several points below its development OOF.

### Methodological limitations
- Bootstrap intervals are conditional on the fitted models (no retraining variance) and are not adjusted for about 20 compared arms. T05c partly addresses the selection concern for the Wave-4 grid.
- With n≈2,382 (pooled) or 603 (fold), differences below about 0.01 are not resolvable. The team's own +0.005 gate is close to that resolution.
- The fold-0 "outer" set is not pristine, as the team already acknowledges.
- Seed variance was estimated from three seeds (Dell SD 0.0007), which is too few to bound tail behaviour. It is nevertheless much smaller than the fold-to-fold SD (0.021), so fold sampling dominates uncertainty.

---

## 5. Research recommendations (at most five, ranked)

None of these has been run. Expected effects are hypotheses.

1. **Per-member temperature scaling before weighted fusion** (high value/cost). Dell is badly overconfident (NLL 0.977 vs HP 0.727) and fusion averages probabilities, so the effective member weights are distorted. Fit one temperature per member *inside* leave-one-fold-out on the existing OOF probabilities, then re-run the fixed grid nested as in T05c. CPU-only, minutes, no new training. Success criterion: nested weighted F1 > 0.7809 with positive per-fold deltas.
2. **Weighted-F1 decision rule / class-bias correction** (medium value, minutes). Class 0 recall is 0.27 (HP). Learn ten additive logit biases by nested CV on OOF to maximise weighted F1. Report it only if it is positive on all folds, because the expected gain is small and overfitting risk is real.
3. **Complete the X58 fold-3 run and HP seed 44, then evaluate the predeclared three-family grid with the nested procedure of T05c** (high value, already planned). This is the only way to turn F02 into evidence.
4. **Distil the HP ensemble into the X58 Shared C4 CNN** (medium value, moderate cost). Use *out-of-fold* teacher probabilities as soft targets, never in-sample teacher outputs. Increases diversity and robustness of the cheapest member; justified by the X58/HP complementarity seen on fold 4. Evaluate on complete OOF only.
5. **Grey-specialist routing** (low value). Route the ~2.75% grey test images to a corrected-grey model. Expected weighted-F1 change ≤ ±0.005 (sign unknown, see §4), so do this only if the instructors clarify the grey label convention. Do not probe it with the leaderboard.

---

## 6. Verification report

Environment: main repo `.venv` via `uv run --locked --no-sync` (no sync), Python 3.12, torch 2.14.1+xpu (CPU only), scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1; `nice -n 19`, `OMP_NUM_THREADS=2`. Commands were run from the main repo root with `W=../AN2DL-Challenge-2026-dell-modern-cnn-hybrid`. Full outputs are in `artifacts/`.

| ID | Command | Result |
|---|---|---|
| T01 | `uv run --locked --no-sync python -I tmp/claude-independent-review/tests/t01_data_integrity.py $W` | All invariants true (hashes, labels = official, max folds/group = 1, 2985/603/2382, 2370 groups, final_train = clean, prefix and seed IDs = final_train, corrections dev-only same fold/group). 9 multi-clean groups, 6 with conflicting labels (F05); 50 grey singletons. `artifacts/t01_output.json` |
| T02 | `... t02_cross_fold_duplicates.py $W tmp/claude-independent-review/artifacts` (≈23 s) | Known duplicates ≥ 0.971 (p01 0.978); cross-group p99.99 = 0.940; 76 cross-group pairs ≥ p01 (min 0.9805), all clean↔grey with swapped labels, 59 cross-fold, 0 clean↔clean; none in the 721 corrections. `artifacts/t02_*` (F01) |
| T03 | `... t03_rotation_invariance.py $W outputs/runs/dell/wave4/final_gate/x58_native_fold4/src/x58` | All group and invariance properties hold (values in §3). `artifacts/t03_output.json` |
| T04 | `... t04_submission_pipeline.py $W <abs-scratch>` | Valid file accepted; 8/8 validator and 7/7 probability negatives rejected; merger exact (max diff 0.0), 7/7 merger negatives rejected. Scratch with fabricated data deleted afterwards. `artifacts/t04_output.json` |
| T05 | `... t05_statistics.py $W` | Reproduced 0.718537 / 0.772774 / 0.780907; pooled ≈ fold mean; nested selection 4/4 → HP70/Dell30, optimism 0.000; bootstrap CI [−0.0004, 0.0162] (team: [−0.0003, 0.0167]); per-fold deltas all positive; label-shift table; ECE 0.0563, NLL 0.7273 match. `artifacts/t05_output.json` |

**Clean groups with more than one clean member (F05):** groups 125, 279, 337, 466, 692, 787, 875, 1059 and 1488. Of these, 125 (2/0), 279 (7/9), 466 (8/9), 787 (9/9/8), 875 (2/6) and 1059 (8/9/8/8) have conflicting labels.

**Limitations of this review**
- No training was re-run.
- HP and X58 adapters were checked by source comparison only.
- The duplicate scan is D4-invariant but not shift- or scale-invariant, so missed pairs with large crops or offsets would not be found. Detecting 76 extra pairs shows the method is sensitive, not that it is complete.
- The instructor logbook was **not** checked in this session; check it for current clarifications before final submission.
- Course retrieval (RAG) was not consulted, because the audit concerns this project's own code and statistics.

---

## Errata (added 2026-11-25 after the targeted follow-up review)

The text above is kept unchanged for traceability. Where it conflicts with this section, this section takes precedence. Details and evidence: `DUPLICATE_DETECTION_REVIEW.md` and `STATISTICAL_CLARIFICATION.md`.

1. **F01 root cause.** My hypothesis that noise in the DoG σ 1.5 verifier caused the misses is **refuted**. The original pipeline reproduces the manifest grouping exactly (T06). All 76 misses were **retrieval** failures: the partner was outside the top-10 candidates (rank 10–270) in a linear-intensity thumbnail space. The verifier would have accepted all 76 (band 0.709–0.918). Exhaustive retrieval finds **80** missed clean↔grey links (62 cross-fold), not 76. It also reveals **71 false-positive overlay-only groups** (230 images).
2. **F05.** Three of the six conflicting clean groups (125, 279, 875) are **genuine duplicates with conflicting labels**, not false positives. Groups 466, 787 and 1059 are false-positive edge-on chains.
3. **§1 and §4, HP70/Dell30.** "Zero selection optimism" holds only within the 22-arm Wave-4 grid with the HP inference policy fixed. Over a 75-arm family that includes the HP-policy choice, meta-level LOFO optimism is **0.0072** (LOFO 0.7756 vs hindsight 0.7828). The LOFO estimate still exceeds HP alone by about 0.003. Meta-level CV over existing OOF is **not** nested cross-fitting: base models for other folds were trained on the evaluation fold. Four positive folds out of four is suggestive only (sign test p = 0.0625). HP70/Dell30 remains a reasonable low-risk choice, **not a demonstrated improvement**.
4. **§4, grey policy.** "≈ 0.004 / ≤ ±0.005" was a heuristic product of two uncertain numbers, not a bound. Empirically, the full swing between the two label conventions is ≈ the grey fraction, **≈ 0.027 (0.021–0.036)** weighted F1. A loose proven worst case is about 4× the grey fraction. "Bounded effect ≤ about 0.03" in the gap analysis is an empirical sensitivity, not a bound.
