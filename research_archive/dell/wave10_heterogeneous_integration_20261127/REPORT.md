# Dell Wave 10 — heterogeneous integration report (2026-11-27)

## Dashboard

### Scientific results (complete strict OOF: 2,104 rows, folds 1–4, manifest `2bca20c6…`, 2,097 source families; paired 95% family bootstrap, 2,000 reps; fold 0 untouched)
| Question | Answer |
|---|---|
| Strongest fully strict standalone | **HP6 0.816131** (macro 0.8034, NLL 0.819); vs HP4 +0.0265 [0.0152, 0.0382], 4/4 folds |
| Strongest predefined strict ensemble (clean) | **B = 0.5 HP6 + 0.5 X58: 0.8244** (+0.0082 [0.0003, 0.0161] vs HP6, 4/4 folds). F (0.6/0.2/0.2 with Dell-perm) 0.8233 is statistically indistinguishable (F−B −0.0011 [−0.0074, +0.0050]) |
| Does HP6 benefit from original Shared C4? | **Yes** — B and C (0.7/0.3: +0.0066 [0.0022, 0.0113], 4/4) supported; NLL 0.819 → 0.56–0.58 |
| Does Dell-perm improve HP6 ensembles? | **Clean: no/weak** (D−DN +0.0010, E−EN +0.0010, null; Astra's post-hoc 0.2-slot +0.0036 [0.0005, 0.0070]). **Robustness: yes** (D−DN permutations +0.0073 [0.0042, 0.0105]; F−B permutations +0.0066 [0.0031, 0.0103]) |
| Does HP4 CLS+radial add information to HP6? | **No** — R1/R2/R3 −0.0030 / −0.0010 / +0.0006, all CIs span 0; error correlation with HP6 0.737 |
| Best clean candidate | B / F tie at 0.8244 on C4 views (B 0.8244 on primary views) |
| Strongest robustness | **F** (clean 0.8244, permutations 0.7754, mixture 0.7817, blur 0.8071) and E (permutations 0.7774, but clean 0.8200) |
| Statistically supported | HP6>HP4; B, C, D, F > HP6 (clean); D, E, F > HP6 on permutations and mixture; Dell-perm > Dell-none for robustness; calibrating components *before* averaging hurts (−0.0167) |
| Exploratory only | X58 robust variants (fold 4): small mild share G3 adds blur robustness (+0.0093 [0.0019, 0.0179]) without clean/class-0 cost; F vs B (post-hoc); logit-mean HP view pooling (+0.0018, n.s.) |

![paired deltas](figures/ensemble_paired_deltas.png)
![robustness](figures/robustness_tradeoff.png)

### Competition candidates (validated, not uploaded)
| Candidate | Formula | Path | Agreement with HP6 test argmax |
|---|---|---|---:|
| **S3 (submit first)** | 0.50 HP6 + 0.25 X58-s42 + 0.25 X58-s43 | `<PROJECT_ROOT>/outputs/runs/dell/wave10_heterogeneous_integration_20261127/competition_candidates/S3/submission.csv` | 95.47% |
| S1 | 0.50 HP6 + 0.50 X58-s42 | `<PROJECT_ROOT>/outputs/runs/dell/wave10_heterogeneous_integration_20261127/competition_candidates/S1/submission.csv` | 94.95% |
| S2 | 0.50 HP6 + 0.50 X58-s43 | `<PROJECT_ROOT>/outputs/runs/dell/wave10_heterogeneous_integration_20261127/competition_candidates/S2/submission.csv` | 95.32% |
| HP6 standalone (unchanged) | — | `<PROJECT_ROOT>/outputs/runs/hp/received_independent_submission_v3_hp6_20261127/validated_candidate/submission.csv` | 100% |

All: 14,736 unique ids in exact sample order, ten-class order, finite/non-negative/normalised (max row error < 1e-6), labels = argmax, Decimal recomputation Δ < 1e-9, byte-for-byte deterministic rebuild (`--verify`), 43/43 HP6 transfer hashes, X58 inputs identical to the 0.8282 predecessor's.

**Why S3 first.** It is the structural B (HP6 + X58 at equal weight), the best-supported predefined ensemble on strict development, and averages the two X58 seeds (lower variance than S1/S2) while keeping the exact structure of the 0.8282 submission with HP4 replaced by HP6 (the HP4→HP6 strict gain is +0.0265; the B4→B gain is +0.0256 [0.0150, 0.0369]). S1/S2 add little information beyond S3 (they agree with S3 on 98.5% of test rows); submit at most one of them only if the team wants a seed-sensitivity reading.

**Development vs final differences.** Strict evidence uses HP6 fold models (1,571–1,589 training rows each) and the strictly retrained X58 seed 43; competition probabilities come from HP6 refit on 2,979 approved rows and the *historical* X58 seed-42/43 fits (Wave 1/2 recipe, different population). There is no strict OOF for X58 seed 42, so S1–S3 are supported by architecture-level complementarity evidence, not by an exact validation of these probability matrices. Public 0.8250 for HP6 standalone is team-reported; no local record confirms the attribution.

### Independent review (GPT-6.2-Astra)
- **Invoked successfully**: `codex exec -m gpt-6.2-astra -c model_reasoning_effort=medium` (Codex CLI 0.172.0); session log confirms model `gpt-6.2-astra`, effort `medium`; 11.5 min, exit 0, workspace-write sandbox confined to `astra_independent_review/work`. 58 commands audited: none touched test data, `train.csv`, submissions or competition probabilities.
- **New evidence**: X58 class-0 failure is mainly an argmax/margin collapse toward class 7 with modestly reduced ranking (AUROC .855 → .81–.83) plus loss of a colour cue (original model: RGB reversal AUROC .578); HP6 ranks the true label second on 249/381 errors; architecture disagreement is a strong error flag (HP6 90.1% correct when HP6/Dell/X58 agree vs 67% / 47.5% with 2 / 3 distinct votes); image proxies (asymmetry, size, SNR, winding) add little beyond model evidence; cross-fitted repairs (class intercepts, colour residuals, winding specialist, learned weights) all fail to beat fixed averaging.
- **Challenged**: the necessity of individual ensemble slots (combined gain better established than each slot); "deeper adaptation will keep helping"; that X58 recognises nothing of class 0 after augmentation; that blur is a necessary cause; that HP4 radial's standalone gain is established (+0.0094, CI spans 0).
- **Reproduced independently by the primary agent** (own code, `astra_independent_review/primary_reproduction.json`): F vs HP6, Dell slot ablation, seed-42 slot, logit pooling, all X58 class-0 AUROC/AP/top-3/destination numbers — all matched.
- Accepted / rejected / deferred: see §7.

### Next actions
| Machine | Next | Stop |
|---|---|---|
| HP | HP6 **permutation-only** training with a class-0 guard (HP6 is already blur-robust: σ1.5 −0.008; permutations −0.051); second HP6 seed | HP4 radial as ensemble member; more depth on current evidence; logit pooling |
| X58 | Low-dose permutation (p = 0.125, no blur) vs 0 / 0.5 with class-0 AUROC/AP/argmax logging; send mild folds 1–3 so Dell can test G3/G4 on complete OOF | Blur-heavy policies; fold-4 class-0 thresholds; colour-wide invariance on original |
| Dell | If authorized: final 3-seed perm fit → F-type robustness candidate (~1 h total incl. inference) | More same-recipe seeds; balanced/JS/broad photometric; learned weights; per-model calibration |

**Is final Dell permutation fitting justified?** Only as a robustness hedge: F matches B on clean development F1 and is better under permutation corruption. The official description emphasises colour distortions and corrupted observations in the telescope data, so a robustness-balanced candidate is scientifically reasonable — but it requires your explicit authorization for final fitting *and* test inference, and it is not expected to raise clean F1. Highest expected value next: HP6 permutation training (largest model, its only big corruption gap) and the second HP6 seed (validates everything above).

---

## 1. Artifacts verified
- HP Wave 5 (`received_wave5_final_20261126`): three complete strict OOFs (HP4, HP4 CLS+radial, HP6); metrics recomputed identically (HP6 0.816131, macro 0.803430, NLL 0.819038, Brier 0.295114, ECE 0.106566, targeted 149 → 121).
- HP6 submission v3: 43/43 transfer hashes; `submission.csv` = argmax of `inference/probabilities.csv`; 2,979-row final population (6 discordant rows / 3 families excluded; 603 fold-0 rows training-only; 272 dev-isolation rows reinstated); 42,544,138 trainable parameters confirmed from the fold checkpoints.
- Dell Wave 9: 27 training runs complete, 0 failed; all six per-seed OOF sets × 9 conditions loaded and aligned; 3-seed means reproduce Wave 9 files (Δ < 1e-6); seed F1 0.700701/0.702969/0.706921 (none), 0.728567/0.721463/0.725579 (perm).
- X58 Wave 5: 583/583 transfer hashes; complete seed-43 strict OOF (17 conditions) 0.731748; fold-4 robust variants match the reported table. Supplemental-report failure diagnosed on X58 (read-only): `postprocess.py` imported the historical `src/x58/wave3/report.py` (sys.path module-name collision) → `IndexError` at import, after the supplemental ensemble step completed. Primary artifacts unaffected; no correction needed because Wave 10 recomputes all metrics.

## 2. Common strict protocol (Stage A) — `protocols/protocol_verification.json`
154 checks, all passed: identical manifest bytes on HP and Dell; X58 manifest semantically equivalent (its `safety_guard` = HP `group`, its `group` = `historical_group`); for every fold and every machine (HP 3 experiments, Dell 6 arm×seed, X58 baseline + 3 robust) the training set equals exactly the other three strict folds and the evaluation set equals the fold, with no source-family overlap; historical embargo (278) disjoint; no fold-0 rows anywhere. Probability definition: class-probability vectors p0..p9 in class order 0–9; HP = C4 softmax mean, Dell clean = D4 8-view mean (corruptions/identity C4), X58 = ordinary inference. Corruption definitions: Dell and X58 use the byte-identical `ps_transforms.py` (`772f0b5a…`) and the same per-id mixture seed (`sha256("psB|mixA|id")`), applied to native 256-px uint8 images before each model's resize; HP predictions generated in Wave 10 with the same module. Registry: `registry/registry.{json,csv}` (20 records, provenance, eligibility).

Evidence classes kept separate: (1) historical development results — not used; (2) historical predictions restricted to strict ids — none used; (3) fully strict retrained predictions — all Stage B–D evidence; (4) final competition predictions — Stage E only.

## 3. Predefined ensembles (Stage B) — `ensemble_results/`
Matrix frozen before evaluation (`configs/primary_ensemble_matrix.json`, sha `59a9714d…`).

| | HP6 | X58 | Dell-perm | wF1 | macro | NLL | ECE | targeted | c0 | c6 | c7 | f1 | f2 | f3 | f4 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1 | | | .8161 | .8034 | .819 | .107 | 121 | .428 | .745 | .695 | .7855 | .8136 | .8299 | .8339 |
| B | .5 | .5 | | **.8244** | .8082 | .579 | .054 | 116 | .439 | .760 | .717 | .8028 | .8190 | .8304 | .8426 |
| C | .7 | .3 | | .8227 | .8078 | .561 | .020 | 121 | .429 | .758 | .707 | .7955 | .8141 | .8390 | .8403 |
| D | .7 | | .3 | .8237 | .8104 | .592 | .037 | 121 | .409 | .758 | .703 | .8024 | .8055 | .8453 | .8398 |
| E | .5 | .25 | .25 | .8200 | .8054 | .552 | .033 | 121 | .400 | .759 | .700 | .8059 | .8087 | .8334 | .8298 |
| F | .6 | .2 | .2 | .8233 | .8092 | .546 | .021 | 120 | .421 | .755 | .704 | .8042 | .8097 | .8429 | .8343 |

HP4-based controls: A4 .7896, B4 .7988 (+.0092 [.0006, .0176]), C4 .7928, D4 .7920, E4 .7966, F4 .7973 (+.0077 [.0003, .0150]). HP6-based ensembles beat their HP4 counterparts by +.023 to +.026 (all CIs exclude 0). Secondary: R1 .8131, R2 .8152, R3 .8168, H1 (HP6+HP4) .8098, DN .8227, EN .8190. Full per-class precision/recall/F1, Brier, agreement and error correlation: `primary_matrix_results.json`, `per_class.csv`, `paired_comparisons.csv`. 22 comparisons, nominal (uncorrected) intervals; "supported" = CI excludes 0 and ≥3/4 folds non-negative. Cost: HP6 4-view ViT-B + X58 small CNN is cheap; adding Dell adds 3 seeds × 8 views of EfficientNetV2-S.

## 4. Complementarity (Stage C) — `complementarity/`
| pair | both ✓ | both ✗ | only 1st | only 2nd | avg fixes | avg breaks | err corr | oracle acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HP6 · X58 | 1441 | 261 | 282 | 120 | 48 | 27 | .459 | .876 |
| HP6 · Dell-perm | 1444 | 267 | 279 | 114 | 49 | 51 | .473 | .873 |
| HP6 · HP4 | 1620 | 333 | 103 | 48 | 26 | 38 | .774 | .842 |
| HP6 · HP4-radial | 1620 | 313 | 103 | 68 | 35 | 40 | .737 | .851 |
| X58 · Dell-perm | 1350 | 335 | 211 | 208 | 165 | 88 | .481 | .841 |
| Dell-perm seeds (mean of 3 pairs) | ~1444 | ~472 | ~97 | ~92 | ~53 | ~43 | .772 | .776 |
- HP6 and X58 are complementary; Dell is equally decorrelated but 50/50 averaging with HP6 is net neutral (Dell's errors are more often confident).
- Classes 0/6/7: X58 corrects 6/13/42 HP6 errors on true 0/6/7 but breaks 35/28/55; net averaging effect −2/+1/+10. Class 0 is not fixed by any partner: B rescues none of HP6's class-0 misses net.
- HP4 → HP6: fixed 103, introduced 48, persistent 333 (persistent class 0: 76, class 7: 91).
- Confidence: HP6 wrong predictions still average confidence .807 (181 errors ≥ .9); X58 only 18 such errors — HP6 is overconfident, X58 underconfident.
- Disagreement flags ambiguity: when HP6/X58/Dell agree (1,424 rows) B is 90.1% correct; otherwise 67.8%.
- Oracle (uses ground-truth labels; **diagnostic only, not deployable**): HP6+X58 .876, HP6+X58+Dell .898, +radial .906 vs HP6 .819.
- Per-fold, per-confidence-bin and per-morphological-group (a priori from the official class descriptions: {0,1}, {2,3,4}, {5,6,7}, {8,9}) tables in `complementarity/*.csv`.

## 5. Robustness (Stage D) — `robustness_results/`
HP6/HP4 corruption predictions generated by inference only (8 fold checkpoints × 9 conditions, 72 runs, ~45–50 s each on XPU, SDPA math attention); identity replay gate passed on every fold (max logit Δ ≤ 1.4e-4, 100% argmax agreement). Matrix frozen (`configs/robustness_matrix.json`, `e4aab10c…`).

| standalone | clean C4 | perm mean | blur 1.5 | mixture |
|---|---:|---:|---:|---:|
| HP6 | .8161 | .7649 | .8082 | .7730 |
| HP4 | .7896 | .7477 | .7779 | .7594 |
| X58 | .7317 | .5711 | .4200 | .5810 |
| Dell-perm 3-seed (C4) | .7340 | .7141 | .5997 | .7010 |
| Dell-none 3-seed (C4) | .7103 | .5804 | .5740 | .6200 |

| ensemble | clean | perm mean | perm worst | blur 1.5 | mixture | mixture NLL |
|---|---:|---:|---:|---:|---:|---:|
| A | .8161 | .7649 | .7512 | .8082 | .7730 | 1.012 |
| B | .8244 | .7687 | .7535 | .8000 | .7756 | .796 |
| C | .8227 | .7688 | .7547 | .8060 | .7764 | .744 |
| D | .8236 | .7737 | .7613 | .8038 | .7808 | .690 |
| E | .8200 | .7774 | .7606 | .8062 | .7816 | .684 |
| F | .8244 | .7754 | .7595 | .8071 | .7817 | .674 |
Supported vs A: D/E/F on permutations (pooled +.0086/+.0123/+.0102) and mixture (+.0078/+.0086/+.0087); B on neither, and B trends worse on blur (−.0081 [−.0171, +.0002]). Dell-perm vs Dell-none inside ensembles: permutations +.0073/+.0083 (supported), clean null. Fold-4 X58 robust candidates: `fold4_exploratory_summary.csv` (G3 = .4 original + .1 mild keeps clean .8427 and class-0 F1 .407 while raising blur .823 → .833); not complete OOF evidence.

## 6. Calibration and learned integration (Stage H) — `calibration/nested_calibration.json`
Leave-one-fold-out: temperature and simplex weights (step .1) fitted on three folds' OOF rows, applied to the untouched fourth. Temperatures stable: HP6 2.07–2.21, X58 0.80–0.83, Dell 1.31–1.38. Temperature preserves standalone argmax (verified) but changes ensemble votes: calibrated-B −.0167 [−.0249, −.0084]; calibrated C/D/E/F −.005 to +.001 (n.s.). Learned weights (F1- or NLL-selected, raw or calibrated) .8175–.8243, never above fixed B. **Retain fixed raw-probability averaging; learned integration rejected.** Better NLL/ECE did not imply better F1.

## 7. Astra recommendations — disposition
| Astra recommendation / claim | Disposition | Reason |
|---|---|---|
| Retain HP6 anchor + X58 + Dell-perm (F) | **Accepted (robustness)**, with disagreement on clean headline | F = B on clean; F better on permutations (Stage D) |
| Dell-perm slot necessary (+.0036) | **Partially accepted** | Reproduced; null at predefined .3/.25 slots → weak clean evidence; robustness benefit strong |
| HP: second HP6 seed (rank 1) | **Accepted → HP handoff** | All heterogeneous evidence rests on one HP6 seed |
| X58: low-dose permutation p = .125, no blur (rank 2) | **Accepted → X58 handoff** | Mechanism evidence: colour cue + margin collapse; distinct from tested policies |
| Dell: evaluate frozen blend on matched corruptions; no extra seeds (rank 3) | **Accepted and executed** in Stage D | Complete HP6 corruption OOF produced |
| HP: blinded human review / context readout (rank 4) | **Deferred** | Needs human reviewers; galleries delivered |
| Logit-mean HP view pooling | **Rejected** | +.0018, CI spans 0, fold 1 negative, NLL worse |
| Class intercepts / colour residual / winding specialist / learned pools | **Rejected (agree with Astra's negatives)** | All below fixed averaging under cross-fitting |
Disagreements: `reports/disagreements.json`. Astra outputs: `astra_independent_review/work/` (report, 37 CSVs, 5 galleries, scripts, `reproduce.md`); exact prompt `astra_prompt.md` (sha in `prompt_sha256.txt`), invocation `invoke.sh`, full event stream `astra_events.jsonl`.

## 8. Dell final training preparation (Stage F) — `dell_final_training_preparation/`
`final_fit.py` imports the unchanged Wave 9 engine (sha-checked) and adds only final-population plumbing; qualification passed on XPU (frozen prefix `97b6e8b1…` = Wave 5/9; one real optimizer step; frozen/BN hashes preserved; no fold-0 or test pixels read). `cache`/`train`/`infer` refuse without `authorization_final_fit.json` / `authorization_test_inference.json` (verified). Commands, costs, expected structure and the fold-0 population decision: `README.md`.

## 9. Limitations
Single seed for HP6 and X58 strict models; intervals are conditional on fitted models, nominal and uncorrected for ~40 comparisons; the development set has been inspected repeatedly across waves, so small differences (B vs F, C vs D) should not be ranked. Fold-4 X58 robust evidence has 35 class-0 positives. Synthetic corruptions are specified perturbations, not a model of the test distribution (test statistics were not used). Competition candidates combine final models whose exact matrices have no strict OOF validation. The live instructor logbook and the Kaggle Data/Rules tabs were not re-checked in this session.

## 10. Integrity
No training was run (inference only on strict development folds), no test images were read except via already-delivered probability matrices in Stage E, no labels were changed, no Kaggle upload, no commits or pushes. All earlier deliveries preserved (read-only). Hashes: `SHA256SUMS`. Reproduction: `reproduce.md`.
