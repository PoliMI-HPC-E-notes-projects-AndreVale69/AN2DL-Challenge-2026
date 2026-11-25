# Dell independent submission v1 — independent assessment

Date: 2026-11-25. Artifact: `AN2DL-Challenge-2026-dell-modern-cnn-hybrid/outputs/runs/dell/independent_submission_v1/` (read-only).
Verifier: `tests/t12_dell_submission_v1_verify.py` → `artifacts/t12_output.json`. Inventory hashes: `REPRODUCIBILITY_INVENTORY.md`.

Only file hashes and structural invariants were examined. No individual prediction, class count or class distribution of the competition outputs was inspected or printed. The public score (0.7074) is used here only to describe the outcome, never to tune anything.

## 1. Integrity verification — all checks pass

| Check | Result |
|---|---|
| `completion_report.json` status | `READY_FOR_MANUAL_SUBMISSION`, `no_upload: true`, `outer_evaluation: false` |
| 27 file hashes in the completion report vs current bytes | **27/27 match** |
| Approval chain | test authorization → training authorization `c8cbd7a3…`; training manifest `48439e70…` identical in both approvals and in every seed config |
| Pinned scripts (`script_sha256`, 8 files) vs current source | **8/8 unchanged** since the run; test approval pins equal training pins |
| Pretrained weights | `tf_efficientnetv2_s.in1k` SHA `b8a4b546…` = approved |
| Training | seeds 42/43/44: epoch 12, 12 history rows, final LR factor 0.1, frozen prefix unchanged, BF16 on XPU, batch 16, **one shared prefix cache** `ad51b327…`; checkpoint SHA = `training_complete.json` for each seed; final training loss 0.0075 / 0.0092 / 0.0093 |
| Training data | `final_train.csv` = conservative-clean set from manifest/split v1 (2,985 rows, v1 hashes verified) |
| Submission structure | header `id,label`; 14,736 rows; ids unique and in official template order; integer labels in [0, 9]; template SHA = approved |
| Probabilities | p0..p9 in order; finite; non-negative; max row-sum error 3.0e-7; argmax = submitted label for every row; merged = Dell member exactly (weight 1.0); per-seed array (3, 14,736, 10), seeds [42, 43, 44], mean = merged to 3.5e-7 |
| Validator report | valid, 14,736 rows, SHA matches the submission file, `uploaded: false` |

**Not verifiable locally:**
- That the file uploaded to Kaggle is byte-identical to `validated_candidate/submission.csv` (SHA `c7106c90…`). Record the uploaded filename and timestamp next to this SHA in the research log. Kaggle shows the filename and date for each submission.
- Library versions are **not** recorded inside the run configs (only device and precision). They are recoverable from `uv.lock` and `direct_deps` (`ENVIRONMENT_REPRODUCIBILITY_PLAN.md`). Future configs should embed `torch.__version__`, `timm.__version__` and the lock hash.

## 2. Comparing validation-to-Kaggle gaps

| | Historical custom CNN (notebook 08) | Dell EfficientNetV2-S v1 |
|---|---|---|
| Development estimate | **0.7454**: clean *outer* fold 0 only (603 images); evaluated once | **0.718537**: pooled 4-fold OOF over folds 1–4 (2,382 images) |
| Models behind the estimate | 3 seeds trained on folds 1–3 (1,779 images), **best epoch chosen on inner fold 4** | 3 seeds per fold, trained on the 3 other dev folds (~1,790 images), **fixed epoch 12** |
| Model actually submitted | the same three fold-1–3 models | **re-fitted on all 2,985 clean images** (fold 0 included, ~1.67× the data) |
| Selection on the estimate's data | fold 0 reused for several earlier decisions (E12–E15); not pristine | architecture, arm, D4 policy and seed set chosen retrospectively on the same 4-fold OOF |
| Public weighted F1 | 0.6661 | **0.7074** |
| Gap (public − development) | −0.079 | −0.011 |

**Protocol limitation (read this before interpreting the gaps).** The two development numbers are not the same kind of estimate:
- different evaluation images: one 603-image fold vs a pooled 2,382-image OOF;
- different training-set sizes behind them;
- different checkpoint policies (best-epoch vs fixed);
- different selection histories.

The Dell's submitted model is also not the model the OOF evaluated: it was trained on 67% more data. The two "gaps" therefore measure different things, and their difference (≈0.07) is not a controlled measurement of better generalization.

Other sources of variation:
- The public leaderboard is a subset of the test set whose size is not documented in the sources read. Even a 50% subset (~7,400 images) has a sampling SE of roughly 0.005 for weighted F1.
- The comparison between the two public scores is paired (same subset), so its uncertainty is smaller than for an absolute score, but it is still a single draw.

## 3. What the result supports, and what remains hypothesis

**Supported:**
1. The Dell v1 candidate scores **+0.041 public weighted F1 over the historical CNN** (0.7074 vs 0.6661) on the same public subset. This is too large to be plausibly explained by leaderboard sampling noise alone.
2. The 4-fold fixed-schedule OOF estimate (0.7185) was **much closer to the public score** (within 0.011) than the historical single-fold, best-epoch estimate was (0.079). The public score lies inside the Dell's own fold range (fold SD 0.021). The fixed-epoch, pooled-OOF protocol is therefore a more credible predictor *in this instance*. One instance is not a calibration of the protocol.
3. The engineering pipeline (approvals, hashing, validator) produced a correct, reproducible-in-structure submission.

**Plausible, not established:**
- "Transfer learning improved competition generalization." The Dell candidate differs from the historical CNN in at least six factors at once:
  1. ImageNet-pretrained EfficientNetV2-S vs a CNN trained from scratch;
  2. 224 px bicubic RGB [0.5/0.5] vs noise-normalised asinh 128 px input;
  3. fixed 12-epoch last-stage fine-tuning vs 80 epochs from scratch with best-epoch selection;
  4. **2,985 vs 1,779 training images**;
  5. D4 TTA in both, but within different pipelines;
  6. a different model-selection history.

  No controlled ablation separates these. In particular, the training-set size confound alone could account for part of the gain.
- That the smaller gap reflects reduced validation optimism rather than a favourable public subset.
- Any statement about the *private* leaderboard.

**Not supported:**
- Using 0.7074 to rank future candidates or choose ensemble weights. Team policy and the anti-overfitting intent of the public/private split forbid it.
- Extrapolating the gap to other members, e.g. "HP OOF 0.773 ⇒ public ≈ 0.76". Each model family can have a different shift.

## 4. Recommendations

1. Record the uploaded-file SHA, filename and timestamp in `RESEARCH_LOG_DELL.md`.
2. For the report, present the two public scores with the protocol table above and call the improvement **observational**.
3. If the team wants a causal statement about transfer learning or data quantity, the cheapest controlled comparison uses development data only. Re-fit the from-scratch Shared C4 CNN and the Dell model on matched training sets (same folds, same images), then compare on the same pooled OOF. No new leaderboard probes are needed.
4. Add library versions to future run configs.
