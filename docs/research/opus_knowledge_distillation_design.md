# Knowledge distillation: adapted DINOv2 → Shared C4 CNN — experimental design

Status: **design only**; nothing trained. Intended for later execution on the X58 (student) with teacher outputs produced on the HP.

## 1. Motivation (with the evidence it rests on)

| | Teacher: HP DINOv2-B/14, last block + CLS, C4 | Student: X58 Shared C4 CNN |
|---|---|---|
| Development OOF weighted F1 | 0.774 (3 seeds), 0.773 (seed 42) | 0.737 (complete 4-fold, seed 42) |
| Parameters / input | ≈86 M, 224 px, ImageNet normalisation | 0.58 M, 128 px, noise-normalised asinh |
| Invariance | approximate (C4 TTA averaging) | exact C4 invariance by construction |
| Measured fit cost per fold | ≈465 s (GTX 1050, cached prefix, 970 MiB) | ≈1,850 s (GTX 1050 Ti, 80 epochs, 1.2 GiB) |

Per-class evidence (`MODEL_ERROR_COMPLEMENTARITY.md`):
- the student matches the teacher on smooth and spiral-tightness classes;
- it is clearly worse on edge-on bulge/no-bulge (−0.10 F1 each), cigar and disturbed.

That is the concrete, testable hypothesis: **soft targets transfer the teacher's edge-on and cigar distinctions to the small invariant model.**

## 2. Objective

For student logits s and teacher probabilities, with temperature T and weight α:

`L_student = (1 − α) · CE(y, softmax(s)) + α · T² · KL( p_teacher^T ‖ p_student^T )`

where p_student^T = softmax(s / T), and KL(p ‖ q) = Σ_c p_c (log p_c − log q_c).

- **Implementation:** `F.kl_div(log_softmax(s/T), p_teacher_T, reduction='batchmean') * T**2`. The input is student log-probabilities; the target is teacher probabilities.
- **Soft targets:** a higher T flattens both distributions and exposes the teacher's *dark knowledge*, i.e. the relative probabilities of wrong classes. Example: "this loose spiral looks somewhat tight, not merging". That is exactly the ambiguous 6/7 and 8/9 structure found in the error analysis.
- **Why T²:** the gradient of the soft term w.r.t. the student logits is (1/T)(p_s^T − p_t^T). For large T this is ≈ (1/T²)(s − t)/N_c, so it shrinks as 1/T². Multiplying by T² keeps the soft term's gradient magnitude roughly constant across temperatures. α then has the same meaning whatever T is chosen (Hinton et al., 2015).
- **Teacher frozen:** teacher outputs are precomputed and stored. No gradient reaches the teacher, and no teacher updates happen during student training.
- **Hard labels retained:** (1 − α) CE keeps the student anchored to the supplied labels. Keep the student's existing label smoothing (0.1) in the CE term so arm 1 differs from the KD arms *only* by the KD term.
- **Fixed a priori:** T = 4, α = 0.7 (standard values; **not tuned on these folds**). One secondary configuration, T = 2, α = 0.5, only if compute allows, and reported as secondary.

## 3. Rotation consistency between teacher and student

- The student is exactly C4-invariant and is trained with D4 + ±8 px shift augmentation. Its target must therefore be invariant too. Otherwise the student is asked to give different outputs for inputs it must treat identically.
- **Rotation-aware target:** p_teacher^T(x) = mean over the 8 D4 views v of softmax(t_v(x) / T), with t_v the teacher logits on view v. The teacher already exports per-view C4 logits and reflected C4 logits (`inference/fold*/logits.npz`: `c4`, `reflected_c4`), so tempered D4 targets can be computed **for any T from stored logits**, without new teacher inference.
- Teacher views use the teacher's own preprocessing (224 px, ImageNet mean/std), and student views use 128 px asinh. Rotating by 90° commutes with both resizing pipelines (square images), so "view v" denotes the same geometric transform for both.
- The ±8 px shift has no teacher counterpart. Use the unshifted target; the teacher is approximately shift-tolerant (global CLS pooling). State this approximation.
- **Ordinary logit distillation (arm 2)** instead uses only the identity-view teacher logits, softmax(t_0 / T). Comparing arm 2 with arm 3 isolates the value of invariant targets.

## 4. Leakage: fold-safe teacher construction

### 4.1 Why existing OOF teacher predictions are not safe

The existing HP OOF probability for an image in fold j comes from a teacher trained on folds {1, 2, 3, 4} \ {j}. When the student is trained for outer evaluation fold k (training folds ≠ k) and uses these OOF targets on its training images in fold j ≠ k, that teacher **was trained on fold k**, the student's evaluation fold. Fold-k labels thus shape the student's training targets. This is indirect leakage that inflates the student's fold-k score.

### 4.2 Nested cross-fitting protocol (development)

For each outer fold k ∈ {1, 2, 3, 4}:
1. Inner folds J_k = {1, 2, 3, 4} \ {k}.
2. For each inner fold j ∈ J_k, train teacher T_{k,j} on folds J_k \ {j} (two folds, ≈1,190 images) with exactly the HP-W3 recipe: one block, CLS, 20 fixed epochs, seed 42. Export its per-view C4 + reflected logits on fold j.
3. The union over j gives soft targets for every student training image of outer fold k, produced by teachers that **never saw fold k and never saw the target image's own duplicate group** (groups lie within one fold).
4. Train the student on folds J_k with those targets; evaluate on fold k with the student only.

Properties:
- Each student training image's target comes from a teacher that did not train on that image (no memorised in-sample targets).
- No teacher saw the evaluation fold.
- Fold 0 is never touched.

Cost: 4 × 3 = **12 teacher fits** on two folds each, ≈ 12 × 0.66 × 465 s ≈ **62 min on the HP** (cached frozen prefix; no new prefix extraction because the C4 prefix cache for folds 1–4 exists). Logit exports are a few seconds each.

Guard tests to add before running (extend `equivalence_wave5/`-style checks):
- teacher training IDs ∩ student evaluation fold = ∅;
- teacher training IDs ∩ the target image's v1 group = ∅;
- every student training image has exactly one target;
- target hash recorded in the student config.

### 4.3 Final (competition) model, only if the development result justifies it

Cross-fit teachers over all 2,985 conservative-clean images with the 5 v1 folds (fold 0 included, as for every approved final fit): 5 teacher fits ≈ 40 min. Each image's target comes from the teacher that did not see its fold. Then fit the student on all 2,985 images. This needs the usual explicit team authorisation and hash-pinned configuration.

## 5. Arms and comparison

| Arm | Description | Additional cost (dev, 4 folds) | Scientific value |
|---|---|---|---|
| 1 | Hard-label Shared C4 baseline (α = 0), **re-run with the KD code path** to prove α = 0 reproduces the existing recipe | 4 × 31 min ≈ 2.1 h | control. If the α = 0 path matches the existing OOF bit-for-bit on CPU replay, the existing 0.737 OOF can serve instead and save 2 h |
| 2 | Ordinary logit KD (identity-view teacher, T = 4, α = 0.7) | 2.1 h + teachers | value of soft targets |
| 3 | **Rotation-aware probability KD** (D4-averaged tempered teacher probabilities) — **primary** | 2.1 h (teachers shared with arm 2) | value of invariant targets; main hypothesis |
| 4 | Arm 3 + clean–grey consistency: teacher(clean twin) → student(grey copy) KL on Wave-5 `pairs_v1` training-fold pairs | 2.1 h × ~1.25 | only if Wave 5 shows a clean-OOF consistency gain; otherwise skip |

**Total:** about 6.5–9 h of X58 GPU time plus about 1 h of HP time, all CPU-light for the Dell.

**Predeclared analysis:**
- Primary contrast: arm 3 − arm 1 on complete 4-fold OOF weighted F1, with a paired group bootstrap (2,000 reps).
- Secondary contrasts: arm 2 − arm 1 and arm 3 − arm 2; per-class F1 for 4, 8 and 9 (the hypothesis classes); macro F1 (10-label contract); NLL/ECE (KD usually improves calibration); student inference cost vs teacher.
- One seed per arm for screening, plus a second seed for arms 1 and 3 if the primary gain is ≥ 0.01. Report seed spread.
- No fold-4 screening shortcut, so the screening-fold reuse problem of earlier waves does not arise.

**Success criterion (predeclared):**
- arm 3 ≥ arm 1 + 0.01 weighted F1 with macro non-decreasing, and edge-on (8/9) F1 improving;
- otherwise report as negative or inconclusive.

Even a positive result means "a 150× smaller invariant model recovers X% of the teacher's advantage". It does **not** mean it beats the teacher.

## 6. Risks and limitations

- Teachers trained on two folds (≈1,190 images) are weaker than the 3-fold teachers behind the existing OOF (expected ≈ 0.74–0.76 rather than 0.77). Soft targets are therefore slightly noisier than in deployment. This is conservative for development.
- The 12 consensus-confident disagreements (`MODEL_ERROR_COMPLEMENTARITY.md` §6) receive teacher targets that disagree with their labels. With α = 0.7 the student partly follows the teacher, so report results with and without these images.
- Distillation adds a teacher-dependence to reproducibility: store teacher logits with hashes and teacher checkpoint SHA-256 values.
- No external data or astronomy-specific weights are involved. The teacher is a general-purpose DINOv2 adapted only on competition training images.
