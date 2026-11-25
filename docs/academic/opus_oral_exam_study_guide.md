# Oral-exam study guide — Al Dente Layers, AN2DL 2026/27

**Purpose:** the oral multiplies the challenge grade by α ∈ [0,1] (intro slides p.16–17). The logbook (25/11) asks you to explain *why every line is there*. This guide links each concept to **our code**.

**Labels:**
- **[C]** = covered in indexed course material (citation given: file, PDF page or notebook cell).
- **[R]** = additional research concept used in our project, not found in the indexed course corpus. Expect "why did you go beyond the course?" questions on these.

Code paths refer to the Dell worktree `src/` unless stated. HP and X58 code are transferred copies under `outputs/runs/dell/wave4/final_gate/*/src`.

Each topic has six points: **Concept · Where we use it · Why · Math · Limits · Likely question.**

---

## A. Training fundamentals

### 1. Supervised classification and cross-entropy [C]
- **Concept:** learn p(y | x) over 10 classes by minimising the negative log-likelihood of the labels.
- **Where:** every model. `F.cross_entropy(logits, y)` in `dell_wave2_finetune.py`, `dell_submit_v1_native.py:55`, HP `hp_wave3_train.py`, X58 `train.py` (with `label_smoothing=0.1`).
- **Why:** proper scoring rule; the softmax output is the probability we average in TTA and ensembles.
- **Math:** CE = −log softmax(z)_y = −z_y + log Σ_c e^{z_c}. With label smoothing ε, the target is (1−ε)·onehot + ε/10.
- **Limits:** optimises likelihood, not weighted F1; the argmax decision is not F1-optimal for rare classes (class 0 recall 0.28).
- **Q:** "Why does X58 use label smoothing and the others don't, and what does it do to confidence?" (It caps confidence; we saw almost no ≥ 0.9 X58 errors.)

### 2. Backpropagation and frozen layers [C]
- **Concept:** reverse-mode chain rule through the computation graph.
- **Where:** `prefix`/`tail` split (`dell_wave2_finetune.py:28-29`). Gradients flow only through `tail` (last block group, `conv_head`, `bn2`, head). The prefix is computed once and cached (`dell_submit_v1_cache.py`). HP: earlier ViT blocks run under `torch.no_grad()` (`hp_wave2.prefix`).
- **Why:** with frozen weights, `prefix(x)` is a fixed function of the input. Caching it is mathematically exact and makes each epoch much cheaper, because the frozen layers run once instead of every epoch. The speed-up factor was not measured separately. It remains exact only while weights and the input pipeline are unchanged, which is why we hash both.
- **Math:** ∂L/∂θ_tail needs only activations at the tail input z = prefix(x); ∂L/∂θ_prefix is never computed.
- **Limits:** no input-space augmentation is possible after caching, unless each augmented view is cached separately (Wave 3/5 cache 8 D4 views).
- **Q:** "Why is your cache not an approximation?" (Equivalence test: `tail(prefix(x)) == m(x)` exactly, `equivalence/golden/MANIFEST.json`.)

### 3. AdamW [C: Lab 2 *Overfitting and Regularisation*, cells 48–50]
- **Where:** all trainers. Dell: head lr 1e-3, backbone 3e-5, wd 0.01 (two parameter groups). HP: block 3e-5, head 1e-3. X58: lr 2e-3, wd 1e-4.
- **Why:** adaptive steps; decoupled weight decay regularises independently of gradient scale. Different learning rates protect pretrained weights (slides 08 p.122: lower learning rates when fine-tuning).
- **Math:** m_t = β₁m + (1−β₁)g; v_t = β₂v + (1−β₂)g²; w ← (1 − αλ)w − α·m̂/(√v̂ + ε).
- **Limits:** weight decay also hits BN affine and bias parameters in our groups (common, but a choice).
- **Q:** "Difference between Adam + L2 and AdamW?"

### 4. Learning-rate schedules [C: lab notebooks; schedule formulas are ours]
- **Where:** three *different* schedules, covered by the equivalence tests:
  - Dell, epoch-wise: f(e) = min(1, e/2)·(0.1 + 0.9·½(1 + cos(π(e−1)/11))), floor 0.1, per epoch.
  - HP, step-wise: linear warm-up for 2 epochs, then cosine to 0.
  - X58: step-wise warm-up for 3 epochs, then cosine to 0 (`train.lr_at`).
- **Why:** warm-up avoids large early steps on a freshly initialised head; cosine anneals to a flat minimum. Most of X58's gain arrives while the LR decays (research log E15).
- **Limits:** the epoch count was validated on ~1,790 images and reused for 2,985 in final fits (1.7× more steps).
- **Q:** "Your Dell factor in epoch 1 is 0.5 — why?" (Warm-up term e/2.)

### 5. Regularisation [C: slides 03 p.12–13; Lab 2]
- **Where:** dropout 0.3 (Dell head, X58 head), 0.1 (HP head); weight decay; label smoothing (X58); data augmentation (X58 D4 + shift); fixed short schedules; frozen backbones; ensembling.
- **Why:** 2,985 images is small. Training loss reaches ≈ 0.01 for the Dell model, so it memorises the training set.
- **Limits:** no early stopping by design, because early stopping would select on the evaluation fold. We use **fixed final epochs**.
- **Q:** "Why not early stopping?" (Checkpoint-selection optimism; HP's first numbers used it and were biased.)

### 6. Batch normalisation [C: slides 10 p.9–15; slides 03 p.35]
- **Where:** EfficientNet BN layers are kept in **eval mode** during fine-tuning (`m.eval()`; only BN affine γ/β of `bn2` train; running statistics frozen, verified by hash). X58 trains BN normally; Shared C4 puts all 4 rotations in one BN batch.
- **Why:** with batch 16 and a cached prefix, updating running statistics would be noisy and break the frozen-prefix assumption. ImageNet statistics are kept. (Lab 7 *Transfer Learning and Fine-Tuning*, cell 15, makes the same point.)
- **Math:** y = γ(x − μ)/√(σ² + ε) + β. Training uses batch μ, σ²; inference uses running averages (slides 10 p.10).
- **Limits:** frozen statistics may mismatch the galaxy image distribution.
- **Q:** "What changes between `model.train()` and `model.eval()` for BN and dropout, and how did you ensure the prefix stayed frozen?"

## B. Architectures

### 7. CNNs and receptive fields [C: slides 08 p.19–21; slides 07 p.87]
- **Where:** X58 SmallCNN: 4 stages of conv-BN-ReLU ×2 + max-pool on 128 px (128 → 8 spatial), global average pooling, 0.58 M parameters. EfficientNetV2-S stages.
- **Why:** locality and weight sharing suit images. Global pooling gives translation tolerance.
- **Math:** the receptive field grows with depth, pooling and stride.
- **Limits:** 2× downsampling to 128 px plausibly loses thin edge-on structure. X58 is weakest on classes 8/9 (`MODEL_ERROR_COMPLEMENTARITY.md`).
- **Q:** "Receptive field of the last conv layer in X58?"

### 8. Residual connections [C: slides 10 p.104–108; Lab 8 cell 21]
- **Where:** EfficientNetV2 MBConv/FusedMBConv blocks; ViT blocks (x + Attn(LN x), x + MLP(LN x)); X58 residual variant (screened).
- **Why:** identity paths ease optimisation of deep networks.
- **Q:** "Why does a skip connection help gradient flow?"

### 9. Transfer learning: feature extraction vs fine-tuning [C: slides 08 p.120–123; Lab 7]
- **Where:** feature extraction = frozen EfficientNet/ConvNeXt/DINOv2 + logistic or MLP (Wave 1–2). Partial fine-tuning = last EfficientNet stage, last 1–2 DINOv2 blocks.
- **Why:** slides 08 p.123 "best practice" (new small head, then train the last layers at a low learning rate). Measured gain: last-stage adaptation +0.083 OOF over frozen, CI excludes 0.
- **Limits:** only general-purpose ImageNet/LVD weights are allowed (rules); domain gap to astronomical images.
- **Q:** "Why fine-tune only the last stage rather than everything?" (Data size, cost, catastrophic forgetting, cached prefix.)

### 10. EfficientNetV2-S [R/C: the course lab uses EfficientNet-B0]
- **Where:** `tf_efficientnetv2_s.in1k`, 224 px bicubic, mean/std 0.5, 1280-d pooled feature → LayerNorm → 128 GELU → dropout 0.3 → 10.
- **Why:** strong ImageNet CNN at moderate cost. Its native resolution is 300; we chose 224 for screening parity, a documented limitation.
- **Q:** "Why LayerNorm before your head?" (Per-image normalisation independent of batch statistics.)

### 11. Vision Transformers, patch embeddings, self-attention, CLS token [R]
- **Where:** HP DINOv2 ViT-B/14: 224 px image → 16×16 = 256 patch tokens of 14×14 px, each projected to 768-d, plus position embeddings, plus a learnable **CLS** token (257 tokens). 12 transformer blocks; we adapt the last 1 (or 2) and classify from the final-norm CLS vector (`hp_wave2.representation`, `kind='cls'`).
- **Math:** Attention(Q, K, V) = softmax(QKᵀ/√d)V with Q = XW_Q etc.; multi-head = concatenated heads. A block is x ← x + MHA(LN x); x ← x + MLP(LN x).
- **Why:** global receptive field from layer 1; DINOv2 features transfer strongly (frozen C4 0.714, adapted 0.773).
- **Limits:** about 86 M parameters; no built-in rotation equivariance (we average over C4 views); 14-px patches limit fine detail.
- **Q:** "What does the CLS token attend to, and why use it rather than averaging patch tokens?" (We also tried radial patch pooling.)

### 12. DINOv2 and self-supervised learning [R]
- **Concept:** self-distillation without labels. A student ViT matches the output of an EMA teacher on different crops of the same image, so features are learned without annotations (on a large curated natural-image set).
- **Where:** frozen backbone weights (SHA `0b8b82…`, Apache-2.0).
- **Rule check:** general-purpose, not astronomy-specific, so it is allowed (Kaggle rule 3).
- **Q:** "Is DINOv2 external data?" (No. It is a permitted pretrained model; we use no external images.)

## C. Symmetry

### 13. C4 and D4 transformations [R, with group theory basics]
- **Where:** `dell_wave3_rotation.view(x, v)`: flip if v ≥ 4, then rot90 by v mod 4, giving 8 maps = D4 (4 rotations × optional reflection). C4 = the 4 rotations. Proven in tests: 8 distinct maps, closed under composition, C4 subgroup.
- **Why:** galaxy class is independent of image orientation, and 90° rotations of square images are exact pixel permutations (no interpolation).
- **Q:** "Is a horizontal flip a rotation?" (No, it is a reflection; D4 ⊃ C4.)

### 14. Invariance vs equivariance [R]
- **Concept:**
  - *invariant*: f(gx) = f(x);
  - *equivariant*: f(gx) = ρ(g) f(x), i.e. the output transforms predictably.
- **Where:**
  - X58 group C4 CNN: lifting + group convolutions make features **equivariant** (rotate the input, and feature maps rotate and cyclically shift the orientation axis). Pooling over orientation and space makes the logits **invariant**. Tested: equivariance error 6e-7, invariance 3e-8.
  - Shared C4 CNN: invariant by orbit pooling, not equivariant internally.
- **Limits:**
  - exact only for 90° multiples and even spatial sizes (odd pooling sizes break it: tested at 66 px);
  - not invariant to reflections (Shared C4 / C4CNN) or to arbitrary angles.
- **Q:** "Is your Shared C4 network reflection-invariant?" (No; we add flips as augmentation.)

### 15. Shared-weight multi-view architecture [R]
- **Where:** `SharedViewCNN`: the same encoder processes the 4 rotated copies (as one batch, so BN sees the whole orbit), features are averaged over views, then the head is applied.
- **Math:** f(x) = h((1/4) Σ_k enc(r^k x)). Since {r^k r x} is the same set, f(rx) = f(x).
- **Why:** exact invariance with only 0.58 M parameters.
- **Limits:** 4× compute per image; averaging *features* before a non-linear head differs from averaging *probabilities* (TTA).
- **Q:** "Why average features and not logits?"

### 16. Test-time augmentation [C: slides 08 p.81–84 "self-ensembling"; Lab 7 cell 52]
- **Where:** Dell D4 = mean of 8 view probabilities (+0.027 OOF, CI excludes 0); HP C4 = mean of 4 view probabilities.
- **Math:** p(x) = (1/|G|) Σ_g softmax(f(gx)). Exactly invariant to G (tested to 1e-8). Probability averaging ≠ logit averaging (tested).
- **Limits:** costs |G|× inference. For a model already invariant (Shared C4), C4 TTA is redundant.
- **Q:** "Why does TTA help even a model trained without augmentation?" (Slides 08 p.82: training never gives perfect invariance.)

## D. Project-specific learning methods

### 17. Consistency learning (Wave 5) [R]
- **Where:** `dell_wave5_train.auxiliary`:
  - embedding loss 1 − cos(sg(z_clean), z_grey);
  - prediction loss KL(sg(p_clean) ‖ p_grey);
  - control: CE on greys with the clean-source label.
- **Why:** a grey copy is the *same galaxy* under a photometric corruption, so representations should agree without trusting the swapped grey label.
- **Math:** KL(p ‖ q) = Σ p log(p/q). The direction matters: the clean prediction is the target. Stop-gradient on the teacher side.
- **Limits:** self-teacher early in training; corrected labels are hypotheses; small gains are hard to detect (promotion-gate concern).
- **Q:** "Why detach the clean branch?"

### 18. Knowledge distillation [R]
- **Where:** designed, not run (`KNOWLEDGE_DISTILLATION_DESIGN.md`): L = (1 − α) CE + α T² KL(p_t^T ‖ p_s^T).
- **Why T²:** the soft-term gradient scales as 1/T², and T² keeps the term's weight comparable across temperatures.
- **Leakage:** teacher targets must come from teachers that never saw the student's evaluation fold (nested cross-fitting).
- **Q:** "Why can't you reuse your existing OOF teacher predictions?"

## E. Evaluation and statistics

### 19. Weighted vs macro F1 [C: Lab 2 cell 12]
- **Where:** the Kaggle metric is weighted F1. We also report macro F1 over 10 explicit labels (metric contract in `equivalence/WAVE5_TEST_REPORT.md`).
- **Math:** F1_c = 2TP/(2TP + FP + FN). Weighted = Σ (n_c/N) F1_c; macro = (1/10) Σ F1_c.
- **Why both:** weighted matches the leaderboard; macro exposes rare classes (cigar, disturbed).
- **Q:** "Can a model get high weighted F1 while ignoring class 4?" (Yes; class 4 is 1.9% of labels.)

### 20. Group-aware cross-validation [C: slides 03 p.13; Lab 3]
- **Where:** `split_v1`: StratifiedGroupKFold(5) on duplicate groups. Fold 0 is the outer fold; folds 1–4 give pooled OOF.
- **Why:** near-duplicate grey copies in different folds would leak labels.
- **Limits:**
  - the original duplicate retrieval missed 80 links (clean-only experiments unaffected);
  - fold 0 was reused, so it is not pristine;
  - meta-level selection on OOF still overlaps the folds (STATISTICAL_CLARIFICATION).
- **Q:** "What exactly is a group, and how were groups computed?"

### 21. Ensemble learning [C partly: TTA as self-ensembling; heterogeneous ensembles R]
- **Where:** seed averaging (Dell 3 seeds, HP 3 seeds); heterogeneous probability averaging (HP70/Dell30, equal HP/Dell/X58).
- **Why:** partly decorrelated errors (φ ≈ 0.44–0.51). EQ3 rescued 140 and harmed 91 images vs HP3.
- **Limits:** weights chosen on the same OOF, so selection optimism is ≈ 0.007 over a 75-arm family.
- **Q:** "How did you choose 70/30, and why is that estimate optimistic?"

### 22. Calibration [R]
- **Where:** NLL, Brier and ECE-15 (`dell_wave4_integrate.metrics`). D4 TTA reduced ECE from 0.220 to 0.112 (Dell). Ensembles calibrate better (HP70/Dell30 ECE 0.030).
- **Math:** ECE = Σ_b (|B_b|/N)·|acc(B_b) − conf(B_b)| over 15 equal-width confidence bins.
- **Limits:** ECE depends on binning; no recalibration was fitted.
- **Q:** "Why does averaging improve calibration?"

### 23. Bootstrap uncertainty [R]
- **Where:** paired group bootstrap (resample duplicate *groups*, recompute both models' F1 on the same resample) → percentile 95% CI of the difference (`dell_wave3_ensemble.evaluate`).
- **Why:** respects the duplicate-group dependence; pairing removes shared difficulty.
- **Limits:**
  - conditional on fitted models (ignores retraining or seed variance);
  - no multiplicity correction;
  - with about 600 images per fold, differences below about 0.01–0.02 are not resolvable.
- **Q:** "What does a CI of [−0.0004, 0.016] let you conclude?"

## F. Data quality (our main original contribution)

### 24. Corruption analysis [project]
- **Grey copies:** brighter, noisier copies (gain ≈ 2, σ ≈ 7.7, clipping), only in classes 2/3/5/6, with swapped labels.
- **Overlays:** opaque alien template, detected by masked NCC with thresholds from a KDE valley on development folds.
- **Policy:** train on 2,985 clean images; test has about 2.75% grey and no overlays.
- **Q:** "Why not just use the corrected grey labels?" (The +0.015 gain was inconclusive, they hurt synthetic robustness, and the labels are hypotheses; the grey label convention of the test set is unknown.)

---

## Quick self-test (each member should answer without notes)

1. Draw the Dell pipeline from PNG to probability, naming every frozen and every trainable module.
2. Write the KL used in Wave 5 and say which side is detached and why.
3. Show that D4-averaged probabilities are invariant, using the closure of D4.
4. Explain why the 0.7454 → 0.6661 and 0.7185 → 0.7074 gaps cannot be compared directly.
5. Explain how a duplicate group can leak labels across folds, and what we found about missed links.
6. State our metric contract (weighted vs 10-label macro) and when the two macro definitions differ.
