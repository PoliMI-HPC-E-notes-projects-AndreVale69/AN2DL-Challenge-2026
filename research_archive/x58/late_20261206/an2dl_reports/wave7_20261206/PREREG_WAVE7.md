# Wave 7 pre-registration: written 2026-12-06 10:12 CET, before any H1/H2 feature, model or result existed

**Scope:** H1 (learned probable-class exemplar comparator, a PCNN adaptation) and H2 (candidate-conditioned patch discriminator), as authorised by Astra (Wave 7 brief) with her three corrections.

**Data:**
- The 2,104 strict development images, folds 1–4, 2,097 family groups.
- Fold 0 stays sealed. No test image is used for fitting or selection. No external data.
- Generic pretrained DINOv2 ViT-B/14 (`dinov2_vitb14_pretrain.pth`, sha 0b8b82f8…, the same file as HP6/K21), not fine-tuned. It is therefore fold-independent and leak-free.
- Thermal: no software temperature limit in any Wave 7 script. Hardware and firmware protections are untouched.

## Frozen features (identical for H1 and H2)
- 224 px bicubic, ImageNet normalisation (same as HP6/K21).
- D4 views at image level: view v rotates by 90°·(v mod 4), after a horizontal flip if v ≥ 4.
- Per view, cache `x_norm_patchtokens` (256×768, fp16) and `x_norm_clstoken` (768).
- Extracted once on Dell, sha256-verified, and copied to HP and X58.
- **Retrieval embedding:** L2-normalised CLS of view 0. Nearest exemplars are always taken from the current training gallery, never from the same family as the query.

## Nested protocol (Astra correction A, option 2)
- **Inner:** for each outer fold f and each inner validation fold k ∈ outer-train(f), train on the other two folds and evaluate on fold k. This gives 12 inner splits per seed.
  - Inner qualification uses **comparator-specific objectives only**. The 13b predictions are never used in inner splits.
- **Outer:** only if seed 42 qualifies, refit on all three outer-train folds and apply once to fold f.
  - Candidates come from the existing 13b OOF probabilities of fold f. These are valid OOF for fold f.
- **Training for both:** fixed epochs, no early stopping, nothing tuned on any validation outcome.
- **Excluded from all training and selection:** the 186/144 shared-error sets.

**Inner candidate set** for a validation query of class y: {y} ∪ the 2 classes c ≠ y whose nearest gallery exemplar has the highest cosine similarity.

## H1: learned exemplar comparator
- **Model:**
  - Linear 768→192 projection.
  - Two cross-attention blocks (pre-LN, 4 heads, FFN 2×): query attends to exemplar, and exemplar attends to query.
  - Mean-pool, then [q, e, |q−e|, q·e] → MLP 768→256→GELU→Dropout .2→1.
  - BCE loss.
- **Training pairs, per query per epoch:**
  - One positive: a random one of its 5 nearest same-class, different-family exemplars.
  - One negative: class drawn from its 2 hardest other classes with probability .75, otherwise a uniform other class. The exemplar is a random one of the 5 nearest of that class.
  - Each side gets a random D4 view.
- **Optimisation:** AdamW lr 3e-4, wd .01, batch 64, 15 epochs, cosine decay, seeds 42/43/44.
- **Control:** same head on mean-pooled projected tokens, without cross-attention. Same budget.
- **Score:** S(q,c) = mean over the 8 query views of σ(comparator(q_v, e_c at view 0)), where e_c is the nearest gallery exemplar of class c.

## H2: candidate-conditioned patch discriminator
- **Model:**
  - Linear 768→128; class embedding (10×128).
  - One cross-attention block (2 heads): each candidate embedding attends to the patch tokens, giving h_a and h_b.
  - MLP(h_a − h_b): 128→256→GELU→Dropout .2→1, giving the logit of P(a beats b).
- **Training, per image per epoch:** pick a negative class c (same rule as H1), then a random order (y, c) with label 1 or (c, y) with label 0, on a random D4 view.
- **Optimisation:** AdamW lr 2e-4, wd .01, batch 64, 20 epochs, cosine decay.
- **Control:** the same candidate embeddings with mean-pooled tokens, MLP([pool, u]) → h, then the same head on h_a − h_b.
- **Score:** P(a > b) = mean over the 8 views of [σ(f(a,b)) + 1 − σ(f(b,a))]/2. Over a candidate set, s_c = mean_{c'≠c} P(c > c').

## Inner qualification gate (seed 42, 12 inner splits, decided automatically by the script)
Let **ID** be the 3-way identification accuracy: the true class gets the highest score within the inner candidate set. Required:
- **G1:** pooled ID(model) ≥ ID(cosine 1-NN) + 0.03.
- **G2:** ID(model) > ID(cosine) on ≥ 8 of the 12 inner splits.
- **G3:** pooled ID(model) > ID(control).
- **G4:** on queries with y ∈ {0, 6, 7}, pooled ID(model) ≥ ID(cosine).

Also reported: pair AUROC (H1), pairwise accuracy (H2), and per-class ID.

## Outer rule (fixed in advance; Astra correction B)
- Candidates: the top-3 of 13b, with p = 13b probability.
- **H1:** r_c = p_c · S(q, c), using one nearest outer-train exemplar per candidate.
- **H2:** r_c = p_c · s_c.
- Prediction = argmax of r over the top-3. No β, τ or K search.
- **Multi-seed bag:** S (or s) averaged over seeds, then the same rule.

## Outer reporting and promotion (unchanged team criteria)
- Weighted F1 vs 13b (0.85195875), per-fold deltas, and the 2,000-draw fold-stratified family bootstrap (`Ref.boots`).
- Fixed and broken, plus Astra's correction C metrics:
  - recovery = fixed/268;
  - damage = broken/1,800;
  - successful-override rate = fixed/changed.
- Also: fixes from rank 2 vs rank 3, per-class P/R/F1, 0↔7 and 6↔7 confusions, and 186/144 recovery (diagnostic only).
- **Seed-42 advance:** Δ > 0 and ≥ 3 of 4 folds positive.
- **Promotion:** 3-seed bag Δ ≥ +0.003, every seed's Δ > 0, bootstrap P ≥ 0.90, and an improvement over 13b.
- Thresholds are not changed after results are seen. Failed arms are closed and reported.

## Addendum 10:22 CET: code fix before any real result
A smoke test on a dummy all-zero cache showed that tied scores credited the true class, because it always sat in candidate column 0.
The inner candidate order is now randomised per query with a fixed rng, and identification is checked against the true position.
The protocol, gates and thresholds are unchanged.

## Addendum 10:27 CET: gate baseline corrected before any real result
The dummy-cache smoke test showed that cosine 1-NN scores about 0.10 even on random features. Hard negatives are selected by cosine, so cosine is structurally handicapped, and G1, G2 and G4 would pass at chance.
- **Gate reference replaced:** an L2 logistic probe (C = 1, standardised) on the same frozen CLS, fitted on the inner gallery only. It plays no part in candidate selection and is the single-image classifier on the same features.
- **New gate:**
  - G1: pooled ID(model) > ID(LR).
  - G2: ID(model) > ID(LR) on ≥ 8 of 12 splits.
  - G3: pooled ID(model) > ID(control) (unchanged).
  - G4: ID on {0, 6, 7} ≥ LR.
- Cosine stays reported. The outer rule and promotion criteria are unchanged.

## H3 pre-registration, 10:40 CET (after the H2 outer FAIL; before any H3 code ran)
- **Trigger:** H2 failed its seed-42 outer rule (Δ −0.0060). H1's gate was pending. Astra authorised H3 conditionally if H1/H2 fail.
- **Arm `arc`:** the exact k11 LP recipe of `dms_train.py` arm `dmc`, with the same targets loaded, the same dense head built and computed at loss weight 0, the same batches, views, lrs, epochs and TTA. Only the classifier changes:
  - Linear(768,256)–GELU–Dropout(.3) produces the embedding z.
  - K = 3 L2-normalised subcentres per class (10×3×256).
  - cos_c = max_k ⟨ẑ, w_ck⟩.
  - Training logits are s·cos_c, with the true class replaced by s·cos(arccos(cos_y) + m), s = 30, m = 0.15, then CE.
  - Inference: softmax(s·cos_c), no margin; 8-view TTA as dmc.
- **Matched control:** the existing `dmc` runs, same machine per seed: Dell s42, HP s43, X58 s44.
- **Evaluation:** `score_dms.py` with arm `arc` swapped into LP slot s inside 13b. Seed-42 advance and promotion rules unchanged.
- **Diagnostics:** subcentre occupancy per class on validation. The multimodality hypothesis is unsupported if one subcentre holds >95% of every class.
