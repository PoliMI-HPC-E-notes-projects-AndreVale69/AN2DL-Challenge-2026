# Wave 7 report, 2026-12-06 (H1, H2, H3 complete, 12:45 CET)

Protocol: `PREREG_WAVE7.md` (written before any H1/H2 feature or result; addenda timestamped, all before real results). Fold 0 is sealed. No test images were used, and no external data. No software temperature limits apply to any script.

## Frozen feature cache
- Generic DINOv2 ViT-B/14 (sha 0b8b82f8…), 2,104 dev images × 8 D4 views, patch tokens 256×768 fp16 plus CLS.
- Extracted on Dell XPU in 338 s.
- sha256 verified identical on Dell, HP and X58 (tokens 8b2d6946…, cls da0e7ed5…). See `feature_cache_MANIFEST.json`.
- 13b OOF export reproduces wF1 0.8519587465 (`b13_oof.csv`, sha 1254fc4b…).

## Pre-result protocol changes (both found with a dummy random-feature smoke test, before any real result)
1. **Tie bias:** tied scores credited the true class because it sat in candidate column 0. Candidate order is now randomised per query.
2. **Cosine gate reference was structurally weak:** hard negatives are chosen by cosine, so cosine 1-NN scores about 0.10 even on random features. The gate reference was replaced by an L2 logistic probe on the same frozen CLS (single-image classifier, fitted on the inner gallery only).

## H2: candidate-conditioned patch discriminator: CLOSED (failed outer seed-42 rule)

**Inner gate (12 splits, seed 42): PASS.**

| | ID (3-way) | {0,6,7} ID |
|---|---:|---:|
| H2 main | **0.746** | 0.583 |
| control (pooled tokens) | 0.567 | |
| LR probe on CLS | 0.671 | 0.516 |
| cosine 1-NN | 0.413 | 0.291 |

The main model won 12/12 splits vs LR. Pairwise accuracy was ≈ 0.84 (control ≈ 0.70).

**Outer (r_c = p13b·s_c over the 13b top-3, fixed in advance), seed 42: FAIL.**
- wF1 0.85196 → 0.84593, **Δ −0.00603**.
- Bootstrap P(Δ > 0) = 0.067, 95% CI [−0.0139, +0.0017].
- Folds: −0.0083, −0.0116, −0.0128, +0.0074 (1/4 positive).
- 79 changed: 25 fixed, 39 broken.
- recovery 25/268 = 0.093; damage 39/1800 = 0.022; successful-override 0.316.
- Fixes: rank-2 24, rank-3 1.
- Confusions: 0↔7 57→55, 6↔7 49→53. Macro F1 0.8369 → 0.8356.
- 186 all-five-wrong: 1 recovered.

**Interpretation.** On the frozen generic DINOv2 features, the discriminator separates the true class from cosine-hard negatives better than a linear probe. On the 13b top-3, though, whose confusions are those of a strong fine-tuned ensemble, its evidence is weaker than 13b's own. Overrides are right only 32% of the time. Per the pre-registration, seeds 43/44 do not count and were stopped (s43 had reached inner split 3, log kept as `h2_s43_aborted.log`).

## H1: learned exemplar comparator (PCNN adaptation): CLOSED (failed the inner gate on all four criteria)

| | ID (3-way) | {0,6,7} ID |
|---|---:|---:|
| H1 main (cross-attention comparator) | 0.452 | 0.354 |
| control (pooled MLP) | 0.461 | |
| LR probe | **0.672** | 0.516 |
| cosine 1-NN | 0.413 | 0.291 |

- Wins vs LR: 0/12. G1–G4 all false, so there is no outer evaluation.
- Pair AUROC ≈ 0.58–0.64.
- Comparing the query with a single nearest exemplar per class adds almost nothing beyond cosine. It is far worse than classifying the query directly, which is consistent with the H5 memory result.

## H3: multi-subcentre ArcFace head (K=3, s=30, m=.15) on the k11 LP ConvNeXt-T: CLOSED (failed promotion)
- Pre-registered at 10:40 CET, before any H3 code ran.
- Identical to the `dmc` arm apart from the classifier. LP slot s is swapped inside 13b and matched against `dmc` on the same machine (`score_arc.py`, `score_arc_*.txt`).

| | standalone arc vs dmc | MATCHED Δ (P) | folds | fixed/broken | vs deployed 13b |
|---|---:|---:|---|---:|---:|
| s42 (Dell) | −0.0053 | +0.00047 (0.63) | +.0021 +.0018 −.0019 +.0000 | 4/3 | +0.00147 |
| s43 (HP) | +0.0113 | +0.00228 (0.99) | +.0000 +.0073 +.0003 +.0015 | 6/1 | −0.00012 |
| s44 (X58) | −0.0102 | +0.00169 (0.89) | +.0021 +.0001 +.0022 +.0021 | 6/3 | +0.00107 |
| **3-seed bag** | | **+0.00026 (0.54)** | +.0002 −.0039 +.0005 +.0035 | 11/11 | +0.00106 (P 0.69) |

**Seed-42 rule:** technically PASS. Fold 4 is a positive Δ that rounds to +0.0000, giving 3/4 folds.

**Promotion criteria:**
- every seed's Δ > 0 ✓
- bag Δ ≥ +0.003 ✗
- bootstrap P ≥ 0.90 ✗

**Confusions:** bag 0↔7 worsens 56→62, 6↔7 49→51; none of the 186 all-five-wrong images is recovered.

**Subcentre occupancy (seed 42):** in most classes a single subcentre takes almost all validation images. Only sporadic splits (e.g. class 0/6 in fold 4), so there is little evidence of exploitable multimodality.

**Conclusion:** standalone the head is unstable across seeds (±0.01). Inside the ensemble it is roughly neutral.

## Selection status
Unchanged: **13b** first, S-next-12 second; ViT-L D4 and SigLIP remain reserves. No Wave 7 arm qualified, so no Kaggle submission was made in Wave 7. All three machines are idle.

**Not run:** H4 (cheap diagnostic) and H8/H9 (low priority/reserve). They await a team decision. H6, H7 and H10 remain deferred per Astra.
