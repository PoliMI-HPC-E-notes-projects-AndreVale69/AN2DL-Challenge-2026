## 1. Diagnosis

The blend gets **1,788 of 2,104 predictions right**, with **0.84663 OOF weighted F1**. I reproduced its probabilities exactly from the four members. **Classes 0, 6 and 7 account for 197 of the 316 misses.** The hardest boundary is disturbed versus loose spiral. Tight versus loose spiral is second.

One correction to the brief matters for interpreting disagreement. All 2,104 HP6 probability vectors exactly match the archived **DINOv2 ViT-B/14 with six adapted blocks**. The blend already combines a pretrained transformer with three pretrained ConvNeXts. [HP6 training configuration](/home/andre/AN2DL-HP-foundation/outputs/runs/hp/wave5/train/six_block/fold1/config.json)

### Where the predictions go wrong

“Fix gain” below is the change in overall weighted F1 if an oracle corrects exactly those misses and leaves every other prediction alone. The gains overlap and should be read individually.

| True class | Misses / support | Most frequent wrong predictions | Class F1 | Fix gain |
|---|---:|---|---:|---:|
| 0 disturbed | 77/133 | 7 ×32, 3 ×16, 2 ×10, 5 ×8 | .479 | +.0395 |
| 1 merging | 22/222 | 7 ×7, 2 ×5, 5 ×5 | .911 | +.0096 |
| 2 round smooth | 19/304 | 6 ×9, 5 ×4 | .924 | +.0083 |
| 3 intermediate smooth | 13/242 | 0 ×7, 6 ×3 | .916 | +.0052 |
| 4 cigar | 11/38 | 3 ×6, 9 ×3, 8 ×2 | .806 | +.0054 |
| 5 barred spiral | 35/238 | 7 ×15, 6 ×5 | .844 | +.0155 |
| 6 tight spiral | 44/211 | 7 ×26, 2 ×9 | .797 | +.0201 |
| 7 loose spiral | 76/324 | 0 ×28, 6 ×23, 5 ×12 | .753 | +.0339 |
| 8 edge-on, no bulge | 6/171 | 7 ×2, 9 ×2 | .935 | +.0026 |
| 9 edge-on, bulge | 13/221 | 5 ×5, 8 ×5 | .948 | +.0059 |

The two-way ceilings are **0↔7, 60 errors and +.0304**; **6↔7, 49 and +.0231**; **5↔7, 27 and +.0126**; **0↔3, 23 and +.0124**; and **2↔6, 18 and +.0085**. All errors internal to `{0,6,7}` give +.0542. Class 4 has **.931 precision but .711 recall** (27/38, 95% Wilson interval .55–.83). It is usually the runner-up when missed, including all six 4→3 cases.

### What the PNGs show

I inspected failures at several confidence levels alongside correctly predicted images of both classes. IDs below are the numeric suffixes of the training PNGs.

| Boundary | Failure versus correct controls | Label assessment |
|---|---|---|
| 0→7 | 02093 has a bright blue core, a curved inner feature and a conspicuous outer loop. Correct 0 example 02071 looks patchier. Correct 7 example 02633 has a more continuous curved rim. | The loop supports a spiral reading. Its lopsided extension makes disturbed plausible too. The model gives 7 **.95**. [02093](/home/andre/AN2DL-HP-foundation/data/train/train_02093.png) |
| 7→0 | 02588 has a diffuse blue body with a one-sided extension. Its arm is harder to trace than in 02633. In 00435 a bright nucleus and nearby compact sources dominate the faint disk. | A loose arm is plausible in 02588, but the visible asymmetry also explains the disturbed prediction at **.95**. [02588](/home/andre/AN2DL-HP-foundation/data/train/train_02588.png) |
| 6→7 | 00555 shows a compact inner pattern and a much wider, faint outer arc. Correct 6 example 02063 has structure wrapped close to the nucleus. Another miss, 03376, is highly inclined. | The inner and outer radii support different pitch judgments. The model gives 00555 **.99** for loose. Inclination makes 03376 especially hard to adjudicate. [00555](/home/andre/AN2DL-HP-foundation/data/train/train_00555.png) |
| 0→3 | 03958 has a small, bright, smooth oval and a separate faint source above it. Its main body resembles correct 3 example 02334 much more closely than mottled 02071. | This is the least visually convincing disturbed label of these examples. The nearby source is visible, but an interaction is unclear. [03958](/home/andre/AN2DL-HP-foundation/data/train/train_03958.png) |
| 4→3 | 02086 is smooth and elongated, thicker through the middle than correct cigar 02479 and narrower than correct 3 example 00464. | Class 4 is credible. The six misses are consistent with a continuous shape boundary and a conservative class-4 decision. [02086](/home/andre/AN2DL-HP-foundation/data/train/train_02086.png) |

### Which image properties matter

I measured the central light distribution on all 2,104 native PNGs. The table compares bottom and top **within-true-class** quartiles to reduce class-mix effects. The last column is the oracle gain for correcting every high-quartile error. It measures the errors present in that subset, not the benefit of changing the property.

| Image property | Low-quartile errors | High-quartile errors | High-quartile fix gain |
|---|---:|---:|---:|
| Asymmetry about the light centroid | 64/522 · 12.3% | 113/530 · 21.3% | +.0547 |
| Centroid displacement from frame centre | 68/522 · 13.0% | 100/530 · 18.9% | +.0487 |
| Half-light radius | 81/522 · 15.5% | 80/530 · 15.1% | +.0396 |
| Central brightness above sky | 83/522 · 15.9% | 81/530 · 15.3% | +.0406 |
| Sharpness proxy, contrast-normalised | 74/521 · 14.2% | 93/530 · 17.5% | +.0453 |
| Pixel RMS lost in a bicubic 256→224→256 round trip | 80/522 · 15.3% | 80/530 · 15.1% | +.0392 |

**Asymmetry and displacement have the clearest associations.** For 7→0, median displacement is **5.0 px** versus **2.1 px** for correct 7s, and median asymmetry is **.192 versus .111**. The 0→3 failures go the other way. They are smaller (**15.9 versus 22.2 px** half-light radius), more symmetric (**.067 versus .187**) and redder in the core (**−.157 versus +.190** on the sky-subtracted blue-minus-red index) than correct 0s. The 4→3 failures are also rounder than correct 4s, with median ellipticity **.469 versus .542**.

Neighbour count has no monotonic effect. Errors occur in **99/684** fields with no detected neighbour within 60 px, **75/398** with two, and **62/536** with three or more. Individual companions can confuse the target. Global crowding, brightness, blur and resize loss do not explain the main plateau. The resize measurement includes noise as well as fine structure.

### Disagreement, calibration and folds

- **Agreement gives an exhaustive split.** All four members agree on 1,787 rows and miss 179. They disagree on 317 and the blend misses 137. Of all 316 misses, **223 defeat every member** (fix gain +.1092). An oracle choosing an existing member can rescue the other **93** (+.0444). Large alone scores .84669, rescuing 43 blend errors while losing 42 blend-correct rows.
- **The truth ranks second in 220 misses**, third in 56 and lower in 40. But a small extra vote has limited leverage. Under the proposed fourth-D2-member formula, even a new member assigning probability **1.0 to truth on every row** rescues only **43** current misses, including just **5/60** on 0↔7. That is a reason to test a conditional decision on this boundary.
- **Confidence is too high on consequential errors.** Mean confidence is .882 against .850 accuracy. In the .80–.95 bin it is .887 against .809 accuracy. There are **50 errors above .95**, including 18 true 0s, 11 true 6s and 10 true 7s (+.0258 if all fixed). Leave-one-fold-out temperature scaling improves NLL **.4772→.4583** with identical labels. Scaling each member before blending changes labels but **loses .0011 F1**, rescuing seven and harming nine.
- **Fold 1 is harder.** Folds 1–4 have **93/515, 80/531, 72/533 and 71/525** errors, with F1 **.8180, .8465, .8620 and .8580**. Pooled class-specific rates predict about **78** fold-1 errors from its class mix. Fold 1 alone has **20** tight/loose swaps versus **6** in fold 4. All 2,097 safety groups stay within one fold. The repeated groups have consistent labels and are all classified correctly.

## 2. Root causes

- **Most amenable to modelling:** distinguishing winding at different radii, tracing a faint arm through an asymmetric disk, and separating the central target from nearby light. Of the 110 internal `{0,6,7}` errors, **83 defeat all four members**. A new spatial representation has a clearer rationale than another seed or a global weight change.
- **Likely ambiguity or missing visual evidence:** disturbed versus asymmetric spiral, inner versus outer arm pitch, and smooth cigar versus intermediate oval. Some labels are credible under both descriptions. Others, especially 03958, are difficult to justify from the supplied pixels. This inspection cannot establish an irreducible error rate or justify relabelling individual rows.
- **Acquisition and preprocessing:** the clean CSV cannot measure the full blend’s deployment loss under RGB permutations, blur or noise. A matched archived fold-4 replay isolates the risk for **HP6 alone**. Its F1 goes from **.8339 clean to .7387 BGR, .8221 under blur σ1.5, and .8188 under noise σ8**, before RGB correction. The brief estimates 38% permuted test images. Colour handling deserves a paired stress test. Uniformly raising resolution has weaker evidence given the image measurements, the failed Tiny runs and the **+.0016** Large continuation.

## 3. Ranked fixes for the next 36 hours

Keep the **0.8646 submission** as the fallback. Only its original predictions guarantee retaining that recorded public score. OOF validation can reduce the risk of a changed submission; it cannot guarantee its public or private F1. The gain ranges below are planning estimates in absolute weighted F1.

| Rank | Change and OOF test | Expected gain and cost |
|---|---|---|
| **1** | **Finish the in-flight log-polar Tiny.** Use its predeclared fourth-member and conditional `{0,6,7}` evaluations. The conditional version preserves total triplet probability and averages the two within-triplet distributions. Report rescues **and harms** separately for 0↔7 and 6↔7, and split by displacement because the transform assumes a centred galaxy. | Clean **roughly −.003 to +.005**. Highest priority because training is already in flight and it tests arm geometry directly. Scoring takes minutes on the laptop once the fold outputs exist. |
| **2** | **Give a Tiny member an explicit asymmetry image.** Add one zero-initialised input channel containing the absolute difference between smoothed luminance and its 180° reflection about the estimated light centroid. Retain the full RGB frame. Compare with the same-seed RGB Tiny. Predeclare a 50/50 conditional update only when the incumbent’s top two are `{0,7}` or `{0,3}`. This makes the *location* of asymmetric light available to the network. The failed morphology stacker saw scalar summaries. | Clean **roughly −.003 to +.004**. The rule reaches **396 rows**, with **62 potentially rescuable errors** (+.0318) and **325 correct decisions to protect**. Budget **6–10 h on T4×2** for 3–4 paired seeds over four folds using cached controls. |
| **3** | **Train one corruption-consistent Tiny.** On a fixed minority of training views, apply a known channel permutation or mild blur/noise. Train against the label and the detached prediction of the same model on the clean view. Add it as a fourth D2 member. Compare clean, permutation-only and fixed mixed-corruption OOF against the same-seed standard Tiny, replaying the existing RGB correction on both sides. This tests residual errors *after* correction and preserves a clean training signal. | Clean **roughly −.003 to +.002**; synthetic mixed OOF **0 to +.008**. Budget **8–12 h on T4×2** for three paired seeds. Use the XPU laptop for corruption replay and scoring. Run after experiment 2 if time permits. |

**Promotion rule:** use identical grouped folds 1–4, paired seeds and a fixed integration rule. Require production-blend bag **Δ≥+.003**, every paired seed positive, and fold-stratified safety-group bootstrap **P(Δ>0)≥.90**. Check the deployed **5 Tiny / 2 Base / 3 Large** counts as well as the larger OOF bags. Keep fold 0 sealed, fit only on approved training images, and use the fixed inference policy on test.

I would spend **no dedicated GPU run on class 4** in this window. A leave-one-fold-out check using native ellipticity and half-light radius to revise only 3/4 decisions rescued **one**, harmed **two**, and lowered weighted F1 by **.00054**.
