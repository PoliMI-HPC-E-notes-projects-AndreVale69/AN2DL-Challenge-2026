# Learning ladder: report

AN2DL challenge 2026/27, team Al Dente Layers. This folder holds a second, step-by-step line of experiments (Valeriia): start from the simplest model, add one idea per step, measure it and explain it.

One short section per step: the question, what we did, what we found, what we do next. Code and full outputs are in the notebooks of this folder; the figures here are copies of what the notebooks save to `outputs/ladder/`.

## Results at a glance

| Step | Model | Offline weighted F1, clean | Offline weighted F1, test-like | Public leaderboard | Lesson in one line |
|---|---|---|---|---|---|
| floor | always the largest class | 0.050 | 0.050 | – | weighted F1 gives almost nothing for getting one class out of ten |
| floor | random guess with the class frequencies | 0.122 | 0.122 | – | a real model must be far above this |
| 2 | E01 naive baseline: the lab's CNN, 128 px, data as given, random split | 0.453 ± 0.020 (naive validation: 0.461 ± 0.014) | 0.386 ± 0.019 | not submitted yet | the network learns its training images by heart and picks up the bright-copy trap; its naive validation score was right by accident |
| 3 | E02: the same network and recipe under the frozen protocol | 0.516 ± 0.011 | 0.426 ± 0.010 | not submitted | the reference row for every later step; shuffled colour channels and brighter images are what this network cannot stand |
| 4 | E03a: E02 trained without the 266 aliens | 0.513 ± 0.009 | 0.435 ± 0.002 | not submitted | no measurable effect: the aliens taught the network nothing, and they cost it nothing either |
| 4 | **E03b: E02 trained without aliens and without the 776 bright copies** (kept) | 0.512 ± 0.026 | 0.454 ± 0.010 | not submitted yet | the clean score does not move; the test-like score gains 0.03 over E02; the rule "bright and noisy: the other class" is gone |
| 4 | E03c: E02 trained without aliens, the bright copies given the label of their original | 0.504 ± 0.003 | 0.444 ± 0.003 | not submitted | not separable from E03b by the scores; it trades the trap for a new shortcut, "bright: one of four classes" |

Mean ± standard deviation of three seeds. *Clean*: normal validation images the network has never seen. *Test-like*: the same images with the look of random test images (step 3). The row of E01 was measured in step 3 on the 478 fair images of its own validation part; from E02 on every row is measured on the same 598 pictures of the frozen protocol, so only rows from E02 on can be compared with each other.

## Step 1: look at the data (26/11)

Notebook: [L01_look_at_the_data.ipynb](L01_look_at_the_data.ipynb). It runs in about 10 minutes without a GPU and logs every stage to `outputs/ladder/L01/run.log`:

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace src/ladder/L01_look_at_the_data.ipynb
```

**Question.** What will the network be fed? What do we have, what can we not trust, and does the training set look like the test set?

**How.** We looked at every training image on contact sheets, gave every image a few numbers (background level, noise, colourfulness, size of the largest skin-coloured patch), searched for repeated pictures, and compared the training set with the test set. Test images were only measured and looked at, never labelled.

### Findings

| # | Finding | How many | Why it matters |
|---|---|---|---|
| F1 | Unbalanced classes | 744 images in the largest class, 83 in the smallest | the model sees few examples of classes 4 and 0 |
| F2 | A pasted alien head hides part of the image | 332 training images, about 33 per class: a third of class 4 | the label names a galaxy the picture does not show; the test set has no alien |
| F3 | Bright, noisy **copies** of normal training images, with the **label swapped** 2 ↔ 3 or 5 ↔ 6 | 996 copies of 723 pictures, in classes 2, 3, 5, 6 only | two different answers for the same picture; a copy in validation is a picture already seen in training |
| F4 | Natural repeats with two different labels | 3 pairs | even the source labels disagree on look-alike classes |
| F5 | Blank images | 1 in training, 2 in test | nothing to learn |
| F6 | **The test set looks different**: darker, blurred, brighter, colour changed | 57 % of the test images | the model never sees such images unless we create them; a validation set of normal images is easier than the test set |
| F7 | The two sets do not overlap | about 5 shared pictures out of 14,736; no alien in the test set | no shortcut from training labels to test labels |

Set aside F2, F3 and F5, and **2,999 normal training images** remain out of 4,328. The notebook writes the kind and the repeat group of every training image to `outputs/ladder/L01/train_flags.csv` for the next steps.

### What each class is made of

![Class composition](figures/L01_class_composition.png)

Classes 2, 3, 5 and 6 are inflated by the bright copies. Class 4 has only 56 normal images.

![Normal images per class](figures/L01_samples_normal.jpg)

Ten normal images of each class. Look-alike groups: 2 and 3 (smooth), 5, 6 and 7 (spirals), 8 and 9 (edge-on).

### F2: the alien

![Class 4 contact sheet](figures/L01_class4_sheet.jpg)

All 83 images of class 4. The pasted picture is always the same, in four orientations and several sizes. We find it by its skin colour: the largest skin-coloured patch covers at least 7 % of the frame on every alien image and at most 6 % on every other training image.

### F3: the same picture twice, with two labels

![Copy pairs](figures/L01_copy_pairs.jpg)

A copy is its original made about twice as bright (factor 1.7 to 2.4) with extra noise. We proved "same picture" by fitting `copy = a · original + b` and checking that what is left over is pure noise. In all 986 original–copy pairs the two labels differ, always by the same swap.

### F6: training set against test set

![Shift](figures/L01_train_vs_test.png)

Left and middle: background level against noise. The normal training images sit in a narrow strip; the test images spread to both sides and down to a noise floor that no normal training image reaches (blur). Right: a simple classifier that sees only ten plain statistics tells a test image from a normal training image with AUC 0.92; with two alike sets it would be 0.5.

![Test kinds](figures/L01_test_kinds.jpg)

Six random test images of each kind. Share of test images outside the range of 98 % of the normal training images: darker 21 %, blurred 28 %, brighter 10 %, less colour 7 %, more colour 6 %, noisier 2 %; at least one of these: 57 %.

*Refined in step 3:* a third of the test images also have shuffled colour channels, which these statistics cannot see; "less colour" is mostly a side effect of blur and "noisier" of brightening. With the shuffle, about three test images in four are altered.

### What the findings mean

![Big picture](figures/L01_big_picture.png)

A network learns whatever in the pictures predicts the given answers, and it trusts those answers completely. Three things go wrong:

1. **The copies are a trap, not random noise.** The wrong label is tied to something visible: the picture is bright and noisy. The rule "bright and noisy → answer the other class of the pair" fits all 996 copies, so a network can learn it without contradicting the originals. In the test set 10 % of the images are brighter than normal, and there the rule gives wrong answers, in the four classes that hold almost half of the normal images. The copies also distort the class shares (44 % of the images labelled 3 are copies of class-2 pictures), and they make validation lie when a copy and its original fall on different sides of the split.
2. **An alien image teaches nothing.** Its label belongs to a galaxy the picture does not show, and the same alien appears about 33 times in every class, so it says nothing about the class. The test set has none.
3. **The test set is "printed" differently.** A network leans on everything that never changes in training, including background brightness and noise grain. In the test set these change. We expect blur to be the hard case, because it removes the fine detail that separates look-alike classes, and brightness the easy one, because the shape stays intact. A validation set made of normal training images resembles only 43 % of the test set, so it should score higher than the leaderboard.

### What we do about it

| Problem | What we do | Step | How sure |
|---|---|---|---|
| A validation score that lies | keep a picture and its copies on the same side of the split; score on normal images, and separately on the same images altered like the test set | 3 | necessary |
| Aliens | remove them from training | 4 | almost sure: the test set has none |
| Bright copies | remove them; then compare with "give the copy its original's label and keep it" | 4 | removing is safe; the alternative has to be measured |
| The test set looks different | not a cleaning problem: random darkening, brightening, blur and colour changes during training; later, normalise each image by its own background | 5, 7 | expected to matter most: 57 % of the test set |
| Unbalanced classes | later: class 4 has 56 normal images, and 2 % of the score | 8 | low priority |

**Why removing the copies comes first.**

- Nothing is lost: a copy is a repeat, and all 723 originals stay.
- With repaired labels, bright images would still exist in four classes only, which invites a new shortcut: "bright → one of classes 2, 3, 5, 6".
- The copies are brighter than about 99 % of the test images, so they prepare the network for something the test set hardly contains.
- Some galaxies would count up to seven times.
- What repaired copies could teach (brightness and noise do not change the answer), augmentation teaches for every class, at the strength found in the test set.

Both options rest on one assumption, that the original carries the right label. The team's first analysis supports it (a model trained without copies gave the copies their original's label far more often than their own), and step 4 repeats that test.

**Why one problem at a time, starting with a naive baseline.** With three changes at once, one number cannot say which of them worked; an "obvious" fix can turn out to change nothing; and each decision in the final report needs its own measured effect. Step 2 therefore trains the simplest network on the data exactly as given: the reference point for everything after it.

### Still open

- We assume the original, unaltered image carries the right label and the copy the wrong one. Step 4 tests it. *Tested in step 4:* all normal images follow one labelling, with or without a copy; the copies are what contradicts it.
- Normal images may carry wrong labels that no repeat reveals. A model's confident disagreements with the labels can show them later.
- Compared with the team's first analysis (`src/RESEARCH_LOG.md` on `andre/main`, read after our findings were written): the same 996 copies with the same label swap and the same 332 aliens. New here: the size and the kinds of the difference between the test set and the training set, which the later review suspected but did not measure.

## Step 2: the naive baseline, E01 (26/11)

Notebook: [L02_naive_baseline.ipynb](L02_naive_baseline.ipynb). It runs in about 25 minutes on the laptop's Intel GPU and logs every epoch to `outputs/ladder/L02/run.log`:

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 src/ladder/L02_naive_baseline.ipynb
```

**Question.** What does the simplest reasonable CNN reach on the data exactly as given, and what does it learn from them? This is the reference point: every later step changes one thing and is compared with it.

**Course link.** Slides 07 (convolutional networks) and the lab of Lecture 6, "Convolutional Neural Networks": its `CNN` class and its training loop are used unchanged.

**Predictions** (Valeriia, before seeing any result): validation weighted F1 about 0.3; public leaderboard more than 0.15 below validation; on a bright copy the network answers the copy's own label.

### What we did

| What | Choice |
|---|---|
| Data | all 4,328 training images with the labels of `train.csv`: nothing removed, nothing relabelled |
| Input | 256 × 256 px averaged down to 128 × 128 px (every 2 × 2 block becomes its mean), RGB scaled to [0, 1]; no other normalisation, no augmentation |
| Split | random, stratified by label, seed 42: 3,462 training and 866 validation images |
| Model | the lab's `CNN` with 5 blocks, 433,578 parameters (figure below) |
| Training | Adam, learning rate 0.001, batches of 64, cross-entropy loss; up to 60 epochs; early stopping when the validation weighted F1 has not improved for 10 epochs, then the weights of the best epoch are restored |
| Repeats | seeds 42, 43, 44 on the same split: only the initial weights, the batch order and the dropout masks change |
| Machine | Intel iGPU (PyTorch XPU) in deterministic mode, so that a seed repeats a run exactly; about 11 s per epoch, 7 to 8 minutes per run |
| Checks before training | the untrained network has a loss of 2.3026 = ln 10 (it knows nothing); one batch of 64 images can be learned by heart (loss 0.0006), so the training loop works |

### The network

![Architecture](figures/L02_architecture.png)

- One block is a 3 × 3 convolution (small pattern detectors slid over the picture), a ReLU (only positive responses pass) and a 2 × 2 max pooling (the strongest response of every 2 × 2 square is kept, which halves the side).
- Block after block the picture shrinks, from 128 to 4 px a side, and the number of feature maps grows, from 3 to 256. The network keeps *what* it found and loses *where exactly*.
- One value of the last maps depends on a 94 × 94 px window of the input, so the last layer can use the whole galaxy.
- The 4 × 4 × 256 = 4,096 values are put in one row (flatten). Dropout switches a fifth of them off during training. One linear layer turns them into 10 scores (logits), one per class; the largest is the answer.
- 392,608 of the parameters are in the convolutions, 40,970 in the linear layer.

### Results

| Seed | Epochs run | Best epoch | Lowest validation loss at epoch | Validation weighted F1 |
|---|---|---|---|---|
| 42 | 43 | 33 | 10 | 0.457 |
| 43 | 42 | 32 | 10 | 0.476 |
| 44 | 38 | 28 | 6 | 0.449 |
| **mean ± std** | | | | **0.461 ± 0.014** |

The seed-42 network is the one we analyse and submit: accuracy 0.469, macro F1 0.399, weighted F1 0.457 on the validation part, and weighted F1 0.988 on its own training images.

![Curves](figures/L02_curves_seed42.png)

Blue: the 3,462 images the network learns from. Orange: the 866 validation images it never learns from. Left, the loss: the lower, the better. Right, the weighted F1: the higher, the better.

![Confusion matrix](figures/L02_confusion_matrix.png)

A row is the true class, a column the answer; the numbers are shares of the row, so the diagonal holds the right answers.

| Class | Validation images | Precision | Recall | F1 |
|---|---|---|---|---|
| 0 disturbed | 43 | 0.07 | 0.05 | 0.06 |
| 1 merging | 69 | 0.40 | 0.28 | 0.33 |
| 2 round smooth | 149 | 0.52 | 0.63 | 0.57 |
| 3 in-between smooth | 137 | 0.48 | 0.53 | 0.50 |
| 4 cigar smooth | 17 | 0.00 | 0.00 | 0.00 |
| 5 barred spiral | 117 | 0.44 | 0.32 | 0.37 |
| 6 tight spiral | 113 | 0.50 | 0.50 | 0.50 |
| 7 loose spiral | 95 | 0.36 | 0.52 | 0.42 |
| 8 edge-on, no bulge | 55 | 0.64 | 0.69 | 0.67 |
| 9 edge-on, bulge | 71 | 0.62 | 0.55 | 0.58 |

![Score by kind](figures/L02_score_by_kind.png)

Left: the share of right answers for each kind of image found in step 1. Right: what the network answers on bright copies, next to normal images of the same four classes.

| Kind of image | Training part | Validation part | Accuracy | Weighted F1 |
|---|---|---|---|---|
| normal | 2,409 | 590 | 0.458 | 0.445 |
| bright copy | 789 | 207 | 0.609 | 0.598 |
| alien | 263 | 69 | 0.145 | 0.133 |
| all | 3,462 | 866 | 0.469 | 0.457 |

**Predictions against results.** Weighted F1: 0.46, higher than the predicted 0.3. Bright copies: the copy's own label in 61 % of the cases, as predicted. Leaderboard: open until the file is uploaded.

### What the results mean

1. **The network learns something real, then learns by heart.** 0.46 is almost four times the random floor (0.122). But the curves show where learning stops. Up to epoch 10 the two losses fall together: what the network learns also holds for new images. After that the training loss goes to zero and the validation loss doubles. At the end the network scores 0.99 on its own images and 0.46 on new ones. *Why:* it has 433,578 adjustable numbers and sees 3,462 images, exactly the same pixels in every epoch. Learning each image by heart is then the easiest way to lower the loss, and nothing in this recipe prevents it except a dropout of 0.2 before the last layer.
2. **It is sure of itself when it is wrong.** Its mean confidence on validation images is 0.81, while 47 % of its answers are right; more than a third of the wrong answers come with a probability above 0.9. This is why the validation loss doubles while the validation F1 stays flat: the number of right answers does not change, the wrong ones are given with more and more confidence, and cross-entropy punishes exactly that.
3. **Simple shapes are learned; small classes and look-alike classes are not.** Best are the edge-on classes and round smooth (F1 0.57 to 0.67): a thin line and a round blob are easy to tell apart at 128 px. Worst are cigar smooth (none of 17 found) and disturbed (2 of 43), the two smallest classes. The mistakes stay inside the families of step 1: 2 ↔ 3 (smooth), 5 → 6 and both → 7 (spirals), 9 → 8 (edge-on). Inside a family the classes differ by fine detail, such as a bar or how tightly the arms are wound; that needs more examples or better features than this network has. Because the failing classes are small, weighted F1 (0.457) is hurt less than macro F1 (0.399).
4. **The network has learned the trap of step 1.** On bright copies it is "right" more often than on normal images (0.61 against 0.46), although a copy carries the swapped label. It answers the copy's label in 61 % of the cases and its original's label in 29 %; on normal images of the same four classes it gives the other label of the pair in only 14 %. So "bright and noisy" moves the answer to the other class of the pair: a shortcut that predicts the labels of the training set and says nothing about the galaxy. About 10 % of the test images are brighter than normal. If the originals carry the right labels (step 4 tests this), the shortcut answers them wrongly.
5. **0.46 is not a measurement of what Kaggle will see.**
   - It is a mixture of three scores: normal images 0.46 (68 % of the validation part), bright copies 0.61 (24 %), aliens 0.14 (8 %), the level of guessing. Copies push the score up about as much as aliens pull it down. The test set has no alien and hardly any image as bright as a copy.
   - The split leaks: 299 of the 866 validation images (35 %) show a picture that is also in the training part, 187 of the 207 copies among them.
   - The test set looks different: 57 % of its images are darker, blurred, brighter or recoloured (step 1). The validation part has none of that.
   - Early stopping picked the best of about 40 epochs on the same 866 images, which flatters the score a little.
6. **Chance moves the score by about ±0.014.** The three seeds differ only in initial weights and batch order. A later experiment has to differ by more than about 0.03 before we believe it.

### Compared with the team's first analysis

Read after our own result: `src/RESEARCH_LOG.md` on `andre/main`, entries E13 to E15. A CNN of similar size (0.58 M parameters, 128 px), trained on 1,779 cleaned images with flips and quarter turns and scored on the clean images of a group-aware validation fold, reached 0.59 after 30 epochs. With a longer training schedule, test-time augmentation and three seeds it reached 0.74 offline, and the ensemble of the three scored 0.67 on the public leaderboard. The team's leaderboard scores so far are 0.05 to 0.08 below their clean validation scores. These numbers cannot be compared directly with ours (other split, other training images), but they point where our next steps go: how we measure, what we train on, augmentation and the training recipe.

### What we do next

One change per step, each measured with the protocol that step 3 freezes, three seeds each, kept only if it beats the seed noise.

| Step | The one thing that changes | Problem of step 2 it attacks |
|---|---|---|
| 3 (E02) | Only the way of measuring: a picture and its copies stay on the same side of the split; the score is taken on normal images, and a second time on the same images altered like the test set. Both are compared with the leaderboard, then the protocol is frozen | a score that cannot be trusted (point 5) |
| 4 (E03) | The training set: aliens removed; bright copies removed, or kept with their original's label | the trap, and images that teach nothing (point 4) |
| 5 (E04) | Augmentation: flips, quarter turns and small shifts; then brightness, blur, colour and noise as found in the test set | learning by heart (point 1): the network never sees the same pixels twice; the different-looking test set |
| 6 (E05) | Test-time augmentation: the answers for flipped and turned versions of a test image are averaged | single answers that depend on chance |
| 7 (E06) | A better CNN and recipe, one change at a time: normalisation, batch norm, global average pooling, weight decay, a learning-rate schedule | learning by heart and over-confidence (points 1 and 2) |
| 8 (E07, if time) | Class weights or a balanced sampler | the small classes 0 and 4 (point 3) |
| 9, 10 (E08, E09) | A general-purpose pretrained network: first frozen with a new last layer, then fine-tuned | too few images to learn good features from scratch (points 1 and 3) |

### Still open

- The public leaderboard score of E01: `outputs/ladder/L02/submission_E01.csv` (14,736 rows, format checked) is ready and not uploaded yet. The second prediction waits for it.
- How much of the confusion 2 ↔ 3 and 5 ↔ 6 comes from the copies and how much from the classes looking alike: step 4 measures it by training without the copies. *Measured in step 4:* on normal images none of it comes from the copies; a network trained without them confuses the pairs as often.

## Step 3: honest measuring, E02 (27/11)

Notebook: [L03_honest_measuring.ipynb](L03_honest_measuring.ipynb). It runs in about 30 minutes on the laptop's Intel GPU and logs every stage to `outputs/ladder/L03/run.log`:

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 src/ladder/L03_honest_measuring.ipynb
```

**Question.** How good is the baseline really, and how do we measure every later step so that two numbers can be compared?

**Course link.** Slides 03, pp. 3–10 (generalisation, validation set, cross-validation) and the lab of Lecture 3.

**Predictions** (Valeriia, before seeing any result): the clean score is about the same as the naive 0.46; on test-like copies the score hardly falls (less than 0.03); brighter images hurt most; no prediction for the leaderboard.

### What we did

The model and the training recipe are those of E01, unchanged. Only the measuring changes.

| What | Step 2 (E01) | From step 3 on |
|---|---|---|
| Split | by file, at random | **by picture**: a picture and its copies always on the same side. Five folds, fold 0 is the validation side |
| Scored images | all 866 validation images | the 598 normal images of the validation side with a clear label |
| Scores | one | two: **clean** (the scored images as they are) and **test-like** (three copies of each, with the look of a random test image) |
| Bright copies and aliens of the validation side | scored | never scored; kept as diagnostics |
| Early stopping | on the 866 images | on the clean score; the test-like score never steers training |
| Uncertainty | spread of three seeds | spread of three seeds and a 95 % bootstrap interval over pictures |

![What the validation part of step 2 was made of](figures/L03_step2_validation.png)

Of the 866 validation images of step 2, only 478 were fair questions: normal pictures the network had never seen, with a label we trust. The new split keeps only this kind, by construction: 3,441 training images (2,399 normal, 776 bright copies, 266 aliens, as given), 887 on the validation side, 598 of them scored.

### What was done to the test images

To make copies that look like test images we first had to find out what the hosts did to them. Two new kinds of evidence, both from unlabelled images.

![Twins](figures/L03_twins.jpg)

**Twins.** Eight test images show the same picture as a normal training image. Each group of three panels: the training image, the test image, and the value of every pixel in the test image against its value in the training image. A straight line through the origin is a brightness factor (× 0.71, × 1.22); a straight line that misses the origin is lowered contrast; a curve bent upwards is a gamma below 1. Three twins have their colour channels in another order, three have stronger colours. The twins are evidence about the operations and nothing else: no test image gets a label from them.

![Colour of the objects](figures/L03_channel_evidence.png)

**Shuffled channels.** The light of stars and galaxies is orange-yellow or blue in normal images. The test set has four more colour clusters, exactly where the other channel orders put the orange one. Treated as a mix of the six orders, the test set is 66 % RGB and 6.5 % to 7.1 % for each of the five others: **a third of the test images have shuffled channels**. Step 1 could not see it: brightness, noise and colourfulness do not change when channels are swapped.

| Operation in the test set | How we know | In our copies |
|---|---|---|
| Brightness factor, gamma curve, lowered contrast (40 % of the test images carry a sign) | twins; background level against white point | yes: one tone curve, `y = 255 · k · (x / 255)^g` |
| Gaussian blur followed by noise of sigma 3 (28 % clearly, about half at all) | no test image has less noise than 3.0; on that floor the noise is fine-grained and uncorrelated between channels | yes, where the blur takes an image out of the normal range |
| Channel shuffle (34 %) | colour of the objects; 3 of 8 twins | yes |
| Saturation (3 of 8 twins), raised contrast | twins | no: it cannot be read from a single test image |
| Shift, zoom, flip | positions and sizes of the objects are as in training; twins are found only unflipped | not present |

Step 1 said that 57 % of the test images are altered. With the channel shuffle it is about three in four.

### The test-like copies

![Validation images and their copies](figures/L03_borrowed_looks.jpg)

Every copy **borrows the look of one randomly drawn test image**: its background level and white point if they are outside the range of normal training images, its sharpness if its noise is below that range, and a shuffled channel order with the share measured in the test set. Where the test image is inside the normal range, the copy is left alone (23 % of the copies). No strength is set by hand, and what comes together in the test set comes together in the copies.

Checks, on copies of training-side images:

- A classifier on the nine plain statistics of step 1 tells normal images from test images with AUC 0.90, and the copies from test images with 0.67. Closer, not identical.
- "Less colour", a kind of step 1 that we did not model, comes out almost by itself (5 % against 7 %: a blur removes colour noise). "More colour" does not (2 % against 6 %): that is the saturation change we leave out.
- The step 2 network answers our brighter copies with the same odd mix of classes as the real brighter test images.

### Results

![Estimates](figures/L03_estimates_vs_leaderboard.png)

| Network | Naive | Clean | Test-like |
|---|---|---|---|
| Step 2 network (E01), seed 42, the one submitted | 0.457 | 0.459 | 0.391 |
| Step 2 network, three seeds | 0.461 ± 0.014 | 0.453 ± 0.020 | 0.386 ± 0.019 |
| E02, seed 42 | – | 0.523 | 0.432 |
| E02, three seeds | – | 0.516 ± 0.011 | 0.426 ± 0.010 |

For seed 42 of the step 2 network, clean minus test-like on the same pictures is 0.068, with a 95 % interval from 0.044 to 0.094.

![What hurts](figures/L03_what_hurts.png)

The step 2 network on the same 478 images with one alteration at a time (mean of three seeds):

| Alteration | Weighted F1 | Loss | Share of the test set |
|---|---|---|---|
| none | 0.453 | – | – |
| darker | 0.452 | 0.001 | 21 % |
| brighter | 0.354 | 0.099 | 10 % |
| white point lowered | 0.445 | 0.008 | 9 % |
| blurred | 0.449 | 0.004 | 28 % |
| channels RBG, GRB, GBR, BRG, BGR | 0.356, 0.441, 0.229, 0.255, 0.205 | 0.156 on average | 34 % |
| saturation × 1.4, contrast × 1.3 (controls, not in the copies) | 0.449, 0.432 | 0.005, 0.021 | unknown |

![Clean and test-like score while training](figures/L03_two_scores.png)

E02 by seed:

| Seed | Epochs run | Best epoch | Clean | Test-like |
|---|---|---|---|---|
| 42 | 27 | 17 | 0.523 | 0.432 |
| 43 | 44 | 34 | 0.521 | 0.433 |
| 44 | 24 | 14 | 0.503 | 0.415 |
| **mean ± std** | | | **0.516 ± 0.011** | **0.426 ± 0.010** |

**Predictions against results.** Clean about the same as naive: right (0.459 against 0.457). Almost no loss on test-like copies: wrong, the loss is 0.07. Brighter hurts most: it is second; shuffled channels cost more. Leaderboard: open until the file is uploaded.

### What the results mean

1. **The naive score of step 2 was right by accident.** It mixed three scores, and the bright copies pushed it up as much as the aliens pulled it down. On the fair questions alone the same weights score the same 0.46. With another share of copies or aliens the two would have drifted apart.
2. **The network knows its pictures in one "outfit" only.** The same galaxies with the same labels cost it 0.07 as soon as they look like test images. *Why:* a network learns whatever predicts the labels of its training images, and there the channel order and the background level never change. Nothing forces it to look at the shape alone.
3. **Shuffled channels are the largest loss.** Swapping red and green costs almost nothing (the two channels look alike); every order that moves blue costs 0.10 to 0.25. A third of the test set is shuffled, so about 0.05 of the 0.07 comes from here. Step 1 did not know this alteration existed.
4. **Brighter comes second, blur costs nothing.** A brighter image costs 0.10, on a tenth of the test set. Step 1 expected blur to be the hard case and brightness the easy one; for this network it is the other way round. *Why:* at 128 px, after averaging 2 × 2 pixels, it uses no detail fine enough to be blurred away; but it has learned absolute pixel values, and a bright background had a meaning in its training set (point 5).
5. **The bright-copy trap is a rule, not only memory.** On copies of pictures it had trained on, the step 2 network answered the swapped label in 64 % of the cases. On the 220 bright copies of the new validation side, pictures E02 has never seen, it is 41 %, against 14 % for the "other label of the pair" on normal images of the same classes. So part of the 64 % was memory (the leak), and part is a learned rule: bright and noisy means the other class.
6. **0.52 for E02 is not progress over 0.46.** Same network, same recipe. What differs is the draw of the validation pictures (a score on 598 pictures is known to ± 0.04) and the epoch, which E02 chooses on its scored images (this flatters by about 0.016). On the 92 pictures that are validation pictures in both splits the two networks score the same (0.49 and 0.51). This is what a frozen protocol is for: from now on a difference between two numbers has to mean a difference between two models.
7. **Chance is larger than we thought.** The seeds move a score by ± 0.01, the draw of the pictures by ± 0.04. Later steps are compared on the same pictures (paired bootstrap), and small differences will stay undecided.

### The frozen protocol

In `src/ladder/protocol/`: `split.csv` (side and "scored" flag of every training image), `alterations.csv` (the 1,794 test-like copies, one row of parameters each), `leaderboard.csv` and `PROTOCOL.md` (the rules). Same images, same metric (weighted F1), same seeds (42, 43, 44) from now on; early stopping watches the clean score only; three checksums are asserted by every notebook before it scores anything.

Known limits: every brightened copy gets a gamma curve, although a gain is used too; saturation and raised contrast are left out (they cost this network at most 0.02); mild alterations that leave an image inside the normal range are not reproduced; the class shares of the test set are unknown; the comparison with the leaderboard rests on one point so far.

### Compared with the team's first analysis

Read after our protocol was frozen (`src/RESEARCH_LOG.md` on `andre/main`). The same idea for the split: `StratifiedGroupKFold` with five folds and fold 0 held out, 603 clean validation images there, 598 here (other pictures: his folds are dealt over all images, ours over the normal ones). He also compares models by a paired bootstrap, and stops early on a separate fold, which costs training images and avoids the flattery we measured. New here: the test-like score, the twins and the channel shuffle. His leaderboard scores are 0.05 to 0.08 below his clean validation scores; a third of the test set with shuffled channels would explain a gap of that size, and his models have probably not seen shuffled channels either.

### What we do next

| Step | The one thing that changes | What of step 3 it attacks |
|---|---|---|
| 4 (E03) | The training set: aliens removed; bright copies removed, or kept with their original's label | the learned rule "bright and noisy: the other class" (point 5) |
| 5 (E04) | Augmentation: flips, quarter turns, shifts; then the operations the twins showed, at the strengths measured here: channel shuffle, gain, gamma, contrast, blur with noise, saturation | points 2, 3 and 4: the network sees every picture in many outfits |
| 6 (E05) | Test-time augmentation: average the answers over flips and turns, and over channel orders | single answers that depend on chance |
| 7 (E06) | A better CNN and recipe; among the changes, scaling each image by its own background level and white point | the dependence on absolute brightness (point 4) |
| 9, 10 (E08, E09) | A pretrained network, frozen and then fine-tuned | too few images to learn good features from scratch |

One idea outside the ladder: the channel order of a test image can be estimated from the colour of its objects, so it could be put back before the network sees the image. To try after step 5, and to tell Andrea.

### Still open

- The public leaderboard score of E01: it decides which of the two estimates, clean or test-like, we report as "offline" from now on.
- A second point for that comparison: `outputs/ladder/L03/submission_E02.csv` is ready; uploading it costs one of the team's 20 daily submissions.
- Whether a gain or a gamma curve is the better imitation of brightened test images: the white point cannot tell once it is at 255.

## Step 4: cleaning the training set, E03 (28/11)

Notebook: [L04_cleaning.ipynb](L04_cleaning.ipynb). It runs in about 70 minutes on the laptop's Intel GPU (nine training runs of 5 to 10 minutes) and logs every stage to `outputs/ladder/L04/run.log`:

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 src/ladder/L04_cleaning.ipynb
```

**Question.** What do the 266 aliens and the 776 bright copies of the training side do to the network, and what should we do with them? And the assumption under every repair: which label of a pair is right, the original's or the copy's?

**Course link.** Slides 03, pp. 3–10 (generalisation, validation set). Label noise is not a course topic; the method is an ablation, one change per experiment, measured with the protocol of step 3.

**Predictions** (Valeriia, before seeing any result): without the aliens the scores get clearly better; the best test-like score belongs to the training set without the bright copies; a network that never saw a bright copy gives one its swapped label in between 14 % and 40 % of the cases.

### What we did

Step 3 changed the exam and left the textbook alone: E02 trained on the training side exactly as given. Here the network, the recipe (Adam, 128 px, batches of 64, early stopping with a patience of 10 on the clean score), the seeds (42, 43, 44) and the exam (598 scored images, 1,794 test-like copies, three checksums asserted) are those of E02. Only the training images change, one kind of problem at a time.

| Experiment | Training images | The one thing that changes |
|---|---|---|
| E02 (step 3, the reference) | 3,441: 2,399 normal, 776 bright copies with swapped labels, 266 aliens | – |
| **E03a** | 3,175: the aliens removed | no aliens |
| **E03b** | 2,399: the bright copies removed as well | no bright copies |
| **E03c** | 3,175: the images of E03a, the label of every bright copy swapped back (2 ↔ 3, 5 ↔ 6) | the labels of the copies |

![The three kinds of training images](figures/L04_kinds.jpg)

![The four training sets](figures/L04_training_sets.png)

- A third of the training images labelled "cigar smooth" are aliens (22 of 66). Bright copies are 34 % to 44 % of the images labelled 2, 3, 5 or 6, and half of the normal images of these classes have one.
- With the copies, the four classes fill about 60 % of the training set; among the normal images and among the scored validation images they are 48 %. E03b is the only variant with the class mix of the exam.
- The repair of E03c is a rule that code applies to every copy: swap the label back. It gives the label of the original for all 995 copies whose original has one clear label.
- E02 is not trained again: its stored answers give the scores of step 3 digit for digit. Run on the training set of E02, the training code of this notebook repeats the first two epochs of step 3 digit for digit (checked in the smoke test), so the three variants differ from E02 in their training images and in nothing else.
- Never scored, used as diagnostics: the 220 bright copies (of 153 pictures) and the 66 aliens of the validation side.
- **Written before the runs:** a difference counts when its 95 % interval on the same pictures does not contain zero and it is larger than the spread of the seeds; the aliens stay out unless removing them is decidedly worse; between removing and repairing the copies the decided winner is kept, and if nothing is decided, removing.

### Results

![Scores](figures/L04_scores.png)

| Experiment | Training images | Clean | Test-like |
|---|---|---|---|
| E02, as given | 3,441 | 0.516 ± 0.011 | 0.426 ± 0.010 |
| E03a, no aliens | 3,175 | 0.513 ± 0.009 | 0.435 ± 0.002 |
| **E03b, no aliens, no bright copies** | 2,399 | 0.512 ± 0.026 | **0.454 ± 0.010** |
| E03c, no aliens, copies relabelled | 3,175 | 0.504 ± 0.003 | 0.444 ± 0.003 |

Mean ± standard deviation of three seeds. Each of these numbers is known to about ± 0.03 (95 % bootstrap interval over the validation pictures), so the bars overlap almost completely. Two experiments are therefore compared on the same pictures:

![Paired comparisons](figures/L04_differences.png)

| Comparison | What changes | Clean: difference (95 % interval) | Test-like: difference (95 % interval) | Verdict |
|---|---|---|---|---|
| E03a − E02 | aliens removed | − 0.003 (− 0.027 to + 0.021) | + 0.008 (− 0.010 to + 0.028) | undecided |
| E03b − E03a | bright copies removed | − 0.001 (− 0.023 to + 0.022) | **+ 0.020 (+ 0.001 to + 0.038)** | test-like: counts, only just |
| E03c − E03a | labels of the copies swapped back | − 0.009 (− 0.033 to + 0.014) | + 0.009 (− 0.012 to + 0.029) | undecided |
| E03c − E03b | copies repaired instead of removed | − 0.008 (− 0.032 to + 0.015) | − 0.011 (− 0.032 to + 0.008) | undecided |
| E03b − E02 | aliens and copies removed | − 0.004 (− 0.028 to + 0.022) | **+ 0.028 (+ 0.008 to + 0.048)** | test-like: counts |
| E03c − E02 | aliens removed, copies repaired | − 0.012 (− 0.037 to + 0.012) | + 0.018 (− 0.003 to + 0.036) | undecided |

The nine runs took 21 to 37 epochs; none came near the limit of 60. At the kept epoch a network scores 0.68 to 0.95 on its own training images and about 0.5 on new ones, in every variant.

**The 220 bright copies of the validation side** (pictures no network has seen; mean of three seeds):

![Bright copies](figures/L04_bright_copies.png)

| Network | Bright copy: swapped label | Bright copy: label of the original | Bright copy: another class | The same pictures as normal images: own label, other label of the pair |
|---|---|---|---|---|
| E02 | 41 % | 43 % | 16 % | 47 %, 19 % |
| E03a | 42 % | 45 % | 13 % | 48 %, 20 % |
| **E03b** (never saw a bright copy) | **20 %** | 25 % | **55 %** | 49 %, 15 % |
| E03c | 35 % | 51 % | 14 % | 48 %, 21 % |

**The test-like copies, by what was done to them:**

![By alteration](figures/L04_by_alteration.png)

| Network | Accuracy on the 122 brightened copies (the same pictures as they are) | Brightened copy of classes 2, 3, 5, 6: other label of its pair (as it is) | Brightened copy of one of the other six classes: answered 2, 3, 5 or 6 (as it is) |
|---|---|---|---|
| E02 | 0.380 (0.514) | 27 % (18 %) | 34 % (14 %) |
| E03a | 0.415 (0.505) | 30 % (19 %) | 44 % (16 %) |
| **E03b** | 0.377 (0.473) | 18 % (20 %) | 17 % (20 %) |
| E03c | 0.464 (0.514) | 22 % (18 %) | 46 % (26 %) |

The last two columns rest on 66 and 56 copies: read the direction, not the digits.

**Predictions against results.** Aliens out, clearly better: wrong, nothing moves. Best test-like score without the copies: right (0.454; decidedly ahead of E03a and E02, not separated from E03c). Swapped label between 14 % and 40 %: right, 20 %.

### What the results mean

1. **Cleaning did not move the clean score.** All six clean differences are inside ± 0.012. *Why:* the exam holds neither aliens nor bright copies, and a network with 433,578 adjustable numbers has room to learn 1,042 bad images by heart next to the good ones. The bad images sat in corners of their own ("an alien head", "bright and noisy") and did not disturb what the network knows about a normal picture. What limits this network is that it learns its images by heart (0.68 to 0.95 on its own images, 0.5 on new ones), and cleaning does not touch that.
2. **Removing the bright copies is worth 0.02 to 0.03 on the test-like score.** + 0.028 against E02 (interval + 0.008 to + 0.048) and + 0.020 against E03a (+ 0.001 to + 0.038: it counts by our rule, and only just). The gain is spread over the kinds of copies (shuffled channels 0.39 against 0.34, two or three alterations 0.40 against 0.37, a little on the darker, blurred and untouched ones) and is *not* on the brightened ones, where we expected it (0.38 for both). We read twelve intervals; one that barely clears zero would be weak if it stood alone. It does not stand alone: points 3 and 5 show what changed inside the network.
3. **The trap was a learned rule, and it is gone.** Trained with swapped copies, a network gives a bright copy the swapped label in 41 % of the cases; trained without them, in 20 %, close to the 15 % of ordinary confusion inside a pair. On brightened test-like copies of the four classes the same: 27 % and 30 % for E02 and E03a against 18 % to 19 % for the same pictures as they are, and no difference for E03b.
4. **A network that never saw a bright image is lost on one.** E03b gives 55 % of the bright copies a class outside their pair (a quarter of its answers are "merging"; "barred spiral", the label of more than a quarter of the originals, comes in 1 %). Removing the copies removes a wrong rule; it does not teach the network what a galaxy looks like when it is bright. Every network still loses 0.05 to 0.13 of accuracy on a brightened copy and 0.16 to 0.23 on shuffled channels.
5. **Repairing the labels trades one shortcut for another.** E03c gives a bright copy the label of its original most often (51 %), but with bright images in four classes only, it has learned "bright: one of these four". A brightened picture of one of the *other six* classes is answered 2, 3, 5 or 6 in 46 % of the cases (the same pictures as they are: 26 %); in E03b, 17 % against 20 %. Step 1 feared exactly this. E03c also answers one of the four classes too often on normal images (52 %; they are 48 % of the scored images) and on the test set (47 % of its answers; 40 % to 41 % for the other three).
6. **The aliens taught nothing and cost nothing.** Every network answers the 66 aliens of the validation side at the level of guessing (0.10 to 0.13), whether it trained on 266 aliens or on none. The three networks that never saw one call an alien "merging" in about 60 % of the cases: two objects in one frame. Cigar smooth lost a third of its training images with the aliens, and its F1 shows no trace of it.
7. **The confusion 2 ↔ 3 and 5 ↔ 6 on normal images does not come from the copies** (the question step 2 left open). Without a single copy, E03b confuses the classes of a pair as often as E02: 9 % to 18 % of the images of a class against 11 % to 19 %. On normal images these classes are confused because they look alike.
8. **Single answers depend a lot on chance.** On the test set the seed-42 networks of the three variants give the same answer as E02 on 56 % to 63 % of the images.

### Which label is right

Both repairs assume that the normal image carries the right label and its bright copy the swapped one. Three measurements, none with a test label:

- **The copies, seen by a network that never met one (E03b):** the swapped label falls from 41 % to 20 %. So the swapped label has no support in the picture once the rule is not taught. But E03b reads bright images badly (point 4): 25 % for the label of the original against 20 % for the swapped one cannot settle the question.
- **The same pictures as normal images:** E03b gives them their own label in 49 % and the other label of the pair in 15 %.
- **Normal images with and without a copy.** Half of the normal images of classes 2, 3, 5, 6 have a bright copy. E03b, trained on normal images only, gives a scored image of these classes its own label in 50 % of the cases when the picture has a copy and in 52 % when it has none, and the other label of the pair in 14 % and 13 %. If the images with a copy carried the swapped label, half of the normal images of a pair would contradict the other half, and no network could tell the two classes apart on new normal images. It can: 51 % against 14 %. **All normal images follow one labelling; the copies are what contradicts it.**

Not provable offline: that the test labels follow the normal images. What speaks for it: a copy was made from its original (noise can be added to a picture, not taken away), every swap follows one fixed rule, and hardly any test image is as bright as a copy.

### Decision

By the rule written before the runs:

- **Aliens: out.** Removing them is not worse on any score, the test set has none, and nothing is lost.
- **Bright copies: removed (E03b).** Better on the test-like score, not worse on the clean one, no picture lost (every original stays), the class mix of the exam, and no rule tied to brightness. Repairing the labels (E03c) is not separated from it by the scores and brings the new shortcut of point 5.

From here on the ladder trains on the **2,399 normal images of the training side**. Submission file of E03b (seed 42: clean 0.534, test-like 0.462): `outputs/ladder/L04/submission_E03b.csv`, 14,736 rows, format checked, not uploaded.

### Compared with the team's first analysis

Read after our own result (`src/RESEARCH_LOG.md` on `andre/main`, entries E02 and E12). The teammate compared training sets with a classical model on 36 scalar features: cleaned against as given − 0.016 on his clean validation fold, 95 % interval − 0.044 to + 0.013, "no measurable effect"; without the copies 0.604, copies relabelled 0.603. The same answer as ours for a clean score, now also for a CNN that learns its images by heart: his log had left that as the next experiment ("cleaning may matter more for a high-capacity model that can memorise swapped labels"). On clean images it does not.

His test of the labels is sharper than our first measurement, because his features do not change with brightness: a model trained on normal images without a copy gives a bright copy the label of its original in 43 % of the cases and the copy's own label in 10 % (our CNN, on raw pixels: 25 % and 20 %, with 55 % for a third class). On normal images that have a copy his model gives the supplied label in 57 %, like on other normal images (54 %), and the swapped one in 5 %: the same conclusion as our third measurement.

New here: the test-like score, which is where the copies cost something; what the trap does to brightened images; and the shortcut that repaired copies create.

### What we do next

| Step | The one thing that changes | What of step 4 it attacks |
|---|---|---|
| 5 (E04) | Augmentation on the 2,399 normal images: flips, quarter turns, shifts; then the operations of the test set at the measured strengths (channel shuffle, gain, gamma, contrast, blur with noise, saturation) | learning by heart (point 1); brightness and channel order for *every* class (points 4 and 5). Brightening is safe now: no training image carries a label that depends on how bright it is |
| 6 (E05) | Test-time augmentation: average the answers over flips, turns and channel orders | single answers that depend on chance (point 8) |
| 7 (E06) | A better CNN and recipe; among the changes, scaling each image by its own background level and white point | the dependence on absolute brightness (point 4) |

### Still open

- The public leaderboard scores of E01 and of E03b: both files are ready, and the upload is Valeriia's. Until then neither the clean nor the test-like score is called "the" offline score. If the leaderboard follows the test-like score, step 4 gained 0.03; if it follows the clean score, nothing.
- The gain of E03b over E03a counts only just (interval + 0.001 to + 0.038). Three more seeds per variant would firm it up or dissolve it; the decision does not depend on it.
- Whether relabelled copies would help once augmentation shows bright images of every class (the shortcut of point 5 would have nothing to hold on to). Not planned: the copies add no new galaxy.
- Four normal training images carry a label that a repeat of the same picture contradicts (step 1, F4); they are still in the training set.
