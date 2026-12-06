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
| 4 | **E03b: E02 trained without aliens and without the 776 bright copies** (kept in step 4) | 0.512 ± 0.026 | 0.454 ± 0.010 | not submitted yet | the clean score does not move; the test-like score gains 0.03 over E02; the rule "bright and noisy: the other class" is gone |
| 4 | E03c: E02 trained without aliens, the bright copies given the label of their original | 0.504 ± 0.003 | 0.444 ± 0.003 | not submitted | not separable from E03b by the scores; it trades the trap for a new shortcut, "bright: one of four classes" |
| 5 | E04a: E03b with geometric augmentation (mirror, quarter turns, shift) | 0.677 ± 0.032 | 0.586 ± 0.026 | **0.5612** (seed 42, 1/12; that network: clean 0.646, test-like 0.560) | the first change that moves the clean score (+ 0.165); the network stops learning its training images by heart (0.93 on them before, 0.73 now); on the leaderboard it scores what its test-like score said, 0.085 below its clean score |
| 5 | **E04b: E04a with the looks of the test set in training** (kept) | 0.667 ± 0.004 | 0.644 ± 0.015 | **0.6574** (seed 42, 30/11; that network: clean 0.666, test-like 0.636) | the gap between the two scores closes (0.090 to 0.023); for this row the test-like score is not an independent judge, and on 1/12 the leaderboard confirmed its gain (+ 0.096 over E04a, seed 42); the class "disturbed" is all but lost, to tone and channel order together (follow-up of 30/11) |
| 5, follow-up | E04b with one operation of its look left out: tone, blur with noise, saturation, channel order (four diagnostic variants, no new recipe) | 0.657 to 0.696 | 0.622 to 0.647 | not submitted | no single operation costs the class "disturbed": it comes back when tone or channel order is left out, at about 0.02 of the test-like score (counts for channel order only); the recipe stays E04b |
| 6 | **E05a: the networks of E04b, every answer the mean over the eight symmetries of the image** (kept; nothing is trained) | 0.675 ± 0.011 | 0.660 ± 0.014 | not submitted yet | a small gain (clean + 0.009, undecided; test-like + 0.015, counts): the mean follows the majority of the views of each picture; what every view gets wrong stays wrong |
| 6 | E05b: E05a with every view in the six channel orders (48 views) | 0.665 ± 0.016 | 0.657 ± 0.014 | not submitted | nothing gained over E05a: the loss on shuffled images disappears by construction, and five views in wrong colours cost every image about as much |

Mean ± standard deviation of three seeds. *Clean*: normal validation images the network has never seen. *Test-like*: the same images with the look of random test images (step 3). The row of E01 was measured in step 3 on the 478 fair images of its own validation part; from E02 on every row is measured on the same 598 pictures of the frozen protocol, so only rows from E02 on can be compared with each other. The follow-up row of step 5 gives the range of the means of its four variants; each of them is in the table of that follow-up.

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

- The public leaderboard score of E01: it decides which of the two estimates, clean or test-like, we report as "offline" from now on. **Answered on 1/12 by another file:** E04a (step 5) scored 0.5612 on the leaderboard, its test-like score is 0.560 and its clean score 0.646. The leaderboard follows the test-like score.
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

## Step 5: augmentation, E04 (28/11)

Notebook: [L05_augmentation.ipynb](L05_augmentation.ipynb). It runs in about two hours on the laptop's Intel GPU (six training runs of 10 to 25 minutes) and logs every stage to `outputs/ladder/L05/run.log`:

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=14400 src/ladder/L05_augmentation.ipynb
```

**Question.** The network of step 4 learns its training images by heart (0.93 on them, 0.51 on new ones) and knows every picture in one look only (it loses 0.06 as soon as a picture looks like a test image). What does augmentation do to each of the two?

**Course link.** Slides 08, pp. 64–80: geometric and photometric transformations, the label must be preserved, invariance, overfitting, "watch out". Lab of Lecture 7, "Image Augmentation and Image Retrieval". The lab uses `torchvision.transforms`; here every operation is a few lines of `torch`.

**Predictions** (Valeriia, before seeing any result of E04): the clean score of E04a is a little better, by 0.03 to 0.10; the gap between the network's own training images and new ones stays at about 40 of 100 ("it will learn them by heart anyway, it only needs more epochs"); about half of the loss on test-like copies stays after E04b.

### What we did

The network, the 2,399 training images (E03b), the seeds (42, 43, 44) and the exam (598 scored images, 1,794 test-like copies, three checksums asserted) are those of step 4. Only what is done to a training image on its way to the network changes, one kind of change at a time. Nothing is stored and no image is added: at every epoch every training image gets a fresh random change. Validation and test images are never changed.

| Experiment | What is done to a training image | Aimed at |
|---|---|---|
| E03b (step 4, the reference) | nothing | – |
| **E04a** | a random symmetry of the square (mirror, 0 to 3 quarter turns) and a shift of up to 12 px | learning by heart |
| **E04b** | E04a, then a random look of the kind measured in the test set | the single look |

![The same eight training images, as each experiment shows them](figures/L05_first_batch.jpg)

- **E04a moves pixels and changes none**, so brightness, noise and colours stay what they were: 8 symmetries × 625 shifts = 5,000 variants of every image. No rotation by other angles and no zoom: both interpolate, which blurs, and blur is an alteration of the test set. The test set has no shift or flip (step 3), so E04a imitates nothing; it is aimed at overfitting.
- **E04b draws every strength from a measurement of step 3**, on images of every class (an augmentation function gets the image and never the label):

| Operation | How often | Strength | Measured in step 3 |
|---|---|---|---|
| Tone, one of four kinds: darker by gamma; darker by a factor; lower contrast; brighter by a factor with a gamma | 40 % | gamma 1.0 to 1.4; factor 0.7 to 1.0; contrast 0.7 to 1.0; factor 1.0 to 1.25 with gamma 0.8 to 1.0 | 40.4 % of the test images carry a sign of a tone change; the twins; backgrounds of 14.7 to 65 against a normal 33 |
| Saturation | 25 % | × 1.0 to × 1.5 | 3 of 8 twins (× 1.31, × 1.34, × 1.52): the least certain share |
| Gaussian blur, then noise | 30 % | sigma 0.5 to 2.0 px and noise of sigma 3 at full size | 28.5 % of the test images are smoother than normal; noise floor at 3.0 |
| Channel order | 1/3 | the five wrong orders equally often | 33.9 % of the test images |

![The operations of E04b on one image](figures/L05_looks.jpg)

- **Half size.** The network sees 128 px images. Noise of sigma 3 on four pixels averages to 1.5; a blur of sigma s at 256 px is matched at 128 px by sigma 0.2 + 0.4 · s (measured: less than one grey level from the protocol's image; the naive s / 2 is no blur at all at s = 0.5).
- **No row of `alterations.csv` is used in training.** Training looks are drawn from ranges; the test-like copies stay unseen combinations.
- **Decided and written down before any run:** the patience of 10 stays (it is the rule that ends a run); the cap on the epochs goes from 60 to 200 (it is a safety cap that no earlier run came near, so no earlier experiment would have ended differently); E04a is kept if decidedly better on a score and not decidedly worse on the other; E04b is kept if decidedly better on the test-like score and not decidedly worse on the clean one.
- **Checked:** without augmentation the new data set gives exactly the batches of step 4, and the training code repeats the first two epochs of E03b digit for digit (smoke test); the stored answers of E03b give its scores of step 4; the eight symmetries and the shifts leave the pixel values unchanged; our tone curve and channel order are the protocol's `tone` and `reorder`; 20,000 drawn looks have the planned shares.

### Results

![Scores](figures/L05_scores.png)

| Experiment | Clean | Test-like | Clean minus test-like | Epochs run |
|---|---|---|---|---|
| E03b, no augmentation | 0.512 ± 0.026 | 0.454 ± 0.010 | 0.058 | 27, 37, 34 |
| E04a, mirror, quarter turns, shift | 0.677 ± 0.032 | 0.586 ± 0.026 | 0.090 | 71, 107, 70 |
| **E04b, E04a and the looks of the test set** | 0.667 ± 0.004 | **0.644 ± 0.015** | 0.023 | 83, 85, 90 |

Mean ± standard deviation of three seeds. Of 100 new normal pictures the three networks answer 53, 68 and 69 right; of 100 pictures in the look of the test set, 46, 59 and 66.

![Paired comparisons](figures/L05_differences.png)

| Comparison | What changes | Clean: difference (95 % interval) | Test-like: difference (95 % interval) | Verdict |
|---|---|---|---|---|
| E04a − E03b | mirror, quarter turns, shift | **+ 0.165 (+ 0.135 to + 0.195)** | **+ 0.132 (+ 0.107 to + 0.159)** | both count |
| E04b − E04a | the looks of the test set | − 0.010 (− 0.034 to + 0.013) | **+ 0.058 (+ 0.033 to + 0.081)** | clean: undecided; test-like: counts |
| E04b − E03b | both | + 0.155 (+ 0.124 to + 0.187) | + 0.190 (+ 0.162 to + 0.219) | both count |

![Training and validation scores while training](figures/L05_two_scores.png)

No run came near the cap of 200; the old cap of 60 would have cut off all six (kept epochs 60 to 97).

**Its own training images against new ones** (kept weights, the training images as they are, dropout off):

![Own training images against new ones](figures/L05_own_against_new.png)

| Weighted F1 on | E03b | E04a | E04b |
|---|---|---|---|
| its own training images | 0.93 | 0.73 | 0.71 |
| its own training images, turned by a quarter | 0.47 | 0.73 | 0.71 |
| new images (clean) | 0.51 | 0.68 | 0.67 |
| new images in the look of the test set | 0.45 | 0.59 | 0.64 |

**The test-like copies, by what was done to them** (accuracy on the copies, in brackets the same pictures as they are):

![By alteration](figures/L05_by_alteration.png)

| Copies | E03b | E04a | E04b |
|---|---|---|---|
| brighter only (122) | 0.38 (0.47) | 0.54 (0.66) | 0.66 (0.66) |
| channels only (323) | 0.39 (0.56) | 0.49 (0.69) | 0.65 (0.70) |
| two or three alterations (428) | 0.40 (0.51) | 0.50 (0.69) | 0.64 (0.68) |
| darker (265) | 0.50 (0.51) | 0.66 (0.72) | 0.71 (0.73) |
| blur only (239) | 0.54 (0.55) | 0.69 (0.68) | 0.68 (0.68) |

**Does the answer change when the picture changes?** (the 598 scored images)

![Same answer for all symmetries, for all channel orders](figures/L05_consistency.png)

| | E03b | E04a | E04b |
|---|---|---|---|
| the same answer for all 8 symmetries of a picture | 21 % | 62 % | 61 % |
| the same answer for all 6 channel orders | 31 % | 31 % | 80 % |
| accuracy in the five wrong channel orders (as it is: 0.53, 0.68, 0.69) | 0.38 | 0.48 | 0.65 |

**The 220 bright copies of the validation side** (never scored; about twice as bright as anything E04b draws):

| | E03b | E04a | E04b |
|---|---|---|---|
| a bright copy gets the label of its original | 25 % | 10 % | 25 % |
| the swapped label of its pair | 20 % | 8 % | 9 % |
| a class outside the pair | 55 % | 82 % | 66 % |
| the same pictures as normal images: own label | 49 % | 72 % | 73 % |

A brightened test-like copy of one of the other six classes is answered 2, 3, 5 or 6 in 17 % of the cases by E04b, and so are the same pictures as they are (17 %): level, as it must be (E03b: 17 % and 20 %).

![F1 per class](figures/L05_per_class.png)

**Predictions against results.** E04a a little better, 0.03 to 0.10: the direction is right, the size is not (+ 0.165). The gap to its own training images stays: wrong, it fell from 41 to 5 of 100. Half of the loss on test-like copies stays: close (of 7 lost pictures in 100, 2 are still lost).

### What the results mean

1. **Mirror, quarter turns and shifts are the first change on the ladder that moves the clean score.** + 0.165, five times the spread of the seeds; in step 4 nothing moved it by more than 0.012. *Why:* the test and validation galaxies are new galaxies, and what limited the network was that it knew 2,399 arrays of pixels, not galaxies.
2. **They work by ending the learning by heart, and the gap closes from both sides.** On its own training images the network falls from 0.93 to 0.73, on new images it rises from 0.51 to 0.68. E03b recognises its own training images only as it saw them: turned by a quarter they score 0.47, like strangers. *Why:* with 5,000 variants of every image nothing can be remembered image by image; what the network learns instead has to hold for every variant, and that also holds for a galaxy it has never seen.
3. **Geometric augmentation teaches nothing about looks.** E04a is better on every kind of test-like copy, because it reads galaxies better, but it loses *more* than E03b to a change of look (0.20 against 0.17 on shuffled channels), and its gap between the two scores grows to 0.090.
4. **The looks of the test set close most of that gap** (0.090 to 0.023) and cost nothing measurable on normal images (− 0.010, undecided). The loss to brightening is gone; of the loss to shuffled channels, 0.05 of 0.20 stays.
5. **For E04b the test-like score is not an independent judge.** The looks of training and the looks of the copies come from the same measurements of step 3. + 0.058 says "the network learned the operations we modelled"; whether the real test set is made of them, only the leaderboard can say. For E04a both scores are independent. **The leaderboard said so on 1/12** ("The second public score" below): between the two uploaded networks the looks are worth + 0.096 there, against + 0.076 on our test-like copies.
6. **Invariance is partial.** Trained on all eight symmetries, the network gives the same answer to all eight for six pictures in ten; in the six channel orders, for eight in ten. The slides warn that invariance "might not always be achieved in practice" (08, p. 74). Averaging the eight answers is step 6.
7. **Augmentation teaches the range that is shown, not the idea behind it.** We expected E04b to read the bright copies better. It does not: the label of the original in 25 % of the cases, as for E03b, and a class outside the pair in 66 %. A copy is about twice as bright as its original (background 59 to 87; the brightest look of E04b gives 62). Inside the range of the test set the loss is gone, outside it nothing was learned.
8. **A look can destroy a class.** With the looks in training the class "disturbed" is all but lost: F1 0.33 for E04a, 0.08 for E04b, in all three seeds; E04b answers "disturbed" for 1 % of the images, where the class is 6 %. Our guess on 28/11 was that darker tone, lower contrast and blur with noise hide the faint outer parts by which a disturbed galaxy is recognised (the warning of slides 08, pp. 68–69). Measured on 30/11 (follow-up below): it is not one operation. The class is lost when tone and channel order are in the look together and comes back in full when either is left out, so "tone hides the faint outer parts" is not the whole reason. The class weighs 0.015 of the weighted F1.
9. **The classes are treated alike.** Brightening pulls no class towards 2, 3, 5 or 6 any more, and the two classes of a pair are confused far less (round answered in-between in 9 % of the cases before, 0.4 % now).
10. **Training takes two to three times as many epochs, and where a run stops is partly luck.** The same recipe gave 0.646 at epoch 61 (seed 42) and 0.710 at epoch 97 (seed 43): a run ends when ten epochs bring no new best score, and on 598 images the score wobbles. One run sat on the starting plateau (one class for every image) for eight epochs; two more and early stopping would have ended it before it had learned anything.
11. **What limits the network now is no longer memory.** All four scores of E04b lie between 0.64 and 0.71. It is hardly better on its own images than on new ones: too simple, or too little trained, for the task.

### Decision

By the rule written before the runs: **E04a is kept over E03b** (decidedly better on both scores) and **E04b over E04a** (decidedly better on the test-like score, not decidedly worse on the clean one). From here on the ladder trains with the augmentation of E04b. Submission file of E04b (seed 42: clean 0.666, test-like 0.636): `outputs/ladder/L05/submission_E04b.csv`, 14,736 rows, format checked, uploaded on 30/11 (public score 0.6574, see below); the file of E04a is written too. Two things stay open with this decision: the leaderboard has to say whether the test-like gain is real (point 5; it did on 1/12, see "The second public score" below: the gain is real), and the lost class has to be looked into before the looks are taken for granted (point 8; done on 30/11, see the follow-up below: the recipe stays).

### The first public score (30/11)

Valeriia uploaded `submission_E04b.csv` on 30/11: **public leaderboard 0.6574** (computed by Kaggle on 40 % of the test images).

| The network of E04b, seed 42 | Weighted F1 |
|---|---|
| clean validation images | 0.666 |
| **public leaderboard** | **0.657** |
| test-like copies | 0.636 |

The public score lies between our two offline scores: 0.009 below the clean one and 0.021 above the test-like one. Both distances are inside the 95 % intervals of the offline scores (about ± 0.03), so this one point does not tell which of the two the leaderboard follows. What it tells: neither of them flatters this network. The teammate's CNN trained with geometric augmentation only lost 0.079 from its clean validation score to the leaderboard (next section). Whether the looks of the test set are what makes the difference is answered by the file of E04a (seed 42: clean 0.646, test-like 0.560): a public score near 0.56 would say that the test-like score is the one to follow and that the gain of the looks is real; a score near 0.65, that the clean score is.

### The second public score (1/12): the leaderboard follows the test-like score

Valeriia uploaded `submission_E04a.csv` on 1/12: **public leaderboard 0.5612**.

| Seed 42, one answer per image | clean | test-like | public leaderboard |
|---|---|---|---|
| E04a: geometric augmentation only | 0.646 | 0.560 | **0.561** |
| E04b: E04a and the looks of the test set | 0.666 | 0.636 | **0.657** |
| what the looks give | + 0.021 | + 0.076 | **+ 0.096** |

For the network that never saw a look the test-like score is right to 0.001 and the clean score is 0.085 too high. The gain of the looks, which our own test-like copies could not judge independently, is real: + 0.096 on the real test set. So from here on the test-like score is the one to read first, and a clean gain that the test-like score does not share is not a gain on the leaderboard. Two points and one seed each: the public score rests on about 5,900 test images (standard error about 0.006), and seeds 43 and 44 were not uploaded.

It also decides the question left by the follow-up of 30/11 (next section). The rule, written before the score was known: at 0.61 or above tone is left out of the looks, below it E04b stays. E04b stays (Valeriia, after seeing the score: «тогда оставим как есть»); the class "disturbed" is taken up in step 7, by taking the tone change out of an image at the input instead of out of the training.

### Follow-up (30/11): which look costs the class "disturbed"?

Notebook: [L05b_looks_ablation.ipynb](L05b_looks_ablation.ipynb). Twelve training runs of 11 to 30 minutes, four and a quarter hours on the laptop's Intel GPU; it logs every stage to `outputs/ladder/L05b/run.log`:

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=43200 src/ladder/L05b_looks_ablation.ipynb
```

**Question.** Point 8 above: with the looks in training the class "disturbed" is all but lost. Of its 37 scored pictures E04a recognises 7, 8 and 10 (seeds 42, 43, 44), E04b 3, 1 and 1. Which of the four operations of a look does it, and what would leaving it out cost?

**Two explanations to tell apart.** (1) One operation hides what makes the class: darker tone, lower contrast and blur fade the faint outer parts, so the label can no longer be read (slides 08, pp. 68–69). (2) The class was at the edge already and any harder training loses it: E03b, with no augmentation, recognised 6, 8 and 3 of the 37.

**Prediction** (Valeriia, 30/11, before any run): leaving out tone gives back most of the class, and all of it comes back (7 to 10 of the 37).

**What we did.** An ablation: E04b trained again four times, each time with one operation of its look left out and everything else as it was (network, 2,399 training images, seeds, stopping rule, both scores of the frozen protocol). E04a and E04b were not trained again. Saturation and channel order touch no faint structure, so they were the controls; a control is needed because leaving any operation out also leaves more images without a look (21 % in E04b, 28 % to 35 % in a variant). The look of an image is drawn exactly as in E04b and the left-out operation is then put back to "no change": for the same seed every training image gets the very geometric change and the very other operations E04b gave it (checked image by image over an epoch). With nothing left out the code repeats the first three epochs of E04b to the last digit.

![The same eight training images as E04b and each variant show them](figures/L05b_first_batch.jpg)

**Mind the noise.** Measured on the stored answers before any run: on seed 42 alone even the known difference between E04a and E04b (7 recognised against 3) cannot be told from zero (F1 of the class + 0.14, interval − 0.06 to + 0.33); with three seeds it is clear (+ 0.25, + 0.12 to + 0.37). So: three seeds per variant, twelve runs. Decided before the runs as well: an operation "gives the class back" if the F1 of the class rises against E04b on the same pictures, with an interval above zero and by more than the seeds spread; "all of it" if the variant is then not decidedly below E04a.

**Results.**

![Six measurements, the same six bars in each](figures/L05b_summary.png)

| Mean of three seeds | E04b: all four | − tone | − blur with noise | − saturation | − channel order | E04a: no looks |
|---|---|---|---|---|---|---|
| disturbed pictures recognised, of 37 | 1.7 | **7.3** | 4.3 | 3.0 | **10.3** | 8.3 |
| the same, by seed | 3, 1, 1 | 9, 7, 6 | 3, 6, 4 | 7, 1, 1 | 7, 8, 16 | 7, 8, 10 |
| F1 of "disturbed", clean | 0.08 | 0.28 | 0.16 | 0.13 | 0.35 | 0.33 |
| against E04b, same pictures (95 % interval) | – | + 0.21 (+ 0.10 to + 0.30) | + 0.08 (+ 0.001 to + 0.17) | + 0.05 (+ 0.003 to + 0.10); the seeds spread by 0.13 | + 0.27 (+ 0.15 to + 0.40) | + 0.25 (+ 0.12 to + 0.37) |
| by the rule written before the runs | – | back, all of it | back, a part | undecided | back, all of it | – |
| "disturbed" among the answers on the 14,736 test images (no labels) | 1.2 % | 3.5 % | 2.5 % | 1.3 % | 5.3 % | 5.1 % |
| clean weighted F1 | 0.667 ± 0.004 | 0.679 ± 0.023 | 0.667 ± 0.016 | 0.657 ± 0.035 | 0.696 ± 0.016 | 0.677 ± 0.032 |
| test-like weighted F1 | 0.644 ± 0.015 | 0.625 ± 0.034 | 0.647 ± 0.029 | 0.626 ± 0.031 | 0.622 ± 0.004 | 0.586 ± 0.026 |

**What leaving an operation out costs** (the variant against E04b on the same pictures):

| Left out | Clean score | Test-like score | Accuracy on the copies that carry the operation |
|---|---|---|---|
| tone | + 0.013 (− 0.008 to + 0.033), undecided | − 0.020 (− 0.038 to + 0.001), undecided | 0.605 against 0.671 on 726 copies: − 0.066, clear of zero; on the brightened ones 0.51 against 0.66 |
| blur with noise | + 0.001, undecided | + 0.002, undecided | 0.650 against 0.640 on 498 copies: not clear of zero |
| saturation | − 0.009, undecided | − 0.018, undecided (smaller than the seed spread) | cannot show: the copies of the protocol carry no change of saturation |
| channel order | **+ 0.029 (+ 0.006 to + 0.052), counts** | **− 0.022 (− 0.044 to − 0.0003), counts, by a hair** | 0.502 against 0.645 on 613 copies: − 0.142, clear of zero |

![Test-like copies by what was done to them](figures/L05b_by_alteration.png)

**Prediction against result.** Leaving out tone gives the class back, all of it: right (7.3 of 37, a difference that counts). But tone is not the answer: leaving out channel order, a control, gives back at least as much.

**What the results mean.**

1. **No single operation costs the class.** In the six recipes it is lost, or mostly lost, whenever tone and channel order are both in the look (recognised of 37: E04b 1.7, without saturation 3.0, without blur 4.3), and it is there whenever one of the two is missing (7.3 and 10.3) or both (E04a, 8.3). The share of "disturbed" among the test answers, on 25 times as many images and with no labels, puts the six recipes in the same order.
2. **"Tone hides the faint outer parts" is not the whole reason.** Channel order dims nothing and blurs nothing. Nor is it "any milder training": without saturation nothing comes back that can be decided.
3. **Why the two together, we can only guess.** They are the two strong operations of the look, drawn for 40 % and 33 % of the images, and the two the baseline of step 3 could not stand. One reading: the network knows a disturbed galaxy by the brightness of its faint parts and by its colour; tone makes the first unreliable, channel order the second, and the class holds while one of them does. Another: two hard invariances at once are too much for this small network next to its hardest class. Not told apart here. The opposite design would tell (E04a plus tone, plus channel order, plus both), and would also show whether the two alone are enough, which no recipe here tested.
4. **The two operations that cost the class are the two the test set asks for.** Of the test-like copies, four in ten carry a changed tone and a third shuffled channels. A network that was not shown the operation loses on those copies: 0.066 of accuracy without tone, 0.142 without channel order. With the class back, both variants are still about 0.02 lower on the test-like score (channel order: counts, by a hair; tone: undecided). The class is 6 % of the scored images: at the level of E04a it is worth about 0.015 of weighted F1.
5. **Showing shuffled channels has a price on normal images.** Without it the clean score is 0.696, + 0.029 over E04b (counts), the highest of the ladder so far.
6. **Blur with noise buys nothing we can measure,** on either score or on the blurred copies, and it costs a part of the class, by an interval that barely clears zero.
7. **37 pictures need three seeds and a control.** Seed 42 alone would have said that leaving out saturation gives the class back (7 recognised) and leaving out blur does not (3). With tone and blur only, without the controls, the result would have read as a proof of the explanation we started with.

**Decision.** By the rule written before the runs this experiment changes no recipe: the ladder still trains with E04b. What the result points to is another place to deal with the two operations: take them out of an image before the network sees it, instead of teaching them by augmentation. For tone that is scaling each image by its own background level and white point (planned for step 7); for channel order, estimating the order of a test image and putting it back (an idea of step 3, not tried). The twelve networks are saved in `outputs/ladder/L05b/` and can be scored that way without new training.

**Compared with the team's analysis** (read after our own result). The teammate's notes call class 0 "the dominant failure mode" of his models (`docs/research/opus_model_error_complementarity.md` on `andre/research/galaxy-morphology-classification`): recall 0.28 for one family, its images answered loose spiral or smooth, as ours are. A review in his research archive (`research_archive/dell/wave10_heterogeneous_integration_20261127/` on `andre/research/galaxy-modern-cnn-hybrid`) looks at one of his models after training with channel permutation and blur: "training with permutation alone already causes most of the clean recall loss" of class 0, colour is "a supported contributor", and the evidence "disfavors blur as a necessary cause". That fits what we measured for channel order and for blur. New here: the controlled comparison, one operation left out at a time with three seeds and two controls; that in our network tone weighs as much as channel order, and that it takes both; and what each of them is worth on the copies that carry it.

### Compared with the team's first analysis

Read after our own result (`src/RESEARCH_LOG.md` on `andre/main`, entries E13 and E15). The teammate's small CNN (0.58 M parameters) was trained with the same kind of geometric augmentation from the start (the eight symmetries and a cyclic shift of ± 8 px), so his log has no "with against without". A first run of at most 30 epochs with a patience of 6 gave 0.590 on his clean validation fold, "still improving at epoch 30; inner-validation F1 very noisy". A second run of 80 epochs with a warm-up, a cosine decay of the learning rate and label smoothing gave 0.736 ± 0.013: "most of the gain arrives while the learning rate decays". Our E04a, with a constant learning rate and a patience of 10, sits between the two (0.677 ± 0.032), and its seeds spread as his note on the noisy validation score predicts. His test-time augmentation over the eight symmetries changed his score by less than 0.02.

One number of his fits ours: his CNN trained with geometric augmentation only scored 0.745 on clean validation images and 0.666 on the public leaderboard, a gap of 0.079. Our E04a, also geometric only, loses 0.090 from the clean to the test-like score. New here: the effect of the geometric change alone (+ 0.165), the measurement of learning by heart on the network's own images, the looks of the test set in training (+ 0.058 on the test-like score) with what they repair and what they break, and how much invariance is actually reached.

### What we do next

| Step | The one thing that changes | What of step 5 it attacks |
|---|---|---|
| 6 (E05) | Test-time augmentation: the network answers the eight symmetries of an image and the answers are averaged (and, as a second experiment, the channel orders) | invariance is partial (point 6): four pictures in ten change their answer when turned |
| 7 (E06) | A better CNN and recipe, one change at a time: batch norm and global average pooling, weight decay, a learning-rate schedule and the stopping rule (chosen by cross-validation on folds 1–4), 256 px input, scaling each image by its own background and white point | the network is no longer limited by memory (point 11); the stopping point is partly luck (point 10); a look outside the shown range is not read (point 7) |
| done on 30/11 (follow-up above) | Which operation of E04b costs the class "disturbed": one operation left out at a time | point 8: no single one, tone and channel order together; the recipe stays |

### Still open

- The public leaderboard scores of E03b and E01: E04b has 0.6574 (30/11) and E04a 0.5612 (1/12; see "The second public score"); the other files are ready, and the upload is Valeriia's. They would add two points to the comparison of the offline scores with the leaderboard.
- Why tone and channel order together lose the class "disturbed" (follow-up of 30/11): two readings, not told apart. The opposite design (E04a plus tone, plus channel order, plus both; nine runs, about three and a half hours) would tell. Whether the cost of leaving one of them out is real on the test set was not known when this was written: no variant was uploaded. **Decided on 1/12** by the public score of E04a and the rule written before it: E04b stays as it is.
- The spread of E04a (0.646 to 0.710) comes with the stopping rule, which was kept on purpose; step 7 looks at it.
- The share of the saturation change (25 %) rests on three twins of eight.
- The shift wraps around the border: a star near the border can be cut in two. No effect was looked for.

## Step 6: test-time augmentation, E05 (30/11)

Notebook: [L06_test_time_augmentation.ipynb](L06_test_time_augmentation.ipynb). Nothing is trained. It ran in 29 minutes on the laptop's Intel GPU while another notebook was training on it, and logs every stage to `outputs/ladder/L06/run.log`:

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 src/ladder/L06_test_time_augmentation.ipynb
```

**Question.** The network of step 5 was trained on all eight symmetries of every image, and still gives the same answer to all eight for only 61 of 100 pictures, with the same accuracy in every orientation. What is gained when it answers every view and the answers are averaged? And does the same work for the channel orders, which a third of the test images have shuffled?

**Course link.** Slides 08, pp. 81–84: a CNN trained with augmentation "won't achieve perfect invariance"; classify the augmented views of a test image and aggregate the posterior vectors, for example by their average; useful where the predictions are unsure, costly, no class-specific transformation at test time. Lab of Lecture 7, "Image Augmentation and Image Retrieval": `tta_probabilities`.

**Predictions** (Valeriia, 30/11, before any result of E05): the eight symmetries leave the accuracy where it is, 68 to 69 of 100 ("every view is equally accurate, so the mean is no more accurate than any of them"); the channel orders on top raise the test-like score and leave the clean one; the class "disturbed" comes back in part, 6 or more of its 37 pictures.

### What we did

The three networks of E04b (seeds 42, 43, 44) with the weights that step 5 saved, and the exam of the frozen protocol (598 scored images, 1,794 test-like copies, three checksums asserted). **Nothing is trained and no image is added:** only the way a network answers changes.

| Experiment | How a network answers one image | Forward passes per image |
|---|---|---|
| E04b (step 5, the reference) | once, the image as it is | 1 |
| **E05a** | the mean of its probabilities for the eight symmetries of the image (mirrored or not, 0 to 3 quarter turns) | 8 |
| **E05b** | E05a, with every one of the eight views in each of the six channel orders | 48 |

![One network asked eight times about one galaxy](figures/L06_one_picture.jpg)

- **The views.** The eight symmetries are exactly the set that training drew from; they move pixels and change none; all of them are taken and nothing is drawn at random. The channel order is the one alteration of the test set that is exact and comes from a finite set. No shifts (a third family: its own experiment, not done) and no tone, saturation or blur (they change pixel values at random and can only remove information).
- **What is averaged: the probabilities,** every view with the same weight (slides 08, p. 82; the lab). A vote throws away how sure each view is, and it ties: in the picture above four views say "merging" and four "in-between smooth"; the mean says 47 % against 45 %, and is right. A logit has no bound, so one view could outvote seven.
- **Decided and written down before any result:** the views, the aggregation and the rule. E05a is kept if a difference counts in its favour on at least one score and none counts against it. The channel orders are kept if a difference counts in their favour on the test-like score and none against them on the clean one; if nothing counts, the variant with fewer views stays.
- **Rule 7, clause (2), in this step.** Both sides of a comparison are the same three networks, so the luck of training is in both scores and drops out of their difference. The spread that matters is that of the three per-seed differences, and the three must agree in sign. The spread of the scores, which step 5 used, is printed next to it; the two readings agree on every verdict the rule uses.
- **Checked:** the reloaded weights give the stored answers of step 5 for all nine networks (no answer differs on the scored images, the copies, the bright copies or the aliens), and on the test set the stored probabilities, bit for bit; the eight symmetries and the six channel orders are closed sets; E05a gives a mirrored and turned image the probabilities of the image itself, and E05b does the same for a shuffled one (measured on all 598 scored images); a copy whose only alteration is the channel order gets from E05b the answer of its original (0 of 969 differ).
- **Comparison only:** E04a and E03b answer with the same views. They decide nothing.

### Results

![Scores](figures/L06_scores.png)

| Way of answering | Forward passes | Clean | Test-like | Right of 100, clean | Right of 100, test-like |
|---|---|---|---|---|---|
| E04b, one answer | 1 | 0.667 ± 0.004 | 0.644 ± 0.015 | 68.5 | 66.2 |
| **E05a, mean of 8 symmetries** | 8 | 0.675 ± 0.011 | **0.660 ± 0.014** | 69.6 | 67.9 |
| E05b, mean of 8 symmetries × 6 channel orders | 48 | 0.665 ± 0.016 | 0.657 ± 0.014 | 68.5 | 67.5 |
| diagnostic: mean of the 6 channel orders alone | 6 | 0.645 ± 0.007 | 0.640 ± 0.011 | 66.3 | 65.6 |

Mean ± standard deviation of three seeds.

![Paired comparisons](figures/L06_differences.png)

| Comparison | What changes | Clean: difference (95 % interval; by seed) | Test-like: difference (95 % interval; by seed) | Verdict |
|---|---|---|---|---|
| E05a − E04b | the eight symmetries | + 0.009 (− 0.005 to + 0.022; − 0.001, + 0.010, + 0.017) | **+ 0.015 (+ 0.004 to + 0.027; + 0.012, + 0.020, + 0.014)** | clean: undecided; test-like: counts |
| E05b − E05a | the six channel orders on top | − 0.010 (− 0.023 to + 0.003; − 0.017, − 0.004, − 0.008) | − 0.003 (− 0.011 to + 0.005; − 0.005, + 0.001, − 0.005) | both undecided |
| E05b − E04b | both | − 0.001 (− 0.015 to + 0.012) | + 0.013 (+ 0.001 to + 0.024) | clean: undecided; test-like: counts with the spread of the three differences (0.008), undecided with the spread of the scores (0.015) |
| the channel orders alone − E04b | diagnostic | **− 0.022 (− 0.031 to − 0.013)** | − 0.004 (− 0.011 to + 0.003) | clean: counts against them; test-like: undecided |

**Which answers change** (of 100 images, mean of three seeds). With the eight symmetries, 11.6 answers change on normal pictures: 4.6 from wrong to right, 3.5 from right to wrong, 3.5 from one wrong class to another. On the test-like copies: 5.2 against 3.4.

![Where the averaging helps](figures/L06_where_it_helps.png)

| The eight views of a picture (three networks together) | Pictures of 100 | Answered right by one view | Answered right by the mean |
|---|---|---|---|
| all eight right | 50 | 100 % | 100 % |
| a right majority (5 to 7 right) | 16 | 81 % | 99 % |
| four right, four wrong | 3 | 55 % | 65 % |
| a wrong majority (1 to 3 right) | 11 | 29 % | 8.5 % |
| none right | 19 | 0 % | 0 % |

By how sure the plain answer is: where its probability is below 0.4 (10 pictures of 100) the accuracy goes from 0.42 to 0.48; between 0.4 and 0.6 (28 pictures) from 0.49 to 0.50; above 0.6 (62 pictures) nothing moves.

![The first pictures that the mean corrects, and that it spoils](figures/L06_corrected_spoiled.jpg)

**The test-like copies, by what was done to them** (accuracy on the copies; in brackets the same pictures as they are, answered the same way):

![By alteration](figures/L06_by_alteration.png)

| Copies | E04b | E05a | E05b |
|---|---|---|---|
| left as they are (417) | 0.659 | 0.674 | 0.660 |
| darker (265) | 0.712 (0.733) | 0.737 (0.743) | 0.721 (0.736) |
| brighter only (122) | 0.658 (0.664) | 0.694 (0.697) | 0.678 (0.686) |
| blur only (239) | 0.676 (0.681) | 0.689 (0.686) | 0.678 (0.686) |
| channels only (323) | 0.648 (0.702) | 0.676 (0.711) | **0.695 (0.695)** |
| two or three alterations (428) | 0.636 (0.677) | 0.642 (0.681) | 0.646 (0.670) |

**What stays as it was.** The class "disturbed": of its 37 scored pictures E04b recognises 3, 1 and 1 (seeds 42, 43, 44), E05a 2, 1 and 3, E05b 1, 1 and 2. For 7, 2 and 8 of the 37 at least one of the eight views answers "disturbed"; for 1, 0 and 0, five or more views do. The 220 bright copies get the label of their original in 25.3 %, 24.5 % and 23.6 % of the cases.

**How many views, and how they are aggregated** (clean, test-like). The four turns without the mirror: 0.675, 0.656. The image and its mirror: 0.670, 0.648. All eight: 0.675, 0.660. A majority vote over the eight: 0.673, 0.655, with a tie for 3.8 % of the pictures; the mean of the logits: 0.677, 0.659.

![How many of the eight symmetries are needed](figures/L06_views_needed.png)

**The same averaging for two earlier networks of the ladder** (comparison only; difference to their single answer, clean and test-like):

![The same averaging for three networks](figures/L06_other_networks.png)

| Network | Trained with | Its eight answers agree for | Mean of 8 symmetries | Mean of 6 channel orders |
|---|---|---|---|---|
| E03b | no augmentation | 21 % of the pictures | + 0.045 (undecided: − 0.002, + 0.061, + 0.077 by seed), + 0.036 (counts) | − 0.067, − 0.021 (both count) |
| E04a | symmetries and shifts | 62 % | + 0.007, + 0.009 (both undecided) | − 0.099, − 0.043 (both count) |
| E04b | symmetries, shifts and the looks of the test set | 61 % | + 0.009 (undecided), + 0.015 (counts) | − 0.022 (counts), − 0.004 (undecided) |

**The test set** (seed 42; no label is used). The view "as it is" gives the uploaded file of E04b: 0 of 14,736 answers differ, and the probabilities are those that step 5 stored, bit for bit. With the eight symmetries 11.7 % of the test answers change. The plain network gives the same answer to all eight symmetries of a test image for 61.4 % of them (scored validation images: 60.8 %). The forward passes took 17 s, 131 s and 777 s for 1, 8 and 48 views per image, on a GPU shared with a training run.

**Predictions against results.** The eight symmetries, "the same, 68 to 69 of 100": close on normal pictures (69.6, a difference that is undecided) and not on pictures in the look of the test set (+ 1.7 of 100, counts); the reason given does not hold, because the mean works picture by picture (point 2). The channel orders, "test-like up, clean unchanged": no, nothing measurable on either. "Disturbed" comes back in part: no, it stays at 2 of 37.

### What the results mean

1. **Averaging the eight symmetries gives a small gain:** one more right answer in 100 normal pictures (undecided), 1.7 more in 100 pictures in the look of the test set (counts; all three networks agree). *Why small:* most of the invariance was already learned in training (+ 0.165 in step 5). The averaging takes out only the part of an answer that depends on how the picture happens to lie.
2. **It works picture by picture, not on the average.** Every view is equally accurate (0.685 as it is, 0.670 in the other seven), and the mean is still better: for each picture it follows the majority of its views. A picture that is right in six views of eight becomes right; one that is right in two of eight becomes wrong. More pictures have a right majority (16 of 100) than a wrong one (11 of 100).
3. **It helps where the network is unsure, and nowhere else,** as the slides say (08, p. 84).
4. **It cannot repair what every view gets wrong.** 19 pictures of 100 are wrong in all eight views. The class "disturbed" stays lost: the network gives it a probability of 0.12 on its pictures in whichever view, and the mean of eight weak signals is a weak signal. The bright copies are read no better.
5. **The answer becomes invariant, not the network.** The plain network changes its answer for 103 of 598 pictures when they are mirrored and turned; E05a for none, because it is asked for all eight views every time.
6. **A view is worth averaging only if it is as good as the others.** With the six channel orders in the mean, a copy with shuffled channels is answered exactly like its original, so that loss is gone by construction. But five of the six views show the galaxy in colours it does not have, where the network is right less often (0.672 against 0.696), and they pull down the answer for every picture, shuffled or not. The two effects cancel (test-like − 0.003); alone, the channel orders cost normal pictures − 0.022. What would help a shuffled image is to know its order and put it back.
7. **Test-time augmentation presupposes augmentation in training, and does not replace it.** The network trained without augmentation gains most from the averaging (+ 0.045: its eight answers are eight rather independent opinions) and stays far below the network trained with it (0.557 against 0.677). Averaging over views a network never learned from makes it worse (the channel orders: − 0.099 for E04a, − 0.067 for E03b).
8. **Four turns give most of what eight views give, and the way of aggregating hardly matters** (less than 0.005 between the mean of the probabilities, the vote and the mean of the logits). For a large network, where a pass is expensive, the four turns are where to start.
9. **For the uploaded network the clean score does not move.** Seed 42: clean 0.6664 with one answer and 0.6659 with eight, test-like 0.636 and 0.648. A public score of the new file should lie between 0.657 and about 0.67.

### Decision

By the rule written before any result: **E05a is kept over E04b** (a difference counts in its favour on the test-like score, none counts against it), and **the channel orders are not kept** (nothing counts in their favour, so the variant with fewer views stays). From here on the network of the ladder writes its submission files with the mean of the eight symmetries. File: `outputs/ladder/L06/submission_E05a.csv`, 14,736 rows, format checked, the same weights as the uploaded file of E04b (88.3 % of its answers are the same); the file of E05b is written too. Three cautions: the gain is small and the clean score does not decide it; three ways of answering were compared on the pictures that score them; the leaderboard has not been asked. Later steps compare new networks on their plain answers (one pass) and measure the averaging again at the end: how much it gives belongs to a network.

### Compared with the team's first analysis

Read after our own result (`src/RESEARCH_LOG.md` on `andre/main`, entry E15). The teammate's CNN answers with the same eight views ("8-view dihedral TTA"), and his log has one line on it: "TTA vs no TTA and best vs last epoch: differences ≤ 0.02, within seed noise". Ours are + 0.009 and + 0.015: the same size. New here: the comparison on the same weights and the same pictures, which separates + 0.015 from zero on one of the two scores; why a mean of equally accurate views can be better (pictures by their number of right views); what the averaging cannot repair; the channel orders as views, with the reason they do not pay; and what the averaging gives a network that was trained without the symmetries.

### What we do next

| Step | The one thing that changes | What of step 6 it uses |
|---|---|---|
| leaderboard | Upload `submission_E05a.csv` | the same weights as the file that scored 0.6574: the difference is the averaging and nothing else |
| 7 (E06) | A better CNN and recipe, one change at a time | new networks are compared on plain answers; the averaging is measured again on the kept network at the end of the step; four turns are enough if a pass gets expensive |
| not planned | Put the channel order of a test image back (estimated from the colour of its objects, step 3) instead of averaging over all six | E05a still loses 0.035 on copies with shuffled channels, and averaging does not pay (point 6) |

### Still open

- The public score of E05a: the file is ready, the upload is Valeriia's. Still to upload as well: E04a, E03b, E01 (step 5).
- Shifts as test-time views were not tried.
- The follow-up of step 5 (30/11, evening) changed no recipe, so the networks measured here are still the networks of the ladder. If the looks of training change later, the averaging is measured again on the new networks (minutes, nothing to train).
