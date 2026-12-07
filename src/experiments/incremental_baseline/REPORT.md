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
| 7 | E06a: E04b trained for a fixed budget of 100 epochs with a learning rate that falls to zero along a cosine, no early stopping, the weights of the last epoch (kept by its rule) | 0.657 ± 0.022 | 0.645 ± 0.016 | not submitted | undecided on both scores (− 0.009, + 0.001): not a better network but a steadier way to train and measure; the score at the end of a run stops moving (0.002 against 0.013), and without the choice of the best epoch the three seeds are seen to end 0.04 apart |
| 7 | E06b: E06a with a first layer that scales every image by its own background level and white point | 0.650 ± 0.006 | 0.639 ± 0.001 | not submitted | not kept: undecided on both scores (− 0.007, − 0.007), and the class "disturbed" does not come back (5, 0, 2 of 37); the layer does what the tone augmentation had already done |
| 7 | E06c: E06a with global average pooling instead of flattening | 0.548 ± 0.009 | 0.529 ± 0.015 | not submitted | not kept: worse by 0.11 on both scores; it fits its own training images worse too (0.57 against 0.72), so it learns less, not less by heart; not tried together with batch normalisation |
| 7 | **E06d: E06a with batch normalisation between every convolution and its ReLU** (kept) | 0.721 ± 0.006 | **0.708 ± 0.009** | not submitted (the file of the step answers with the mean of eight, next row) | the one change of the step that counts: + 0.064 and + 0.063 over E06a, + 0.055 and + 0.064 over E04b; every class gains against E04b; the network fits more (0.80 on its own images) and the gap to new images grows to 0.08 |
| 7 | **E06d, every answer the mean over the eight symmetries** (the file of this step; nothing is trained) | 0.734 ± 0.007 | 0.719 ± 0.008 | **0.7431** (seed 42, 1/12; that network with the mean of eight: clean 0.733, test-like 0.724) | about one more right answer in 100 (+ 0.013, + 0.011: positive for every seed, undecided by the rule); + 0.059 on both scores over E05a, the same averaging on E04b |
| 7 | **E06e: E06d with a weight decay of 1.0 and no dropout, both chosen by 4-fold cross-validation on folds 1 to 4** (kept; added 2/12) | 0.744 ± 0.009 | **0.736 ± 0.006** | not submitted (its file answers with the mean of eight, next row) | + 0.023 and + 0.028 over E06d, both count; the weight decay carries it (+ 0.010 on the mean of the folds), the dropout rate changed on a margin of 0.002; the network fits more with the strong weight decay, not less; "disturbed" does not move (4, 4, 6 of 37) |
| 7 | **E06e, every answer the mean over the eight symmetries** (file written on 2/12; nothing is trained) | 0.761 ± 0.010 | 0.752 ± 0.006 | not uploaded: the file of E06f replaced it on 3/12 (seed 42 with the mean of eight: clean 0.752, test-like 0.747) | 77.3 and 76.3 right answers of 100 |
| 7 | **E06f: E06e trained for 200 epochs instead of 100** (kept; the learning rate and the weight decay confirmed and the budget chosen by cross-validation; added 3/12) | 0.782 ± 0.014 | **0.778 ± 0.011** | not submitted (its file answers with the mean of eight, next row) | + 0.038 and + 0.042 over E06e, both count; 78.9 and 78.4 right answers of 100; the network had not finished learning at 100 epochs; it now fits its own images at 0.89 and the gap to new ones grows to 0.11; "disturbed" 10, 8, 10 of 37 |
| 7 | **E06f, every answer the mean over the eight symmetries** (the file of the step since 3/12; nothing is trained) | 0.795 ± 0.003 | 0.787 ± 0.002 | **0.7974** (seed 42, 3/12; that network with the mean of eight: clean 0.797, test-like 0.785) | 80.0 and 79.3 right answers of 100; the averaging also evens out the seeds; on the leaderboard + 0.054 over the file of E06d |
| 7 | E06-256: E06e on the images at 256 px instead of 128 px (**two of three runs**; the third postponed on 2/12 by a rule written before the second run ended) | 0.725, 0.735 (their 128 px twins: 0.735, 0.745) | 0.717, 0.724 (their twins: 0.730, 0.735) | not submitted | not kept: both runs lie about 0.01 below their 128 px twins on both scores, at five times the time per epoch; no verdict by the rule of three seeds; the ladder stays at 128 px |
| 9 | E08: a ConvNeXt-Tiny pretrained on ImageNet-1k, frozen, at 224 px, with a new linear head (backbone, input size and head chosen by 4-fold cross-validation on folds 1 to 4; added 3/12) | 0.617 ± 0.010 | 0.598 ± 0.005 | not submitted (not kept: no file is written) | not kept: worse than E06f by 0.165 and 0.180, both count; 62.2 and 60.4 right answers of 100; the borrowed filters are worth far more than random ones (0.58 against 0.23 for a linear layer on their features) and have never seen a galaxy; 7,690 weights are trained; the starting point of step 10 |
| 9 | E08, every answer the mean over the eight symmetries (nothing is trained) | 0.639 ± 0.007 | 0.614 ± 0.001 | not submitted | + 0.022 and + 0.017 over one answer per image; worse than E06f with the same averaging by 0.156 and 0.173 |
| 10 | E09: the network of E08 with every weight trained for 20 epochs (fine-tuning), the learning rate of 0.0001 chosen by 4-fold cross-validation on folds 1 to 4 (added 4/12) | 0.802 ± 0.006 | 0.798 ± 0.003 | not submitted (not kept: no file is written) | not kept: ahead of E06f by 0.020 on both scores and undecided on both (95 % intervals − 0.007 to + 0.048 and − 0.003 to + 0.044); 80.5 and 80.2 right answers of 100; better than the frozen E08 by 0.186 and 0.201; it fits its own images at 0.96; a learning rate of 0.0003, tried afterwards on folds 1 to 4, is better in all four |
| 10 | E09, every answer the mean over the eight symmetries (nothing is trained) | 0.810 ± 0.012 | 0.806 ± 0.005 | not submitted | + 0.008 on both scores over one answer per image; ahead of E06f with the same averaging by 0.016 and 0.019, undecided on both |

Mean ± standard deviation of three seeds. *Clean*: normal validation images the network has never seen. *Test-like*: the same images with the look of random test images (step 3). The row of E01 was measured in step 3 on the 478 fair images of its own validation part; from E02 on every row is measured on the same 598 pictures of the frozen protocol, so only rows from E02 on can be compared with each other. The follow-up row of step 5 gives the range of the means of its four variants; each of them is in the table of that follow-up. The rows of step 7 are one answer per image, except the two with the mean of eight; its last five rows were added on 2/12 and 3/12, after the notebooks of the two nights (weight decay and dropout rate; the input size; the learning rate, the budget of epochs and the size of the network). The row of E06-256 gives the two runs that exist, one by one, not a mean of three. The two rows of step 9 were added on 3/12; they are compared with E06f. The two rows of step 10 were added on 4/12; they are compared with E06f too.

## Step 1: look at the data (26/11)

Notebook: [L01_look_at_the_data.ipynb](L01_look_at_the_data.ipynb). It runs in about 10 minutes without a GPU and logs every stage to `outputs/ladder/L01/run.log`:

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace src/experiments/incremental_baseline/L01_look_at_the_data.ipynb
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
- Compared with the team's first analysis (`research_archive/shared/RESEARCH_LOG.md` on `andre/main`, read after our findings were written): the same 996 copies with the same label swap and the same 332 aliens. New here: the size and the kinds of the difference between the test set and the training set, which the later review suspected but did not measure.

## Step 2: the naive baseline, E01 (26/11)

Notebook: [L02_naive_baseline.ipynb](L02_naive_baseline.ipynb). It runs in about 25 minutes on the laptop's Intel GPU and logs every epoch to `outputs/ladder/L02/run.log`:

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 src/experiments/incremental_baseline/L02_naive_baseline.ipynb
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

Read after our own result: `research_archive/shared/RESEARCH_LOG.md` on `andre/main`, entries E13 to E15. A CNN of similar size (0.58 M parameters, 128 px), trained on 1,779 cleaned images with flips and quarter turns and scored on the clean images of a group-aware validation fold, reached 0.59 after 30 epochs. With a longer training schedule, test-time augmentation and three seeds it reached 0.74 offline, and the ensemble of the three scored 0.67 on the public leaderboard. The team's leaderboard scores so far are 0.05 to 0.08 below their clean validation scores. These numbers cannot be compared directly with ours (other split, other training images), but they point where our next steps go: how we measure, what we train on, augmentation and the training recipe.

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
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 src/experiments/incremental_baseline/L03_honest_measuring.ipynb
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

In `src/experiments/incremental_baseline/protocol/`: `split.csv` (side and "scored" flag of every training image), `alterations.csv` (the 1,794 test-like copies, one row of parameters each), `leaderboard.csv` and `PROTOCOL.md` (the rules). Same images, same metric (weighted F1), same seeds (42, 43, 44) from now on; early stopping watches the clean score only; three checksums are asserted by every notebook before it scores anything.

Known limits: every brightened copy gets a gamma curve, although a gain is used too; saturation and raised contrast are left out (they cost this network at most 0.02); mild alterations that leave an image inside the normal range are not reproduced; the class shares of the test set are unknown; the comparison with the leaderboard rests on one point so far.

### Compared with the team's first analysis

Read after our protocol was frozen (`research_archive/shared/RESEARCH_LOG.md` on `andre/main`). The same idea for the split: `StratifiedGroupKFold` with five folds and fold 0 held out, 603 clean validation images there, 598 here (other pictures: his folds are dealt over all images, ours over the normal ones). He also compares models by a paired bootstrap, and stops early on a separate fold, which costs training images and avoids the flattery we measured. New here: the test-like score, the twins and the channel shuffle. His leaderboard scores are 0.05 to 0.08 below his clean validation scores; a third of the test set with shuffled channels would explain a gap of that size, and his models have probably not seen shuffled channels either.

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
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 src/experiments/incremental_baseline/L04_cleaning.ipynb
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

Read after our own result (`research_archive/shared/RESEARCH_LOG.md` on `andre/main`, entries E02 and E12). The teammate compared training sets with a classical model on 36 scalar features: cleaned against as given − 0.016 on his clean validation fold, 95 % interval − 0.044 to + 0.013, "no measurable effect"; without the copies 0.604, copies relabelled 0.603. The same answer as ours for a clean score, now also for a CNN that learns its images by heart: his log had left that as the next experiment ("cleaning may matter more for a high-capacity model that can memorise swapped labels"). On clean images it does not.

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
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=14400 src/experiments/incremental_baseline/L05_augmentation.ipynb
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
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=43200 src/experiments/incremental_baseline/L05b_looks_ablation.ipynb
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

Read after our own result (`research_archive/shared/RESEARCH_LOG.md` on `andre/main`, entries E13 and E15). The teammate's small CNN (0.58 M parameters) was trained with the same kind of geometric augmentation from the start (the eight symmetries and a cyclic shift of ± 8 px), so his log has no "with against without". A first run of at most 30 epochs with a patience of 6 gave 0.590 on his clean validation fold, "still improving at epoch 30; inner-validation F1 very noisy". A second run of 80 epochs with a warm-up, a cosine decay of the learning rate and label smoothing gave 0.736 ± 0.013: "most of the gain arrives while the learning rate decays". Our E04a, with a constant learning rate and a patience of 10, sits between the two (0.677 ± 0.032), and its seeds spread as his note on the noisy validation score predicts. His test-time augmentation over the eight symmetries changed his score by less than 0.02.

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
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 src/experiments/incremental_baseline/L06_test_time_augmentation.ipynb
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

Read after our own result (`research_archive/shared/RESEARCH_LOG.md` on `andre/main`, entry E15). The teammate's CNN answers with the same eight views ("8-view dihedral TTA"), and his log has one line on it: "TTA vs no TTA and best vs last epoch: differences ≤ 0.02, within seed noise". Ours are + 0.009 and + 0.015: the same size. New here: the comparison on the same weights and the same pictures, which separates + 0.015 from zero on one of the two scores; why a mean of equally accurate views can be better (pictures by their number of right views); what the averaging cannot repair; the channel orders as views, with the reason they do not pay; and what the averaging gives a network that was trained without the symmetries.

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

## Step 7: a better CNN and training recipe, E06 (1/12)

Notebook: [L07_better_cnn.ipynb](L07_better_cnn.ipynb). Twelve training runs of 21 to 48 minutes; the run recorded here took 5 h 52 min on the laptop's Intel GPU and logs every stage to `outputs/ladder/L07/run.log`. It runs from a clean kernel with the command below (the recorded run was started with a small script of our notes that calls the same executor and keeps the laptop awake):

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=43200 src/experiments/incremental_baseline/L07_better_cnn.ipynb
```

Two more notebooks of this step ran in the night after it (the weight decay and the dropout rate; the input size): their results were added on 2/12 at the end of this section, together with those of a fourth (the learning rate, the weight decay and the budget of epochs) and a fifth (the recipe of the search on fold 0, E06f, and the size of the network); a sixth, planned and not run, is named there.

**Question.** Steps 4 to 6 changed the data and the way of answering. The network and its training are still those of the first baseline, and neither memory limits the network (0.71 on its own training images, 0.67 on new ones) nor orientation (19 pictures of 100 are wrong in all eight views). What do four changes of the course give, one at a time: a learning rate that falls to zero over a fixed budget of epochs, an input scaled by its own background level and white point, global average pooling, batch normalisation?

**Course link.** Lab of Lecture 8, "Advancements in Convolutional Block Design": the cosine learning rate with a fixed budget of epochs and the weights of the last epoch, the head `'flatten'` or `'gap'`, batch normalisation before the activation. Slides 03, pp. 12 and 33–37; slides 09, pp. 43–56; slides 10, pp. 8–15.

**Predictions.** What the plan expected of each experiment, written before the first run (`steps/S07_working_plan.md` in our notes), is in the card of that experiment below. Valeriia's prediction: none; asked on 1/12 at 19:40, she chose to see the results without predicting.

### What we did

The 2,399 training images (E03b), the augmentation (E04b), the seeds (42, 43, 44), the batches of 64, Adam with a learning rate of 0.001 at the start and the exam (598 scored images, 1,794 test-like copies, three checksums asserted) are those of steps 5 and 6. **One thing changes per experiment, and each experiment is compared with the network kept by the experiment before it,** on the same pictures and on plain answers (one pass per image):

| Experiment | The one change | Built on | Aimed at |
|---|---|---|---|
| E04b (step 5, read from disk) | – | – | the reference |
| *part C of the notebook, nothing trained* | saved networks answer images scaled by their own background level and white point | – | a preview of E06b |
| **E06a** | a fixed budget of 100 epochs with a learning rate that falls to zero along a cosine; no early stopping, the weights of the last epoch | E04b | the luck of the stopping epoch |
| **E06b** | a first layer without weights that scales every image by its own background level and white point | E06a | the tone changes of the test set; the lost class "disturbed" |
| **E06c** | global average pooling instead of flattening: the last layer gets 256 inputs instead of 4,096 | E06a | a smaller head that does not depend on the image size |
| **E06d** | batch normalisation between every convolution and its ReLU | E06a | the training of the stack of five blocks |

- **Which score leads.** On 1/12 the leaderboard followed the test-like score (step 5, "The second public score"), so the test-like score leads here and the clean score is the guard.
- **The rules for what is kept were written before the runs, and the notebook applies them itself:** what the next experiment builds on does not depend on anyone's reading of a table. A difference *counts* when its 95 % interval over pictures does not contain zero and it is larger than the spread of the seeds (rule 7 of the protocol); anything else is *undecided*. E06a is kept unless a difference counts against it on the test-like score (its purpose is a steadier way of measuring, and the clean score cannot judge it fairly: the clean score of E04b is that of its best epoch). E06b is kept if a difference counts in its favour on the test-like score or on the F1 of the class "disturbed", and none counts against it. E06c is kept unless a difference counts against it on either score. E06d is kept if a difference counts in its favour on the test-like score and none against it on the clean score.
- **Decided before the runs as well:** the budget of 100 epochs (the first round number above every epoch at which a run of E04b ended: 83, 85, 90), fixed and not tuned on the scored images; the formula of the scaling (card of E06b); the head and the placement of batch normalisation of the lab.
- **Checked:** with every switch off, the network of this notebook has the layers and, for the same seed, the initial weights of the network of steps 2 to 6 (433,578 of them), and three epochs of seed 42 repeat E04b of step 5 to the last digit; the scaling layer gives the same image whether a symmetry comes before or after it, and the same result on the GPU as on the CPU (largest difference 1.2e-07); batch normalisation in evaluation mode gives an image the same answer alone as in a batch; the three checksums of the protocol are asserted at the start and unchanged at the end.

### Results

![Scores](figures/L07_scores.png)

| Experiment | Built on | Clean | Test-like | Right of 100, clean | Right of 100, test-like | Against what it was built on (clean; test-like) | Kept |
|---|---|---|---|---|---|---|---|
| E04b (step 5) | – | 0.667 ± 0.004 | 0.644 ± 0.015 | 68.5 | 66.2 | – | the reference |
| E06a: fixed budget, falling learning rate | E04b | 0.657 ± 0.022 | 0.645 ± 0.016 | 67.6 | 66.2 | − 0.009, undecided; + 0.001, undecided | yes, by its rule |
| E06b: input scaling | E06a | 0.650 ± 0.006 | 0.639 ± 0.001 | 66.6 | 65.3 | − 0.007, undecided; − 0.007, undecided | no |
| E06c: global average pooling | E06a | 0.548 ± 0.009 | 0.529 ± 0.015 | 57.2 | 55.2 | − 0.109, worse; − 0.116, worse | no |
| **E06d: batch normalisation** | E06a | **0.721 ± 0.006** | **0.708 ± 0.009** | 73.3 | 71.8 | + 0.064, better; + 0.063, better | **yes** |

Mean ± standard deviation of three seeds; one answer per image.

![Paired comparisons](figures/L07_differences.png)

| Comparison | What changes | Clean: difference (95 % interval) | Test-like: difference (95 % interval) | F1 of "disturbed", clean | Verdict |
|---|---|---|---|---|---|
| E06a − E04b | fixed budget, falling learning rate, no early stopping | − 0.009 (− 0.026 to + 0.007) | + 0.001 (− 0.014 to + 0.015) | − 0.002 (− 0.060 to + 0.056) | undecided on all three |
| E06b − E06a | the scaling layer | − 0.007 (− 0.025 to + 0.011) | − 0.007 (− 0.022 to + 0.010) | + 0.025 (− 0.031 to + 0.073) | undecided on all three |
| E06c − E06a | global average pooling | **− 0.109 (− 0.140 to − 0.082)** | **− 0.116 (− 0.142 to − 0.089)** | − 0.025 (− 0.094 to + 0.045) | worse on both scores; "disturbed" undecided |
| E06d − E06a | batch normalisation | **+ 0.064 (+ 0.037 to + 0.089)** | **+ 0.063 (+ 0.040 to + 0.085)** | **+ 0.127 (+ 0.023 to + 0.236)** | better on all three |
| E06d − E04b | every kept change together | **+ 0.055 (+ 0.031 to + 0.077)** | **+ 0.064 (+ 0.043 to + 0.084)** | **+ 0.125 (+ 0.033 to + 0.221)** | better on all three |

The spread of the seeds that a difference has to exceed is 0.022 on the clean score and 0.016 on the test-like score for everything built on E06a. E06c is the better one in no redraw of the pictures, E06d in every one.

**Its own training images against new ones** (the weights of the last epoch, the training images as they are):

![Own training images against new ones](figures/L07_own_against_new.png)

| Weighted F1 on | E04b | E06a | E06b | E06c | E06d |
|---|---|---|---|---|---|
| its own training images | 0.712 | 0.720 | 0.716 | 0.573 | 0.801 |
| new images (clean) | 0.667 | 0.657 | 0.650 | 0.548 | 0.721 |
| new images in the look of the test set | 0.644 | 0.645 | 0.639 | 0.529 | 0.708 |
| gap: own minus new | 0.046 | 0.062 | 0.066 | 0.024 | 0.080 |
| right of 100: own, new | 72.8, 68.5 | 73.6, 67.6 | 72.9, 66.6 | 59.8, 57.2 | 81.0, 73.3 |

**The start and the end of a run:**

![Where a run ends](figures/L07_last_epochs.png)

| | E04b | E06a | E06b | E06c | E06d |
|---|---|---|---|---|---|
| epochs run, by seed | 83, 85, 90 | 100 | 100 | 100 | 100 |
| the clean score moves by, over the last ten epochs (standard deviation) | 0.013 | 0.002 | 0.002 | 0.003 | 0.003 |
| passes the score of a random guess (0.12) at epoch, by seed | 3, 5, 4 | 3, 5, 2 | 5, 8, 2 | 10, 13, 7 | 2, 2, 1 |
| minutes per run | 18 | 35 | 23 | 29 | 26 |

All twelve runs trained: none stayed on its starting plateau. One run of E06a (seed 43) took 48 minutes because five of its epochs took 1 to 5 minutes each; a slow epoch changes the clock, not a number.

**The class "disturbed"** (37 scored pictures, 6.2 % of the scored images):

| | E04b | E06a | E06b | E06c | E06d |
|---|---|---|---|---|---|
| recognised of 37, by seed | 3, 1, 1 | 2, 1, 2 | 5, 0, 2 | 0, 2, 1 | 5, 6, 5 |
| answered "disturbed" in 598, by seed | 8, 2, 6 | 6, 10, 7 | 9, 4, 10 | 1, 3, 2 | 15, 19, 13 |
| F1 of the class, clean | 0.08 | 0.08 | 0.10 | 0.05 | 0.20 |
| "disturbed" among the answers on the 14,736 test images (no labels) | 1.2 % | 1.3 % | 1.5 % | 0.2 % | 2.7 % |

**Class by class.** E06d gains in every class against E04b, on the clean images (+ 0.01 to + 0.13) and on the test-like copies (+ 0.01 to + 0.14): most for "disturbed" (+ 0.13), barred spiral (+ 0.12) and cigar smooth (+ 0.09), least for round smooth (+ 0.01), which was at 0.87 already. Against E06a, which it was built on, one class does not gain on the test-like copies ("edge-on, no bulge", − 0.01). The weakest classes stay the weakest: "disturbed" 0.20, tight spiral 0.59, loose spiral 0.59.

**The test-like copies, by what was done to them** (accuracy on the copies; in brackets the same pictures as they are):

| Copies | E04b | E06a | E06b | E06c | E06d |
|---|---|---|---|---|---|
| left as they are (417) | 0.659 | 0.659 | 0.653 | 0.569 | 0.698 |
| darker or lower white point only (265) | 0.712 (0.733) | 0.733 (0.741) | 0.687 (0.689) | 0.558 (0.575) | 0.770 (0.780) |
| brighter only (122) | 0.658 (0.664) | 0.648 (0.658) | 0.705 (0.699) | 0.579 (0.577) | 0.749 (0.760) |
| blur only (239) | 0.676 (0.681) | 0.676 (0.681) | 0.658 (0.660) | 0.545 (0.547) | 0.770 (0.771) |
| channels only (323) | 0.648 (0.702) | 0.652 (0.681) | 0.641 (0.675) | 0.529 (0.584) | 0.712 (0.738) |
| two or three alterations (428) | 0.636 (0.677) | 0.623 (0.649) | 0.625 (0.650) | 0.545 (0.576) | 0.674 (0.706) |

No interval was computed by group, and a group has 122 to 428 copies: these rows show where a difference could be, not that there is one.

**The eight symmetries of a picture** (the 598 scored images, one answer per view):

| | E04b | E06a | E06b | E06c | E06d |
|---|---|---|---|---|---|
| the same answer in all eight | 61 % | 62 % | 63 % | 68 % | 71 % |
| right in all eight | 50 % | 51 % | 51 % | 46 % | 60 % |
| wrong in all eight | 19 % | 19 % | 19 % | 32 % | 15 % |

The 220 bright copies of the validation side decide nothing here: a bright copy gets the label of its original in 25 % (E04b), 33 % (E06a), 32 % (E06b), 24 % (E06c) and 25 % (E06d) of the cases, and between the three seeds of E04b alone the number runs from 13 % to 36 %.

**The plan's expectations against the results.** E06a: a clean score about 0.02 lower from the removed choice of the epoch and no loss on the test-like score: close (− 0.009 and + 0.001); a steadier measurement: the end of a run is steadier, the three seeds are not. E06b: the class "disturbed" back and a small gain on the test-like score: neither. E06c: no loss that counts: wrong, it lost 0.11. E06d: the plan named no size, and warned that the changes of this step might be worth about 0.01 each: it gained 0.06.

### The four experiments, one card each

#### E06a: a fixed budget of epochs with a learning rate that falls to zero

- **Idea.** Let the learning rate fall from 0.001 to zero along a cosine over a fixed budget of 100 epochs and take the weights of the last epoch, so that no epoch is chosen on the scored images.
- **Course link.** Lab of Lecture 8 (`CosineAnnealingLR`, a fixed budget, "the weights of the last epoch"); slides 03, p. 12 (early stopping).
- **Prediction.** The plan's expectation: a steadier instrument, not a better network. The kept epochs of E04b lie 0.02 to 0.04 above the epochs around them, so a clean score about 0.02 lower is what the removed choice alone would give; the test-like score, which early stopping never watched, should not fall. Valeriia's prediction: none; asked on 1/12 at 19:40, she chose to see the results without predicting.
- **Changed.** The schedule and the stopping rule, as one recipe: `CosineAnnealingLR` with `T_max = 100`, stepped once per epoch; no early stopping; the weights of the last epoch. They are two things at once on purpose: a run that stops early never reaches the small learning rates.
- **Setup.** E04b otherwise (2,399 images, its augmentation, 128 px, batches of 64, Adam, 433,578 weights); seeds 42, 43, 44; 100 epochs; 28, 48 and 29 minutes on the laptop's Intel GPU.
- **Result.** Clean 0.657 ± 0.022, test-like 0.645 ± 0.016; 67.6 and 66.2 right of 100 (E04b: 68.5 and 66.2). Against E04b: clean − 0.009 (− 0.026 to + 0.007), test-like + 0.001 (− 0.014 to + 0.015), F1 of "disturbed" − 0.002 (− 0.060 to + 0.056): undecided on all three. Not submitted.
- **Observed.** At the end of a run the score stands still: over its last ten epochs the clean score moves with a standard deviation of 0.002, against 0.013 for E04b. The clean score of E04b was the score of a lucky epoch: its kept epochs (0.666, 0.663, 0.670) lie 0.023, 0.037 and 0.017 above the eleven epochs around them (0.643, 0.626, 0.654), + 0.026 on average, so the − 0.009 is smaller than what the choice had added. Choosing the best epoch would still add 0.009 on average here (0.024 for seed 43: 0.656 at epoch 67, 0.632 at the end); none of that is in the scores. **What did not go as hoped:** the three seeds end further apart, not closer: 0.670, 0.632 and 0.669, a standard deviation of 0.022 against 0.004 for the kept epochs of E04b. Most of this is not new: the levels of the three runs of E04b were already 0.028 apart, the same seed lowest, and early stopping had covered that by taking each run at its best moment.
- **Compare.** The teammate's CNN went from 0.590 on his clean validation fold (at most 30 epochs, patience 6, one seed, still improving at the end) to 0.736 ± 0.013 when he trained it for 80 epochs with a warm-up, a cosine decay to zero, label smoothing, a shift in the augmentation and eight-view averaging, all changed together and not separated; he notes that most of the gain came while the learning rate decayed, and that best against last epoch differed by at most 0.02 (`research_archive/shared/RESEARCH_LOG.md` on `andre/main`, entries E13 and E15). His validation protocol differs from ours (his own fold of 603 images, the checkpoint chosen on an inner fold), so the numbers are not on our scale. Here the schedule and the stopping rule are changed alone, at a budget close to the length the runs already had: nothing that counts. Best against last epoch is 0.009 on average here, inside his bound.
- **Decision.** Kept by its rule: nothing counts against it on the test-like score. Nothing counts in its favour either: it stays as the steadier way to train and to measure, not as a better network. Its spread is now the yardstick for what is built on it: a difference has to exceed 0.022 on the clean score and 0.016 on the test-like score to count.

#### E06b: the input scaled by its own background level and white point

- **Idea.** Take the tone change of a test image out at the input instead of teaching it by augmentation: a first layer without weights scales every image by two numbers that do not depend on the galaxy it shows, the level of its sky background and its white point.
- **Course link.** No slide gives this layer. It is the "normalisation" of the row of step 7 in our plan, built on what step 3 measured about the tone of the test images and on the follow-up of step 5 (tone and channel order together cost the class "disturbed").
- **Prediction.** The plan's expectation, from the preview on saved networks (part C; nothing trained): the class "disturbed" stays or comes back, the loss on brightened copies goes, and against E04b the test-like score gains a little or nothing that counts (the preview: + 0.017, undecided). With a caution written before the run: our test-like copies were made with the very tone curve that the scaling inverts, so an offline gain would be flattered by construction. Valeriia's prediction: none; asked on 1/12 at 19:40, she chose to see the results without predicting.
- **Changed.** A layer in front of the network: `(x / w) ^ g` with `g = ln B / ln (b / w)`, where `b` is the background of the image as the network sees it (the median of a frame of 8 px at 128 px), `w` its brightest value and `B` = 0.129 the background of a normal training image. The formula was chosen among three by eight test images that show the same picture as a training image (step 3): their mean difference to the training image is 8.71 grey levels as they are, 4.03 and 3.66 with the two other formulas and 3.19 with this one, where the two pairs with no tone change are 3.24 apart. The choice was made on these numbers, before any network was scored; it had not been fixed in writing beforehand. The augmentation is unchanged, tone included: the scaling comes after the look.
- **Setup.** E06a otherwise; 433,578 weights (the layer has none); 22, 21 and 26 minutes.
- **Result.** Clean 0.650 ± 0.006, test-like 0.639 ± 0.001; 66.6 and 65.3 right of 100 (E06a: 67.6 and 66.2). Against E06a: clean − 0.007 (− 0.025 to + 0.011), test-like − 0.007 (− 0.022 to + 0.010), F1 of "disturbed" + 0.025 (− 0.031 to + 0.073, with a seed spread of 0.110): undecided on all three, and both scores lean against it. "Disturbed" is recognised 5, 0 and 2 times in 37. Not submitted.
- **Observed.** The layer does what it was built for: of a tone change that the augmentation draws it leaves about a tenth (8.55 grey levels before the layer, 0.88 after it), and with it a copy with a changed tone is answered like its original (darker 0.687 against 0.689 on the same pictures as they are, brighter 0.705 against 0.699). But E06a, taught the tone change by augmentation, was nearly there already (0.733 against 0.741, 0.648 against 0.658): there was little left to gain. The preview had shown the same from the other side: a network trained *without* the tone change gets back what it lacked when its input is scaled (test-like 0.625 → 0.661, + 0.036, interval + 0.026 to + 0.046; clean unchanged) and keeps the class (7, 8, 7 of 37), while the network that was taught the tone change gains nothing from the scaling (test-like + 0.004, undecided; clean − 0.005, interval − 0.009 to − 0.001). **What did not go as hoped:** the class "disturbed" did not come back in E06b. Possible reasons, not told apart: the tenth of the tone change that the layer leaves, and the different recipe (fixed budget, no early stopping). A run with the tone change switched off in the augmentation would test the first.
- **Compare.** For his hand-made features the teammate adopted a normalisation of every image, channel by channel, by its sky level, after measuring on 734 pairs of a normal image and its bright copy that it brings the two closest (relative error 0.116, against 1.14 without normalisation and 3.04 with one scale for the whole data set); on 16 × 16 thumbnails given to a boosted-tree model the sky-normalised input (with an asinh stretch) scored lower than the raw one (0.366 against 0.466), against his expectation (same log, entries E03, E10 and E12). His log does not say what normalisation his CNN gets and has no "with against without" for a network. His pairs are the bright copies (a gain of about 2), ours the tone changes of the test set; his protocol differs from ours.
- **Decision.** Not kept: its rule asked for a difference that counts in its favour on the test-like score or on "disturbed", and there is none. E06c and E06d are built on E06a, without the layer.

#### E06c: global average pooling instead of flattening

- **Idea.** Replace the flattening of the last feature maps (4 × 4 positions × 256 channels = 4,096 numbers) by their average over the 16 positions (256 numbers): a smaller last layer that does not depend on the image size and no longer knows where in the picture a feature was seen.
- **Course link.** Slides 09, pp. 43–56; lab of Lecture 8 (the head `'gap'`).
- **Prediction.** The plan's expectation: no loss that counts. Its rule keeps the change unless a difference counts against it, because it is the smaller network (2,570 weights in the last layer instead of 40,970) and the one the experiment on the input size was to be built on. A loss of 0.11 was not expected. Valeriia's prediction: none; asked on 1/12 at 19:40, she chose to see the results without predicting.
- **Changed.** The head: `AdaptiveAvgPool2d(1)`, `Flatten`, `Dropout(0.2)`, `Linear(256, 10)` instead of `Flatten`, `Dropout(0.2)`, `Linear(4096, 10)`.
- **Setup.** E06a otherwise; 395,178 weights (38,400 fewer); 31, 29 and 27 minutes.
- **Result.** Clean 0.548 ± 0.009, test-like 0.529 ± 0.015; 57.2 and 55.2 right of 100 (E06a: 67.6 and 66.2). Against E06a: clean − 0.109 (− 0.140 to − 0.082), test-like − 0.116 (− 0.142 to − 0.089): worse on both. F1 of "disturbed" − 0.025 (− 0.094 to + 0.045), undecided (0, 2 and 1 of 37 recognised). Not submitted.
- **Observed.** It fits less; it does not memorise less. It answers 59.8 of 100 of its own training images right (E06a: 73.6; weighted F1 0.573 against 0.720), and its gap to new images is the smallest of the step (0.024) only because both numbers fell. It learns slowly from the first epoch to the last: it passes the score of a random guess at epochs 10, 13 and 7 (E06a: 3, 5, 2), and its training loss after 100 epochs (1.24, 1.25, 1.13) is where E06a was after 31 to 33 epochs (E06a ends at 0.85, 0.84, 0.78). It gives one answer to all eight symmetries of a picture more often than E06a (68 % against 62 %), but mostly by being wrong in all eight more often (32 % against 19 %; right in all eight: 46 % against 51 %). Pooling made the answer depend less on how the picture lies, as intended, and that did not make it right.
- **Compare.** The teammate's log says nothing about the head of his CNN (flattening or pooling), so there is nothing to compare.
- **Decision.** Not kept: worse on both scores. The ladder keeps the flattening head, and the experiment on the input size is run with that head on both sides. Why pooling loses so much is not shown by these runs. Possible reasons: the last layer no longer knows where in the picture a feature was seen; and without batch normalisation this network learns too slowly to finish in 100 epochs. A run with pooling and batch normalisation together, which was not made, would separate the two.

#### E06d: batch normalisation

- **Idea.** Put a batch normalisation between every convolution and its ReLU, so that every layer gets its inputs on the same scale whatever the layers before it are doing.
- **Course link.** Slides 03, pp. 33–37; slides 10, pp. 8–15; lab of Lecture 8 (batch normalisation "placed before the activation").
- **Prediction.** The plan's expectation: kept only if a difference counts in its favour on the test-like score. The plan named no size; its caution was that several changes of this step might be worth about + 0.01 each and stay undecided one by one. A gain of 0.06 was not predicted. Valeriia's prediction: none; asked on 1/12 at 19:40, she chose to see the results without predicting.
- **Changed.** In each of the five blocks: `Conv2d(bias=False)`, `BatchNorm2d`, `ReLU`, `MaxPool2d` instead of `Conv2d`, `ReLU`, `MaxPool2d`.
- **Setup.** E06a otherwise; 434,074 weights (992 for the normalisations, while the 496 biases of the convolutions go); 26, 26 and 27 minutes.
- **Result.** Clean 0.721 ± 0.006, test-like 0.708 ± 0.009; 73.3 and 71.8 right of 100 (E06a: 67.6 and 66.2; E04b: 68.5 and 66.2). Against E06a: clean + 0.064 (+ 0.037 to + 0.089), test-like + 0.063 (+ 0.040 to + 0.085), F1 of "disturbed" + 0.127 (+ 0.023 to + 0.236): better on all three, each larger than the spread of the seeds (0.022, 0.016, 0.029). Submitted on 1/12 as the file of the step, seed 42 answering with the mean over the eight symmetries: public score 0.7431 (described below).
- **Observed.** It helps the network fit; it does not regularise it. On its own training images the weighted F1 goes from 0.720 to 0.801 (81.0 of 100 right), on new ones from 0.657 to 0.721, and the gap grows from 0.062 to 0.080, the largest of the step. A run leaves the starting plateau at epoch 2, 2 and 1 (E06a: 3, 5, 2). Every class gains against E04b; every group of test-like copies gains against E06a, by 0.04 to 0.10 of accuracy and by as much on the same pictures as they are: the network got better, not better at one look. One answer for all eight symmetries of a picture: 71 % of the pictures against 62 %, right in all eight 60 % against 51 %. "Disturbed" is recognised three times as often and is still mostly lost: 5, 6 and 5 of 37, and about one in three of its "disturbed" answers is right.
- **Compare.** The teammate's log does not mention batch normalisation; it gives his CNN as 0.58 M parameters without its layers. Nothing to compare.
- **Decision.** Kept: better on both scores and on "disturbed". Open with it: whether a regulariser closes the gap of 0.080 without costing the fit (notebook L07b, running).

### The kept network with the mean over the eight symmetries, and the file

Comparisons in this step are on plain answers; the averaging of step 6 is measured again here, on what was kept.

| E06d | One answer | Mean of eight | Difference (95 % interval; by seed) | Right of 100 | Verdict |
|---|---|---|---|---|---|
| clean | 0.721 ± 0.006 | 0.734 ± 0.007 | + 0.013 (+ 0.001 to + 0.025; + 0.010, + 0.001, + 0.027) | 73.3 → 74.6 | undecided |
| test-like | 0.708 ± 0.009 | 0.719 ± 0.008 | + 0.011 (+ 0.002 to + 0.020; + 0.008, + 0.000, + 0.024) | 71.8 → 73.1 | undecided |

- **About one more right answer in 100, and by the rule undecided.** Both intervals stay clear of zero and all six differences are positive, but the three seeds disagree on the size: the mean of the three differences (0.013 and 0.011) is not larger than their spread (0.013 and 0.012), which the rule asks for. For one of the three networks the averaging changes next to nothing.
- **The gain is about what step 6 found for E04b** (clean + 0.009, test-like + 0.015), although E06d already gives one answer to all eight views for 71 pictures of 100 instead of 61.
- **Against the row of step 6** (E05a, E04b with eight answers): clean 0.734 against 0.675, + 0.059 (+ 0.034 to + 0.081); test-like 0.719 against 0.660, + 0.059 (+ 0.038 to + 0.080). Better on both; the spread of the seeds is 0.011 and 0.014.
- **"Disturbed" with the mean of eight:** 5, 6 and 7 of the 37 pictures recognised (5, 6, 5 with one answer).
- **The file.** `outputs/ladder/L07/submission_E06d_mean_of_eight.csv`: the seed-42 network of E06d answering with the mean over the eight symmetries; 14,736 rows in the order of `sample_submission.csv`, labels 0 to 9, none missing; written, read back and checked. On our validation images that network scores 0.733 (clean) and 0.724 (test-like) with the mean of eight, 0.723 and 0.716 with one answer. `submission_E06d_one_answer.csv` holds its plain answers. The notebook writes the files and uploads nothing; Valeriia uploaded the first of them on 1/12 (the public score is two bullets below).
- **On the test images, without labels:** the mean of eight changes 8.3 % of the answers of E06d; the network gives one answer to all eight views of 72.0 % of the test images (71.2 % of the scored images, same network); about a quarter of its answers differ from the file behind our public score of 0.6574 (the same answer for 75.8 % with one answer, 76.8 % with the mean of eight); "disturbed" is 2.9 % of its answers with one answer and 2.6 % with the mean of eight (the uploaded file: 1.2 %).
- **What to expect of the upload,** as an expectation and not as a result: both public scores we have lie between the test-like and the clean score of the uploaded network (0.5612 between 0.560 and 0.646; 0.6574 between 0.636 and 0.666). For this file those two numbers are 0.724 and 0.733.
- **The public score, uploaded by Valeriia on 1/12 at about 19:55: 0.7431.** Higher than expected: not between the two offline scores of the file, but 0.010 above its clean score and 0.019 above its test-like score. Against the file of E04b (0.6574, one answer per image) the leaderboard gained 0.086; the two networks behind the two files differ by + 0.088 on the test-like score (0.636 to 0.724) and by + 0.067 on the clean score (0.666 to 0.733). The gain on the leaderboard is the gain on the test-like score. For both networks trained with the looks of the test set the public score lies about 0.02 above the test-like score of the uploaded file (+ 0.021 for E04b, + 0.019 here; + 0.001 for E04a, trained without the looks): that offset, and not "between the two scores", is the better rule of thumb for the next upload. Three points, one seed each, about 5,900 test images behind a public score; our own scores, on 598 pictures, carry an interval of about ± 0.035.

### The course's methods against overfitting, with what this step measured

The table of our plan (asked for by Valeriia on 28/11), filled in:

| Method | Measured in this step | Still to be measured |
|---|---|---|
| Early stopping (slides 03, p. 12) | Replaced by a fixed budget in E06a. Without it the gap between own and new images is 0.062 instead of 0.046, and no score fell in a way that counts. What it had added was a clean score about 0.026 above the level of the run. | – |
| Dropout (slides 03, pp. 17–22) | 0.2 before the last layer in every experiment, unchanged. | The rate, by cross-validation on folds 1 to 4: notebook L07b. |
| Weight decay (slides 03, pp. 14–15) | 0 in every experiment. | The value, by the same cross-validation: L07b. |
| Batch normalisation (slides 03, pp. 33–37; slides 10, pp. 8–15) | E06d: clean + 0.064, test-like + 0.063. The network fits more (0.720 → 0.801 on its own images) and the gap grows (0.062 → 0.080). | Whether a regulariser closes the gap of 0.080 without costing the fit: L07b. |
| Global average pooling (slides 09, pp. 43–56) | E06c: clean − 0.109, test-like − 0.116. The gap falls to 0.024 because the network fits less (0.573 on its own images). | Together with batch normalisation: not run in this step. |
| Data augmentation (slides 08, pp. 64–80) | That of E04b (step 5) in every experiment, unchanged. | – |
| Mixup, cutout (slides 08, pp. 70–72) | Not tried (see "Not done in this step"). | – |
| Test-time augmentation (slides 08, pp. 81–84) | The mean over the eight symmetries on E06d: clean + 0.013, test-like + 0.011, undecided. | – |
| Transfer learning (slides 08, pp. 107–130) | Not in this step. | Steps 9 and 10. |
| Cross-validation for the hyperparameters (slides 03, pp. 6–10, 13, 16) | Not used here: every experiment is one change on the frozen hold-out, with three seeds. | L07b. |
| Input size (not a method against overfitting; the other open question of this step) | 128 px in every experiment. | 256 px against 128 px, with the kept flattening head on both sides: notebook L07c. |

### What the results mean

1. **Batch normalisation is what this network was missing.** One change: 5.7 more right answers in 100 normal pictures and 5.6 more in 100 in the look of the test set than the same network without it. It is the only change of the step that counts in its favour. Every class gains against E04b, every kind of copy gains, and a run leaves the starting plateau within two epochs.
2. **It helps the network fit; it does not regularise it.** On its own training images the score goes from 0.720 to 0.801, on new ones from 0.657 to 0.721: the gap grows from 0.062 to 0.080. Both numbers are still far from 1, so the network does not know its images by heart, and a gap of 0.08 is small next to the 0.42 before augmentation. But it is the largest gap since step 5: whether weight decay or another dropout rate closes it without costing the fit is the question of notebook L07b.
3. **A learning rate that falls to zero lets a run end quietly and takes the choice of the epoch off the scored images.** The score at the end of a run moves by 0.002 instead of 0.013. It did not make the network better (undecided on both scores), and it showed what early stopping had covered: the clean score of E04b was about 0.026 above the level of its runs, and three seeds of the same recipe end 0.04 apart, not 0.007.
4. **Scaling the input by its own background and white point does what the tone augmentation already did.** A copy with a changed tone is answered like its original with the layer, and nearly so without it. Both scores lean against the layer (− 0.007, undecided), and the class "disturbed" did not come back (5, 0, 2 of 37).
5. **Global average pooling cost this network 0.11 on both scores.** It fits its own training images worse (0.573 against 0.720), needs 7 to 13 epochs to leave the starting plateau, and gives one answer to all eight views of a picture more often mostly because it is wrong in all eight more often (32 % against 19 %). It was not run together with batch normalisation.
6. **The class "disturbed" is recognised three times as often and is still mostly lost:** 5.3 of its 37 pictures on average (1.7 for E04b), and about one in three answers "disturbed" is right. The networks of the follow-up of step 5 that were trained without the tone change recognised 9, 7 and 6.
7. **The mean over the eight symmetries still adds about one right answer in 100** to the kept network: positive for every seed, undecided by the rule.

### What did not go as hoped

- **The seed spread that E06a uncovered.** A fixed budget was meant to give a steadier measurement. Inside a run it does; between runs the three seeds now end 0.04 apart on the clean score (standard deviation 0.022; 0.016 on the test-like score), and that spread is the yardstick for everything built on E06a. With three seeds a change worth less than about 0.02 cannot count here: "undecided" for the schedule and for the scaling layer says that, not "no effect".
- **E06a is kept without evidence in its favour.** Its rule keeps it because nothing counts against it.
- **E06b is not kept,** and the class "disturbed", which the step was to take up at the input, did not come back.
- **E06c is worse by 0.11,** where the plan expected no loss and had built the experiment on the input size on it. That experiment now uses the flattening head on both sides; its last layer then has 16,384 inputs at 256 px instead of 4,096.
- **Pooling was never run together with batch normalisation,** and neither was the scaling layer: each of E06b, E06c and E06d was tried on E06a alone, and no two of them together.
- **The scores of the kept network were chosen on the pictures that score it.** Four decisions were taken on the same 598 pictures and their copies, so the scores of E06d could be a little flattered by the choosing. The leaderboard, asked on 1/12 after this was written, did not show it: 0.7431 for the file of the step, above both of its offline scores.

### Decision

By the rules written before the runs, which the notebook applied itself, the chain of kept networks is E04b → E06a → E06d. **E06a is kept:** nothing counts against it on the test-like score. **E06b is not kept:** no difference counts in its favour. **E06c is not kept:** worse on both scores. **E06d is kept:** better on both scores and on "disturbed". The network of the ladder is now the CNN of steps 2 to 6 with a batch normalisation between every convolution and its ReLU (434,074 weights), trained for 100 epochs with a learning rate that falls from 0.001 to zero along a cosine, the weights of the last epoch; flattening head, dropout 0.2 before the last layer, no weight decay, no scaling layer, the augmentation of E04b. Its file is `outputs/ladder/L07/submission_E06d_mean_of_eight.csv`; Valeriia uploaded it on 1/12: public score 0.7431 (E04b: 0.6574). From here on networks are trained for a fixed budget and compared on their plain answers at the last epoch; the mean over the eight symmetries is measured at the end, on what was kept.

### Compared with the team's first analysis

Read after our own results (`research_archive/shared/RESEARCH_LOG.md` on `andre/main`, last changed on 25/11; entries E03, E10, E12, E13 and E15); what it says on each of the four questions is in the "Compare" line of each card. In sum: the teammate's log has the learning-rate schedule as one of several changes made together (0.590 to 0.736 on his clean validation fold, not separated) and a per-image normalisation by the sky level for his hand-made features; it has nothing on the head of his CNN and nothing on batch normalisation. His validation protocol differs from ours, so no number of his is on our scale. New here: each of the four changes alone, with three seeds, on the same pictures and with a rule written in advance; that for this network the schedule alone moves nothing that counts while batch normalisation alone gives 0.06; that pooling costs 0.11 without batch normalisation; and what a fixed budget shows about the spread of the seeds.

### Not done in this step

- **Mixup and cutout** (slides 08, pp. 70–72): Valeriia's decision of 1/12, "not now". Each would be one more experiment of three runs.
- **The second laptop** (an RTX 3070): not touched, her decision of 1/12; every run of this step is on the one laptop with the Intel GPU.
- Outside the step by the plan: more layers or channels, dropout after the blocks, a warm-up, label smoothing, another optimizer, class weights (step 8).

### Still open

- The file of E05a (step 6) is not uploaded. After the public score of the file of this step (0.7431 on 1/12) it would only add a fourth point to the comparison of our offline scores with the leaderboard.
- Global average pooling together with batch normalisation: three runs, not made.
- Why E06b lost the class "disturbed" that the saved networks without tone kept on scaled input: two possible reasons (card of E06b), not told apart.
- Valeriia made no prediction for the four experiments: asked on 1/12 at 19:40, she chose to see the results without predicting. Her three questions on the step are still to be answered.

### Added on 2/12: E06e, the weight decay and the dropout rate chosen by cross-validation

Notebook: [L07b_cross_validation.ipynb](L07b_cross_validation.ipynb), run in the night of 1/12 (19:18 to 02:24, 7 h 6 min; log in `outputs/ladder/L07b/run.log`).

- **Idea.** E06d has two brakes against overfitting that nobody chose by a measurement: a dropout rate of 0.2 and no weight decay. Choose both without looking at fold 0: for every candidate, four runs on the training side of the frozen split (train on three of the folds 1 to 4, score on the fourth).
- **Course link.** Slides 03, pp. 6–10, 13 and 16 (cross-validation), pp. 14–15 (weight decay), pp. 17–22 (dropout); the lab of Lecture 3, "Cross Validation and Tuning", whose grid of weight decays (0, 0.1, 1.0) is used.
- **The rule, written before the runs.** A candidate replaces the current value only if its mean over the four folds is higher and it is the better one in at least three of the four folds. Weight decay first (with the dropout rate of 0.2), then the dropout rate (with the chosen weight decay). Only if a value changes are three seeds trained on all of folds 1 to 4 and scored on fold 0; the new network is kept unless a difference counts against it on either score.
- **Prediction.** The plan expected little from either brake, since the network does not fit its own training images fully (0.80), and had allowed for a weight decay of 1.0 that would be clearly bad. Valeriia's prediction: none asked for this notebook; she saw the first fold scores during the run.
- **The search** (20 runs of about 16 minutes, 335 minutes of training):

| Candidate | Mean of the four folds | By fold | Own training images | Against the current value |
|---|---|---|---|---|
| weight decay 0 (current), dropout 0.2 | 0.722 ± 0.022 | 0.717, 0.754, 0.708, 0.710 | 0.784 | – |
| weight decay 0.1 | 0.721 ± 0.017 | 0.730, 0.739, 0.703, 0.711 | 0.792 | − 0.002, better in 2 of 4: no |
| **weight decay 1.0** | 0.732 ± 0.021 | 0.730, 0.758, 0.707, 0.734 | 0.802 | + 0.010, better in 3 of 4: **chosen** |
| **dropout 0**, weight decay 1.0 | 0.735 ± 0.010 | 0.735, 0.742, 0.720, 0.742 | 0.801 | + 0.002, better in 3 of 4: **chosen** |
| dropout 0.2 (current), weight decay 1.0 | 0.732 ± 0.021 | 0.730, 0.758, 0.707, 0.734 | 0.802 | – |
| dropout 0.5, weight decay 1.0 | 0.730 ± 0.008 | 0.724, 0.742, 0.725, 0.730 | 0.789 | − 0.002, better in 1 of 4: no |

- **Result on fold 0 (E06e: weight decay 1.0, dropout rate 0; three seeds, 26 to 30 minutes each).** Clean 0.744 ± 0.009, test-like 0.736 ± 0.006; 75.7 and 74.7 right of 100 (E06d: 73.3 and 71.8). Against E06d: clean + 0.023 (+ 0.002 to + 0.044), test-like + 0.028 (+ 0.009 to + 0.046): both better by rule 7. F1 of "disturbed" 0.184 against 0.202, − 0.018 (− 0.129 to + 0.094): undecided. With the mean over the eight symmetries: clean 0.761 ± 0.010, test-like 0.752 ± 0.006 (77.3 and 76.3 right of 100).
- **Observed.** The strong weight decay did not act as a brake: with it the network fits its own training images better (0.802 against 0.784 in the search; 0.832 against 0.801 on the three seeds) and ends with a lower loss on the training side and on the held-out side, and the gap between own and new images grows a little (0.088 against 0.080). That is what one expects if, in a network with batch normalisation, weight decay works through the effective learning rate (the size of a convolution's weights does not change what the layer computes; smaller weights make the same step turn them further). The notebook does not test this explanation; the next notebook searches the learning rate together with the weight decay. A dropout rate of 0.5 does act as a brake (it lowers the fit and narrows the gap), and the held-out score gains nothing from it.
- **What did not go as hoped.** The best weight decay is the largest value that was tried: the search has not seen what lies beyond it. The margin for the dropout rate (0.002) is inside the noise: the choice says that dropout is not needed here, not that it hurts. Fold 0 measures two changed values at once and cannot say which carries the gain; the cross-validation points to the weight decay. The lower end of the clean interval is + 0.002. "Disturbed" does not move (4, 4, 6 of 37 recognised; E06d: 5, 6, 5).
- **Decision.** E06e is kept: the chain of kept networks is E04b → E06a → E06d → E06e. Its file, `outputs/ladder/L07b/submission_E06e_mean_of_eight.csv` (seed 42 with the mean of eight: clean 0.752, test-like 0.747; 14,736 rows, checked by the notebook), is written and was not uploaded: the file of E06f replaced it on 3/12.

### Added on 2/12: the input size, 256 px against 128 px (two runs of three)

Notebook: [L07c_input_size.ipynb](L07c_input_size.ipynb). **It has not been executed to its end;** what follows is from the log of its first execution (`outputs/ladder/L07c/run_interrupted.log`) and the two runs it saved.

- **Idea.** The hosts' images are 256 px; every notebook so far averages them down to 128 px. Train the kept network (E06e, the flattening head on both sides) on the full-size images, with the same augmentation at twice the shift, and compare with the three seeds of E06e at 128 px, which are read and not trained again. The rule, written before the runs: 256 px is kept only if a difference counts in its favour on the test-like score and none against it on the clean score.
- **What happened.** The notebook started at 02:24 on 2/12. The laptop ran on its battery for stretches of the night (the system log shows the changes of the power source; it was not plugged in from 02:02 on); at 03:10 the battery was empty and the laptop slept until 08:36. The training went on at the epoch where it had stopped. The time limit per cell of our runner counts the hours asleep, so the execution could not have reached its end: it was stopped after its second run was saved (12:51).
- **A rule for the third run, agreed with Valeriia at 11:31, before the second run ended** (the first run had come out a little below its twin): the third run is trained right away only if the second beats its 128 px twin on the test-like score; otherwise it is postponed and the laptop goes to the learning-rate search. The second run did not beat its twin.

| Seed | Clean, 128 px (E06e) | Clean, 256 px | Test-like, 128 px | Test-like, 256 px |
|---|---|---|---|---|
| 42 | 0.7347 | 0.7248 | 0.7304 | 0.7172 |
| 43 | 0.7452 | 0.7350 | 0.7351 | 0.7241 |
| 44 | 0.7525 | not trained | 0.7415 | not trained |

- **Reading.** Both runs lie about 0.01 below their twins on both scores, at about 90 s per epoch against 17 s (the network has 556,954 weights instead of 434,074: the last layer has 16,384 inputs instead of 4,096). Two runs give no verdict by the protocol (three seeds, a bootstrap interval), and a difference of 0.01 is about the spread of the seeds. What they do say is enough for the decision the rule asks for: there is no sign of a gain that would count in favour of 256 px.
- **Decision.** The ladder stays at 128 px. The two runs stay on disk; the notebook can read them when it is executed again (a run that an interrupted execution finished is read, not trained, after a check that its reloaded weights give the scores of its last epoch), so the third run and the full comparison cost one run of about two and a half hours if a free slot appears. Until then this experiment is **not finished**, and its notebook holds no outputs.

### Added on 2/12: the learning rate with the weight decay, then the budget of epochs

Notebook: [L07d_learning_rate_and_budget.ipynb](L07d_learning_rate_and_budget.ipynb). Run on 2/12 in two starts (13:04 to 21:19, stopped by hand; 21:19 to 23:44, which read the finished runs from disk), 32 training runs in all; `check_nb.py`: 34 cells, 18 code cells, 0 not executed, 0 error outputs. Log: `outputs/ladder/L07d/run.log`. This notebook chooses on folds 1 to 4 and measures nothing on fold 0: it adds no row to the results table.

- **Idea.** Two numbers of the recipe had never been chosen by a measurement: the starting learning rate (0.001, the value of the course lab) and the budget (100 epochs, a round number fixed before the runs of 1/12). Choose both the way L07b chose. The learning rate is searched on one grid with the weight decay: `AdamW` multiplies the two at every step, and with batch normalisation weight decay acts through the effective learning rate.
- **Course link.** Slides 03, pp. 6–10, 13 and 16; the lab of Lecture 3, "Cross Validation and Tuning".
- **The rule, written before the runs.** As in L07b: a candidate replaces the current value only if its mean over the four folds is higher and it is the better one in at least three of the four folds.
- **Prediction** (in the notebook, before the runs): the lowest learning rate loses; the corner with the highest learning rate and the strongest decay may not train; whether 0.003 beats 0.001 is not known; 200 epochs score at least as well as 100. Valeriia made none before the run; with four cells known she judged that the current values were already right, and the other cells agreed.
- **Stage 1, the grid** (mean clean weighted F1 of the four held-out folds; 100 epochs; in brackets the same networks on their own training images):

| Learning rate | Weight decay 0.3 | 1.0 | 3.0 |
|---|---|---|---|
| 0.0003 | 0.688 (0.747) | 0.693 (0.750) | 0.705 (0.759) |
| 0.001 | 0.729 (0.797) | **0.735 (0.801), the current cell** | 0.724 (0.768) |
| 0.003 | 0.707 (0.786) | 0.686 (0.753) | not run |

- **Stage 2, the budget,** at 0.001 with 1.0: 100 epochs 0.735 ± 0.010 (own images 0.801); **200 epochs 0.758 ± 0.029** (own images 0.879): + 0.023, better in three of four folds (+ 0.040, + 0.039, − 0.004, + 0.016): chosen.
- **Observed.** The current cell stays: none of the seven others passes the rule. The learning rate matters most: at a weight decay of 1.0 both neighbours lose 0.04 to 0.05 in all four folds, so the lab's value was the right one. Near the top the weight decay matters little (0.729, 0.735, 0.724), and beyond 1.0 it begins to act as a brake (own images 0.768, gap 0.044). With the low learning rate more decay helps (0.688, 0.693, 0.705). The product of the two is not all that matters: cells with the same arithmetic of the decay differ by 0.03 to 0.04 in favour of the learning rate of 0.001. With twice the epochs the network fits its own images much more (0.879 against 0.801): it had not finished at 100. About a third of that arrives on new images, and the gap between own and new nearly doubles (0.122 against 0.067). "Disturbed" is recognised in 32 of 145 held-out images with 200 epochs, against 17.
- **What did not go as hoped.** The grid of stage 1 cost about eight hours and gave no gain, only the knowledge that the two values were right. **One of its nine cells (0.003 with 3.0) was left out after 25 of the 32 runs,** when the current cell led the seven finished ones and both steps towards that corner had lowered the score: Valeriia asked whether there was a point in waiting for an answer that was already clear, and decided to go on. This was decided after seeing results, not by a rule written before; the notebook says so and shows the cell as not run. Only one longer budget was tried. The spread of the folds grows with 200 epochs (fold 3 gains nothing).
- **Decision.** The recipe the search ends with is that of E06e with 200 epochs. It is not yet the network of the ladder: notebook L07e trains it on all of folds 1 to 4 with three seeds and scores it on fold 0 (experiment E06f), under a stricter rule because a run now costs twice as much.

### Added on 3/12: E06f, the recipe of the search on fold 0, and the size of the network

Notebook: [L07e_size_and_confirmation.ipynb](L07e_size_and_confirmation.ipynb). Run in the night of 2/12 in three starts, one after the other without a pause: stage 4 alone (23:44 to 02:19), stage 3 alone (02:19 to 04:23), then the notebook with both stages (04:23 to 04:28), which read what the two others had left. `check_nb.py`: 38 cells, 21 code cells, 0 not executed, 0 error outputs. Log: `outputs/ladder/L07e/run.log`.

- **Idea.** Measure the recipe of the search once on pictures that chose nothing: E06e with 200 epochs, three seeds on all of folds 1 to 4, scored on fold 0 (E06f). And ask the question of the plan about capacity: does a wider network (32 channels in the first block instead of 16; 1,651,498 weights against 434,074) do better, by the same cross-validation?
- **Course link.** Slides 03, pp. 6–10, 13 and 16; the lab of Lecture 3; the lab of Lecture 6 for `initial_channels`.
- **The rules, written before the runs.** Size: the rule of the search (higher mean and better in three of four folds). E06f: kept if no difference counts against it on either score and, because a run costs twice as much, only if in addition a difference counts in its favour on the test-like score.
- **Prediction** (in the notebook, before the runs): the wider network fits its own images better, and the held-out score may or may not follow; the gain of the search on fold 0 should be smaller than on the folds. Valeriia: none asked.
- **E06f on fold 0** (three seeds of 50 minutes): clean 0.782 ± 0.014, test-like 0.778 ± 0.011; 78.9 and 78.4 right of 100 (E06e: 75.7 and 74.7). Against E06e: clean + 0.038 (+ 0.019 to + 0.058), test-like + 0.042 (+ 0.026 to + 0.058): both better; F1 of "disturbed" 0.315 against 0.184, + 0.131 (− 0.011 to + 0.265): undecided, 10, 8 and 10 of 37 recognised (E06e: 4, 4, 6). With the mean over the eight symmetries: clean 0.795 ± 0.003, test-like 0.787 ± 0.002 (80.0 and 79.3 right of 100).
- **The size** (100 epochs, learning rate 0.001, mean of the four folds): the current network 0.735 (own images 0.801, 17.5 minutes a run); the wider network 0.728 (own images 0.815, 30.3 minutes a run): − 0.007, better in one fold of four by 0.00002. It does not pass.
- **Observed.** Twice the epochs is the largest gain of the study, and larger on fold 0 than in the search (+ 0.038 against + 0.023), against our expectation; the runs here train on all four folds, and the budget was chosen between two candidates only. The network fits more (0.891 on its own images against 0.832) and the gap to new images grows (0.109 against 0.088). Nearly four times the weights buy 0.014 on the network's own images and nothing on new ones: at 100 epochs capacity was not what held the network back, time was. The plan had named capacity as the most likely lever of the study; that was wrong.
- **What did not go as hoped.** The wider network gave nothing. It was tried at one learning rate and 100 epochs only; the deeper network and the wider one with 200 epochs were not run. A wider network that had passed would not have been measured on fold 0 in this notebook, for time. The seeds of E06f lie further apart than those of E06e (0.014 against 0.009). The gap between own and new images is now 0.11.
- **Decision.** **E06f is kept:** the chain of kept networks is E04b → E06a → E06d → E06e → E06f. Its file, `outputs/ladder/L07e/submission_E06f_mean_of_eight.csv` (seed 42 with the mean of eight: clean 0.797, test-like 0.785; 14,736 rows, checked by the notebook), was written in the night of 2/12 and uploaded by Valeriia on 3/12 (next point). Written before the upload: from the two uploads of networks trained with the looks the public score lay about 0.02 above the test-like score of the file, which would put this one at about 0.80: an expectation, not a result.
- **The public score (3/12).** Valeriia uploaded the file at about 11:20: **public leaderboard 0.7974**, her best so far (the file of E06d: 0.7431; the first file of the ladder, E04b: 0.6574). The network of the file has clean 0.7965 and test-like 0.7848 with the mean of eight, so the public score lies 0.013 above its test-like score and 0.001 above its clean score. The expectation of about 0.80 held; the rule "test-like + 0.02" would have said 0.805, which is 0.008 too high. For the three files of networks trained with the looks the public score lies 0.021 (E04b), 0.019 (E06d) and 0.013 (E06f) above the test-like score of the file. Between the files of E06d and E06f the leaderboard rose by 0.054, and their test-like and clean scores by about 0.06 each (0.724 → 0.785 and 0.733 → 0.797): the gain of the hyperparameter study (a weight decay of 1.0 with no dropout, then 200 epochs) is there on the test set too, a little smaller than on fold 0. One file and one seed per network: these are single points, with no interval. For comparison, read on 3/12 from Andrea's research logs as he pushed them on 1/12: the team's best public score is 0.8636, an ensemble of fine-tuned pretrained networks. Step 9 is where the ladder starts on pretrained networks.

### Planned, not run

- **L07f**, [L07f_pooling_with_batch_norm.ipynb](L07f_pooling_with_batch_norm.ipynb): E06g, the kept network with global average pooling instead of flattening. Proposed by Valeriia on 2/12 after the lesson on E06c; written and checked without the GPU; **planned, not run** (her word of 2/12: not yet).

## Step 9: transfer learning, E08 (3/12)

Notebook: [L09_transfer_learning.ipynb](L09_transfer_learning.ipynb). One run on 3/12 from 13:59 to 16:13: 2 h 14 min on the laptop's Intel GPU, half an hour of it standby pauses of the laptop. `check_nb.py`: 45 cells, 25 code cells, 0 not executed, 0 error outputs. Log: `outputs/ladder/L09/run.log`. The notebook needs two things that are not in the team's lock file, both installed or downloaded on 3/12 after Valeriia's yes to a question that named every file, its source and its size: the package `torchvision` 0.29.1 (in our own environment only; `uv.lock` and `pyproject.toml` are unchanged) and three ImageNet-1k weight files from `download.pytorch.org` (in `outputs/ladder/pretrained/`, outside Git).

**Question.** Every network of the ladder learned its filters from our 2,399 training images. What do filters give that were learned elsewhere: a general-purpose pretrained network, kept exactly as it is, with a new last layer for our ten classes?

**Course link.** Slides 08, pp. 107–130 (transfer learning and fine-tuning; p. 123: train the new output layer first, unfreeze afterwards). Lab of Lecture 7, "Transfer Learning and Fine-Tuning": EfficientNet-B0, frozen, with a dropout and a linear layer on top. Rule 3 of the competition forbids external data and allows pretrained weights of general-purpose models; ImageNet weights are the second.

**Predictions.** Written in the plan before any run (`steps/S09_working_plan.md` in our notes): E08 most likely below E06f on both scores, between 0.60 and 0.75 on the clean one; a larger distance between the clean and the test-like score than for E06f; random weights far below pretrained ones; the last stage of the backbone not clearly better than the stage before it; a small gap between own and new images; no expectation for the backbone or for the input size. Valeriia's prediction: offered on 3/12, none made.

### What we did

- **Three words.** A *pretrained backbone* is a network whose weights were learned before, on another task: here ImageNet-1k, 1.28 million everyday photographs in 1,000 classes. Its convolution layers turn a picture into a short list of numbers, the *features*; its own last layer (features → 1,000 classes) is thrown away. *Frozen:* no weight of the backbone changes (no gradient is computed for it, and it runs in evaluation mode). The *head* is the new last part and the only thing that is trained: a linear layer from the features to our ten classes.
- **Features are computed once.** A frozen backbone gives the same features for the same picture every time. So each training image went through each backbone once, in 16 augmented views (the augmentation of E04b at full size), the features were stored, and every head was trained on stored numbers, in seconds, on the CPU.
- **Six candidates ("eyes"):** ResNet-18, EfficientNet-B0 (the backbone of the lab) and ConvNeXt-Tiny from `torchvision`, each at 224 px and at 128 px. The whole picture is resized (the published recipe cuts out the centre; the outer part of a galaxy image belongs to the galaxy) and scaled with the ImageNet mean and standard deviation.
- **The search, on folds 1 to 4 with fold 0 closed,** by the rule of step 7: a candidate replaces the current value only if its mean over the four folds is higher and it is the better one in at least three of them. For every eye: the learning rate (0.0003, 0.001, 0.003, 0.01) with the weight decay (0, 0.1, 1.0), then the dropout rate (0, 0.1, 0.5), then a hidden layer of 256 units against none; start: the lab's recipe (0.001, no weight decay, dropout 0.1). Then the eye, each with its own head; start: EfficientNet-B0 at 224 px. Scored on the held-out images in three random looks each (our own generator of looks; the protocol's copies exist for fold 0 only). 90 candidates, 360 heads.
- **E08 is the one eye and head the search ends with:** three seeds, each trained on all 2,399 training images for 100 epochs (AdamW, a cosine learning rate, the weights of the last epoch) and scored once on fold 0 under the frozen protocol, against the stored answers of E06f.
- **The rules, written before any result and applied by the notebook:** E08 becomes the network of the ladder only if a difference counts in its favour on the test-like score and none counts against it on the clean score; otherwise E06f stays and no file is written; whatever E08 scores, it is the starting point of step 10; the diagnostics decide nothing.
- **Checked:** each weight file loads with every key matched, carries the hash of its name and has the published number of weights; no weight of a backbone asks for a gradient, and the fingerprint of every tensor of every backbone is the same at the end of the notebook as after loading; an image gets the same features alone, in a batch and twice; the stored answers of E06f give its recorded scores; the augmentation is the code of the earlier notebooks, unchanged; the three checksums of the protocol are asserted at the start and unchanged at the end.

### Results

**The search** (weighted F1, mean of the four folds):

![Every eye with its own head](figures/L09_search_eyes.png)

| Eye | Its head: learning rate, weight decay, dropout | Held-out, three looks | Held-out, as they are | Own training images | Against the start |
|---|---|---|---|---|---|
| ResNet-18, 224 px | linear: 0.01, 0, 0.1 | 0.484 | 0.507 | 0.564 | − 0.064, better in 0 of 4 |
| ResNet-18, 128 px | hidden layer of 256: 0.003, 0, 0 | 0.457 | 0.472 | 0.571 | − 0.091, 0 of 4 |
| EfficientNet-B0, 224 px (the start) | linear: 0.01, 0.1, 0 | 0.548 | 0.565 | 0.702 | – |
| EfficientNet-B0, 128 px | linear: 0.01, 0, 0.1 | 0.518 | 0.524 | 0.653 | − 0.030, 0 of 4 |
| **ConvNeXt-Tiny, 224 px** | **linear: 0.01, 0, 0** | **0.602 ± 0.010** | 0.615 | 0.723 | **+ 0.054, 4 of 4: chosen** |
| ConvNeXt-Tiny, 128 px | hidden layer of 256: 0.01, 0, 0 | 0.553 | 0.564 | 0.669 | + 0.005, 3 of 4: passes, with the lower mean |

For comparison: the recipe of E06f scored 0.758 on the same folds, images as they are (notebook L07d).

**E08 on fold 0:** the frozen ConvNeXt-Tiny at 224 px (27,820,128 weights, none changed) with a linear head (7,690 weights, the only ones trained).

![Scores](figures/L09_scores.png)

| | Clean | Test-like | Right of 100, clean | Right of 100, test-like | Own training images |
|---|---|---|---|---|---|
| E06f (the reference) | 0.782 ± 0.014 | 0.778 ± 0.011 | 78.9 | 78.4 | 0.891 |
| **E08** | 0.617 ± 0.010 | 0.598 ± 0.005 | 62.2 | 60.4 | 0.720 |
| E08 − E06f (95 % interval) | **− 0.165 (− 0.203 to − 0.130): worse** | **− 0.180 (− 0.213 to − 0.147): worse** | | | |
| E06f, mean of eight | 0.795 ± 0.003 | 0.787 ± 0.002 | 80.0 | 79.3 | |
| E08, mean of eight | 0.639 ± 0.007 | 0.614 ± 0.001 | 64.5 | 62.1 | |
| E08 − E06f, mean of eight | − 0.156 (− 0.193 to − 0.120): worse | − 0.173 (− 0.206 to − 0.140): worse | | | |

Mean ± standard deviation of three seeds (E08 by seed: clean 0.606, 0.619, 0.625; test-like 0.594, 0.603, 0.596). Three more readings of the same answers; none of them decides anything:

- **"Disturbed":** 11, 11 and 10 of its 37 images recognised (E06f: 10, 8, 10); F1 0.360 against 0.315, + 0.045 (− 0.088 to + 0.181): undecided.
- **Class by class** (F1 on the clean images, E08 against E06f): in-between smooth 0.58 against 0.90, merging 0.55 against 0.82, cigar smooth 0.47 against 0.73, barred spiral 0.61 against 0.81, round smooth 0.71 against 0.88, loose spiral 0.51 against 0.68, tight spiral 0.55 against 0.68: worse in all seven. Undecided: edge-on without bulge 0.80 against 0.86, edge-on with bulge 0.85 against 0.91, and "disturbed".

![Class by class](figures/L09_classes.png)

- **The test-like copies by what was done to them** (right answers of 100, E08 against E06f): nothing changed 63.7 against 76.8; tone changed 59.1 against 79.2; blur and noise 60.4 against 77.4; channels in another order 57.1 against 76.8.

**Two diagnostics** (a linear layer on the standardised features of the training images as they are, by the four folds of the search, one fixed recipe; fold 0 not used):

![Readable by depth](figures/L09_depth.png)

| Features of ConvNeXt-Tiny at 224 px | Numbers per image | Held-out weighted F1 |
|---|---|---|
| random weights, the last features | 768 | 0.227 ± 0.020 |
| pretrained, after the first layer (patches) | 96 | 0.205 ± 0.015 |
| pretrained, after stage 1 | 96 | 0.317 ± 0.012 |
| pretrained, after stage 2 | 192 | 0.408 ± 0.004 |
| pretrained, after stage 3 | 384 | 0.556 ± 0.032 |
| pretrained, after stage 4 | 768 | 0.581 ± 0.006 |

A random guess gives 0.12.

**Predictions against results.** Held: below E06f on both scores; a larger distance between the clean and the test-like score (0.019 against 0.004); random weights far below pretrained ones and above a guess; the last stage not clearly better than the one before it. Not held: the gap between own and new images is not small (0.104; E06f: 0.109). The clean score came out at the very bottom of the expected range.

### What the results mean

1. **A frozen pretrained backbone with a new head is far below our own CNN.** Of 100 new images it answers 62 right, E06f 79; of 100 copies in the look of the test set 60 against 78. Both differences are more than ten times the spread of the seeds.
2. **The borrowed filters are worth a lot all the same.** The same architecture with random weights gives 0.23 where the pretrained one gives 0.58: what ImageNet taught the filters carries over to galaxies. It is not enough because these filters have never seen a galaxy, and our small CNN (64 times fewer weights) spent 200 epochs on nothing else. In the picture below nothing was trained on our images yet: the two edge-on classes already sit apart, the other classes lie on top of each other.

![The training images as the frozen backbones describe them](figures/L09_features.jpg)

3. **The frozen eye fails where classes differ by degree.** It tells an edge-on galaxy from the rest nearly as well as E06f (undecided on the clean images, a little worse on the copies), and mixes in-between smooth with round smooth (17 of 68 in-between smooth galaxies are called round, seed 42) and the three spiral classes with each other: how round, how tightly wound.
4. **The features set the limit, not the head.** The head reaches only 0.72 on the very images it was trained on; the largest learning rate, no weight decay and no dropout won; a hidden layer added nothing. Larger learning rates and three times the epochs, checked after the run (next section), make the head fit its own images better and leave the held-out score where it was.
5. **The backbone that is better on ImageNet is better on galaxies** (published accuracy 69.8, 77.7, 82.5 of 100; our held-out score 0.484, 0.548, 0.602), **and 224 px beats 128 px for all three** (+ 0.027 to + 0.049), unlike for our own CNN in step 7.
6. **Frozen features move with the colours.** E08 loses most on copies with a changed tone or with the channels in another order, and its two scores lie 0.019 apart. Our own CNN learned from the augmentation, with all its weights, to look past these changes; here only the head could adapt.
7. **The mean over the eight symmetries gives a little more than it gave E06f** (+ 0.022 and + 0.017 against + 0.013 and + 0.009). A likely reason, not tested: ImageNet photographs have an up and a down, and nothing told the frozen filters that a galaxy has none.
8. **Our classes become readable in the third of the four stages** (+ 0.15, the largest step); the last stage adds 0.025. The two stages hold 90 % of the weights of the backbone. So fine-tuning has to reach at least these two, not only the last one.

### What did not go as hoped

- **E08 lies at the bottom of the expected range,** 0.17 below E06f.
- **The chosen learning rate of the head is the largest of its grid, for five of the six eyes,** and the score was still rising towards it. Checked after the results on the same four folds from the stored features (`tools/scratch_step9/edge_check.py` in our notes; fold 0 not read; a diagnostic that decides nothing). Held-out score in three looks, in brackets the head on its own training images:

| Learning rate of the head | 100 epochs | 300 epochs |
|---|---|---|
| 0.01 (chosen) | 0.602 (0.723) | 0.600 (0.755) |
| 0.03 | 0.599 (0.743) | 0.594 (0.769) |
| 0.1 | 0.586 (0.750) | 0.583 (0.770) |
| 0.3 | 0.579 (0.744) | not run |

  Nothing lies beyond the edge: the grid ended where the answer was.
- **What the bank of 16 stored views costs** against a fresh view in every epoch (the lab's way) is not measured: that check of the plan was not run.
- **Several things change at once between E06f and E08:** the filters, the architecture, the input size and its scaling, the head. Step 9 is one idea, not one changed line; only the diagnostic with random weights separates the pretraining from the architecture.
- **The search is scored on looks from our own generator,** not on the protocol's copies; and it took 47 minutes (12 of them a standby pause), not the "seconds" a single head costs: there are 360 heads.
- **The laptop went to standby three times during the run** and ran on its battery for part of it; the run survived, half an hour was lost.

### Decision

By the rules written before the run, **E08 is not kept:** it is worse on both scores. **The network of the ladder stays E06f;** the chain of kept networks is unchanged (E04b → E06a → E06d → E06e → E06f), no submission file is written, and the best file of the ladder is still that of E06f (public 0.7974). By rule 3, E08 is the starting point of step 10: its backbone, its input size and its trained heads. Its probabilities on the scored images and on the copies are stored for the ensemble of step 12 (`outputs/ladder/L09/probabilities_E08.npz`).

### Compared with the team's work

Read after our own result (`research_archive/dell/code/RESEARCH_LOG_DELL.md` on `andre/research/galaxy-morphology-classification`, the lines on frozen features only). Andrea started his pretrained line the same way: frozen encoders at 224 px, the whole picture resized, one view without augmentation, a linear or small head on standardised features. His frozen ConvNeXt-Tiny with a linear head scored 0.580 on one fold (the best epoch chosen on that fold); our fixed linear probe on the same architecture gives 0.577 ± 0.011 on four folds, and our head trained with augmentation 0.615. Different weights (`timm` against `torchvision`), different subsets and folds: the same size is all the comparison says. His frozen EfficientNetV2-S (0.607 over four folds) and frozen DINOv2 ViT-B/14 (0.663) are not among our candidates. He moved on to fine-tuning, as step 10 does. New here: three backbones at two input sizes chosen by one rule; the comparison with a CNN trained from scratch under one protocol with intervals; random against pretrained weights; and where in the backbone our classes appear.

### What we do next

| Step | The one thing that changes | What of step 9 it uses |
|---|---|---|
| 10 (E09) | Fine-tuning: the network of E08 with every weight trainable, a small learning rate chosen on folds 1 to 4 | ConvNeXt-Tiny at 224 px; the head of E08 of the same seed as the start (slide 123: head first, then unfreeze); the finding that stages 3 and 4 matter |
| 12 | An ensemble of E06f with the network of step 10 | the stored probabilities; equal weights fixed in advance |

### Still open

- Valeriia's three questions on the step (what a pretrained network is and what we take from it; what "frozen" means and why the features can be stored; what the result shows and what step 10 changes) are not answered yet, and she made no prediction.
- The check of the stored bank against a fresh view per epoch was not run.

## Step 10: fine-tuning, E09 (3/12 to 4/12)

Notebook: [L10_fine_tuning.ipynb](L10_fine_tuning.ipynb). One run in four starts, from 3/12 17:26 to 4/12 09:18 on the laptop's clock: 10.8 hours of computing on the laptop's Intel GPU, spread over 15.9 hours. The notebook was stopped three times because the laptop was needed, and started again; every finished training run was read from disk, and about eleven minutes of training were lost. `check_nb.py`: 35 cells, 19 code cells, 0 not executed, 0 error outputs. Log: `outputs/ladder/L10/run.log`. Nothing was installed or downloaded for this step: it uses the package `torchvision` and the ConvNeXt-Tiny weight file of step 9.

**Question.** In step 9 the borrowed network was kept exactly as it came, and it lost to our own CNN by 0.17. What happens when its 28 million weights are allowed to learn our galaxies too?

**Course link.** Slides 08, pp. 122–123: fine-tuning retrains the whole network from the pretrained weights with a lower learning rate; best practice is to train the new output layer alone first and to unfreeze afterwards. Lab of Lecture 7, third experiment: the transfer-learning model is loaded, every stage of EfficientNet-B0 is unfrozen and the learning rate goes from 0.001 to 0.00001. The instructors' logbook of 30/11, "Fine-Tuning" (riddles; our reading: the whole network may learn if the machine can carry it; and different learning rates for old and new layers, which this run does not try).

**Predictions.** Written in the plan before any run (`steps/S10_working_plan.md` in our notes): in the search, fine-tuning beats the frozen network in all four folds, by a wide margin at 0.0001 and by less at 0.00001; E09 better than E06f on both scores, between 0.80 and 0.86 on the clean one (held with less confidence once E08 had come out at 0.617); own images well above new ones, a gap larger than the 0.11 of E06f; a small spread of the seeds; no expectation for "disturbed". Valeriia's prediction: offered on 3/12, none made.

### What we did

- **Fine-tuning** is training that goes on from weights that already know something. The backbone starts from its ImageNet weights, the head from the weights step 9 gave it, and from there every one of the 27,827,818 weights may move. In step 9 only 7,690 of them could.
- **The network is the one step 9 ended with,** read from its files and not chosen again: ConvNeXt-Tiny at 224 px with a linear head. Each seed starts from the head of E08 of the same seed (slide 123: a new head starts from random weights, and its first gradients would damage the pretrained filters).
- **The recipe:** AdamW, batches of 64, one learning rate for all weights, no weight decay, a cosine learning rate that falls to zero over 20 epochs, the weights of the last epoch. A training image is a fresh augmented view in every epoch (the augmentation of E04b at full size), as since step 5; the stored bank of step 9 only works for a frozen backbone. ConvNeXt-Tiny has no batch normalisation, so the lab's question of frozen batch statistics does not arise.
- **The search has one knob, the fine-tuning learning rate,** on folds 1 to 4 with fold 0 closed: 0.00001 (the lab's value) and 0.0001. The current value at the start is no fine-tuning at all, the frozen network of step 9 on the same split, so fine-tuning has to earn its place before fold 0 is opened. The rule of step 7: a candidate replaces the current value only if its mean over the four folds is higher and it is the better one in at least three of them. For every split the head is trained again on its three training folds, so the held-out fold is in no head. Scored as in step 9: the held-out images in three random looks each.
- **E09 on fold 0:** three seeds, fine-tuned on all 2,399 training images with the learning rate of the search and scored once under the frozen protocol, against the stored answers of E06f.
- **The rules, written before any result and applied by the notebook:** E09 becomes the network of the ladder only if a difference counts in its favour on the test-like score and none counts against it on the clean score; otherwise E06f stays and no file is written ("undecided" is not "kept"); the diagnostics decide nothing.
- **A look past the edge of the grid, planned before the run:** only if the search chooses its largest learning rate, the next larger one (0.0003) is trained on the same four splits, after everything else is finished and on disk. It reads no image of fold 0 and decides nothing.
- **Checked:** the three checksums of the protocol are asserted at the start and unchanged at the end; the stored answers of E06f and of E08 give their recorded scores; before any training step the assembled network of every seed gives the stored answers of E08 on the clean images of fold 0; the frozen network of every split repeats the score step 9 recorded for it; every weight asks for a gradient, and the backbone is changed after training; the augmentation is the code of the earlier notebooks, unchanged; no image of fold 0 is in any split of the search. The notebook passed its smoke test twice before the run.

### Results

**The search** (weighted F1 on the held-out fold, three random looks per image):

![The search](figures/L10_search.png)

| Fine-tuning learning rate | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | As they are | Training loss, last epoch | By the rule |
|---|---|---|---|---|---|---|---|---|
| none: the frozen network of step 9 (the start) | 0.601 | 0.615 | 0.601 | 0.590 | 0.602 | 0.615 | – | – |
| 0.00001 (the lab's value) | 0.704 | 0.728 | 0.697 | 0.721 | 0.713 | 0.730 | 0.66 | + 0.111, better in 4 of 4: passes, with the lower mean |
| **0.0001** | 0.821 | 0.797 | 0.784 | 0.798 | **0.800 ± 0.016** | 0.811 | 0.23 | **+ 0.198, 4 of 4: chosen** |
| 0.0003 (past the edge of the grid; trained after E09 was judged; decides nothing) | 0.841 | 0.816 | 0.792 | 0.817 | 0.816 | 0.829 | 0.18 | + 0.017 over 0.0001, 4 of 4: it would have replaced it |

For comparison: the recipe of E06f scored 0.758 on the same folds, images as they are (notebook L07d; by fold 0.775, 0.781, 0.716, 0.758). "Disturbed" recognised in the four folds together, of 145: 29, 39 and 55 (frozen, 0.00001, 0.0001).

**E09 on fold 0:** ConvNeXt-Tiny at 224 px with its linear head, all 27,827,818 weights trained for 20 epochs with a learning rate of 0.0001.

![Scores](figures/L10_scores.png)

| | Clean | Test-like | Right of 100, clean | Right of 100, test-like | Own training images |
|---|---|---|---|---|---|
| E06f (the reference) | 0.782 ± 0.014 | 0.778 ± 0.011 | 78.9 | 78.4 | 0.891 |
| E08 (step 9: the same network, frozen) | 0.617 ± 0.010 | 0.598 ± 0.005 | 62.2 | 60.4 | 0.720 |
| **E09** | 0.802 ± 0.006 | 0.798 ± 0.003 | 80.5 | 80.2 | 0.961 |
| E09 − E06f (95 % interval) | **+ 0.020 (− 0.007 to + 0.048): undecided** | **+ 0.020 (− 0.003 to + 0.044): undecided** | | | |
| E09 − E08 (95 % interval) | + 0.186 (+ 0.148 to + 0.223): better | + 0.201 (+ 0.167 to + 0.234): better | | | |
| E06f, mean of eight | 0.795 ± 0.003 | 0.787 ± 0.002 | 80.0 | 79.3 | |
| E09, mean of eight | 0.810 ± 0.012 | 0.806 ± 0.005 | 81.5 | 80.9 | |
| E09 − E06f, mean of eight | + 0.016 (− 0.010 to + 0.041): undecided | + 0.019 (− 0.006 to + 0.043): undecided | | | |

Mean ± standard deviation of three seeds (E09 by seed: clean 0.807, 0.804, 0.796; test-like 0.801, 0.798, 0.795. E06f: clean 0.770, 0.778, 0.798; test-like 0.767, 0.778, 0.788). A difference counts when its 95 % interval over pictures does not contain zero and it is larger than the spread of the seeds (0.014 and 0.011 here). Both differences pass the second test and fail the first. More readings of the same answers; none of them decides anything:

- **"Disturbed":** 10, 10 and 9 of its 37 images recognised (E06f: 10, 8, 10; E08: 11, 11, 10); F1 0.303 against 0.315, − 0.011 (− 0.166 to + 0.124): undecided.
- **Class by class** (F1 on the clean images, E09 against E06f): better in two classes, on both scores: tight spiral 0.80 against 0.68 (+ 0.117, + 0.041 to + 0.198) and edge-on with bulge 0.95 against 0.91 (+ 0.048, + 0.011 to + 0.091). Undecided in the other eight: merging 0.85 against 0.82, barred spiral 0.84 against 0.81, round smooth 0.87 against 0.88, in-between smooth 0.90 against 0.90, cigar smooth 0.70 against 0.73, loose spiral 0.68 against 0.68, edge-on without bulge 0.86 against 0.86, and "disturbed". Worse in none.

![Class by class](figures/L10_classes.png)

- **The test-like copies by what was done to them** (right answers of 100, E09 against E06f): nothing changed 79.3 against 76.8; tone changed 81.1 against 79.2; blur and noise 77.9 against 77.4; channels in another order 79.3 against 76.8.
- **The curves.** The two scores of fold 0 were written down every five epochs and chose nothing. The training loss falls from 1.3–1.4 to 0.20–0.22. The test-like score rises at every look in every seed (0.73–0.75, 0.77–0.78, 0.78–0.79 and 0.795–0.801 after 5, 10, 15 and 20 epochs) and reaches the mean of E06f after 10 to 15 epochs.

![Curves](figures/L10_curves.png)

**Predictions against results.** Held: fine-tuning beats the frozen network in all four folds at both learning rates, by more at 0.0001; own images well above new ones (a gap of 0.159 against 0.109); a small spread of the seeds (0.006 and 0.003). Not held: "better than E06f on both scores". E09 is ahead on both, and the rule calls both undecided; the clean score lies at the bottom of the expected range (0.80 to 0.86).

### What the results mean

1. **Fine-tuning changes the borrowed network completely.** Frozen, it answered 62 of 100 new images right; with every weight trained for 20 epochs it answers 80.5. On both scores E09 is better than E08 by 0.19 to 0.20, far outside any interval. The pretrained filters were a good start that had never seen a galaxy; twenty epochs on 2,399 galaxies were enough to adapt them.
2. **Against our own CNN the answer is "ahead, not proven".** E09 is 0.020 above E06f on both scores: about ten pictures of 598. The 95 % intervals reach from − 0.007 to + 0.048 and from − 0.003 to + 0.044; they contain zero, and by the rule written before the run that is "undecided". On the test-like score every seed of E09 lies above every seed of E06f; on the clean score the seeds overlap.
3. **The folds of the search lean further the same way.** On folds 1 to 4, images as they are, fine-tuning scores 0.811 where the recipe of E06f scored 0.758: ahead in all four folds (+ 0.059, + 0.017, + 0.086, + 0.051). On fold 0 the lead is 0.020. There a run has one seed and a quarter fewer training images, and the rule reads fold 0 only: a hint that the lead is real, and no more.
4. **The larger the learning rate, the better, as far as we went:** 0.713, 0.800 and 0.816 for 0.00001, 0.0001 and 0.0003. The lab's value is too small for a budget of 20 epochs: its training loss ends at 0.66, and the weights have moved little when the schedule reaches zero. The best value may lie beyond 0.0003.
5. **With a fresh augmented view in every epoch, all the weights learn to look past colour.** The two scores of E09 lie 0.004 apart, as for E06f; for the frozen E08 it was 0.019. Where the channels are in another order E09 answers 79.3 of 100 right (E08: 57.1).
6. **It gains where a class differs from its neighbour by degree:** tight spiral against loose spiral (47 of the 61 tight spirals recognised by seed 42; E06f: 37) and edge-on with bulge. "Disturbed" does not move: about 10 of 37, as for E06f.
7. **It learns its training images nearly by heart and is no worse on new ones for it.** 0.96 on its own images, 0.80 on new ones: a gap of 0.16 (E06f: 0.11). The instructors' riddle of 1/12 says to look before a regulariser is added. The look says there is room for one; it does not say that one would help.
8. **The mean over the eight symmetries gives it less than it gave the frozen network** (+ 0.008 on both scores; E08: + 0.022 and + 0.017; E06f: + 0.013 and + 0.009). A likely reason, not tested: training on mirrored and turned views taught the fine-tuned filters what the frozen ones did not know, that a galaxy has no up and no down.

### What did not go as hoped

- **No kept network and no new file.** The lead over E06f is there in the numbers and too small for 598 pictures and three seeds to prove; a difference of about 0.03 would have counted.
- **The learning rate ended at the edge of its grid, for the second step in a row.** This time the check was planned and ran by itself: 0.0003 is better than the chosen 0.0001 in all four folds (+ 0.017). So E09 was not trained with the best learning rate we know of, and 0.0003 is again the largest value tried.
- **The first steps of fine-tuning throw the network off, and the recipe has no warm-up.** AdamW sizes the step of each weight from the gradients it has seen so far; at the first steps it has seen almost none, so all 28 million weights move by the full learning rate at once. The mean loss of the first epoch is 1.4 to 1.7 at 0.0001 and 2.3 to 2.6 at 0.0003 (the network starts at 1.1; a random guess gives 2.30). It is back below its start in the second epoch. A check on training images before the run (`tools/scratch_step9/warmup_check.py` in our notes) showed that a warm-up removes the jump and gives no lead after two epochs, so the recipe was left as planned; what the jump costs after 20 epochs was not measured.
- **"Disturbed" did not improve.**
- **Several things differ between E06f and E09 at once** (the filters, the architecture, the input size, the budget): the step is one idea, not one changed line.
- **The search is scored on looks from our own generator,** with one seed per split.
- **One night became sixteen hours.** The run stood still for five of them: it was stopped three times because the laptop was needed. In the evening of 3/12 the charger was out for most of an hour while the run trained, and the battery fell from 59 % to 14 %. Nothing was lost; nothing would have stopped the run either.

### Decision

By the rules written before the run, **E09 is not kept:** it is undecided on both scores. **The network of the ladder stays E06f;** the chain of kept networks is unchanged (E04b → E06a → E06d → E06e → E06f), no submission file is written, and the best file of the ladder is still that of E06f (public 0.7974). The three networks of E09 and their probabilities on the scored images and on the copies are stored for the ensemble of step 12 (`outputs/ladder/L10/`, outside Git). The first candidate for a next run is the same recipe with a learning rate of 0.0003. It is an expensive run and waits for Valeriia's word.

### Compared with the team's work

Read after our own result, on 4/12 (`research_archive/hp/code/RESEARCH_LOG_HP.md` and `research_archive/dell/code/RESEARCH_LOG_DELL.md` on Andrea's research branches: the passages on his fine-tuned ConvNeXt networks; his code was not read). His fine-tuned ConvNeXt-Tiny differs from E09 in what it starts from and in how it is trained: weights from DINOv3, a self-supervised pretraining on a far larger collection of images, loaded through `timm` (ours: the ImageNet-1k weights of `torchvision`); a learning rate of 0.001 for the head and 0.00002 to 0.00005 for the backbone (ours: 0.0001 for everything); a correction of the channel order in front of the network. His log gives 0.811 for it with the last two stages trained and about 0.82 with all of them, on his own out-of-fold folds 1 to 4; 0.83 for ConvNeXt-Base; 0.84 for a bag of four ConvNeXt-Large. Ours: 0.811 on our folds 1 to 4, images as they are, and 0.829 with the learning rate past the edge. Different weights, folds, image subsets and scoring: that the two lines end at the same size is all the comparison says. His log also reports what did not help him on top of that recipe: layer-wise learning rates, progressive unfreezing, LoRA, adapters, weight averaging, label smoothing, class weights, rotation augmentation, twice the epochs. His public scores of 0.855 to 0.869 are blends of several such networks with a DINOv2 vision transformer, not one network. New here: fine-tuning measured against the same network frozen and against a CNN trained from scratch, under one protocol with intervals; the learning rate chosen by a rule that starts from "no fine-tuning"; a planned look past the edge of the grid.

### What we do next

| Step | The one thing that changes | What of step 10 it uses |
|---|---|---|
| 10, a second run (waits for Valeriia's word) | E09 with a learning rate of 0.0003 on fold 0: three seeds, the same rule | the four finished search runs with 0.0003; the recipe, unchanged |
| 12 | An ensemble of E06f with the fine-tuned network | the stored probabilities; equal weights fixed in advance |

### Still open

- Whether a second run is made, and with what: Valeriia's choice.
- The explanations step 10 owes for the oral: what fine-tuning changes, step by step; why the head is trained first; the jump of the first steps of AdamW; why "undecided" is not "kept". Her three questions on step 9 are not answered yet either, and she made no prediction for E09.
- Not tried: a warm-up; a smaller learning rate for the backbone than for the head; a longer budget; anything against the gap between own and new images.
