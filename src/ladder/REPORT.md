# Learning ladder: report

AN2DL challenge 2026/27, team Al Dente Layers. This folder holds a second, step-by-step line of experiments (Valeriia): start from the simplest model, add one idea per step, measure it and explain it.

One short section per step: the question, what we did, what we found, what we do next. Code and full outputs are in the notebooks of this folder; the figures here are copies of what the notebooks save to `outputs/ladder/`.

## Results at a glance

| Step | Model | Offline weighted F1 | Public leaderboard | Lesson in one line |
|---|---|---|---|---|
| floor | always the largest class | 0.050 | – | weighted F1 gives almost nothing for getting one class out of ten |
| floor | random guess with the class frequencies | 0.122 | – | a real model must be far above this |
| 2 | E01 naive baseline: the lab's CNN, 128 px, data as given, random split | 0.461 ± 0.014 (naive validation, 3 seeds) | not submitted yet | the network learns its training images by heart and picks up the bright-copy trap; this validation score cannot be trusted |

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

- We assume the original, unaltered image carries the right label and the copy the wrong one. Step 4 tests it.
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
- How much of the confusion 2 ↔ 3 and 5 ↔ 6 comes from the copies and how much from the classes looking alike: step 4 measures it by training without the copies.
