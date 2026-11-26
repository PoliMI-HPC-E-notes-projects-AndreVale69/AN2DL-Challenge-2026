# Learning ladder: report

AN2DL challenge 2026/27, team Al Dente Layers. This folder holds a second, step-by-step line of experiments (Valeriia): start from the simplest model, add one idea per step, measure it and explain it.

One short section per step: the question, what we did, what we found, what we do next. Code and full outputs are in the notebooks of this folder; the figures here are copies of what the notebooks save to `outputs/ladder/`.

## Results at a glance

| Step | Model | Offline weighted F1 | Public leaderboard | Lesson in one line |
|---|---|---|---|---|
| floor | always the largest class | 0.050 | – | weighted F1 gives almost nothing for getting one class out of ten |
| floor | random guess with the class frequencies | 0.122 | – | a real model must be far above this |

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
