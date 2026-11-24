## Overview

Welcome to the Artificial Neural Networks and Deep Learning challenge for A.Y. 2026-2027! This is your chance to put what you’ve learned to the test and compete with your classmates!

> > ## Mission: Flying SPAGHETTI
> >
> > *Milan Space Center, 14 days before the launch.*
> >
> > The Italian Space Agency has finally deployed SPAGHETTI-1 (Space Photography And Galactic High-resolution Exploration Telescope Technology Initiative), a revolutionary telescope designed to classify stars across the galaxy. Everything was going perfectly. Thousands of stellar images were streaming in, the scientists were celebrating, and the espresso machine was working overtime.
> >
> > Until something strange started happening. Unexplained visual artifacts, bizarre color distortions, and suspiciously systematic disturbances began appearing in the telescope's images. The engineers blame faulty equipment. The astronomers blame cosmic radiation. Meanwhile, someone in Mission Control has noticed an uncanny resemblance to certain classified Area 51 files.
> >
> > Coincidence? Probably.
> >
> > Or at least, that's what *they* want you to believe.
> >
> > Who's *they*, you ask? The shadow government, obviously. Keep up.
> >
> > With just 14 days left, your mission is to classify the stars, identify corrupted observations, and uncover whatever is interfering with the telescope. Trust the data. Question the noise. And keep watching the stars.

### Description

In this assignment, you will receive a collection of 256 × 256 RGB images captured by SPAGHETTI-1. The objective of this task is image classification — that is, to assign each image to one of ten possible classes.

⚠️ Please read all the instructions carefully, especially the **Rules** section.

### 📅 Dates

The challenge runs from **November 25 (00:00)** to **December 8 (23:59)**, Italian time (CET).

### How To Participate

### 📝 Registration

Registration through the Google form is now closed: only the students who registered through the form can take part in this challenge. Please note that your Kaggle nickname must match the one provided in the form.

To take part, follow these steps:

1. Apply to this competition.
2. Start designing your solution.
3. Submit your solution as a `.csv` file.

### 👥 Teams

Once you join the competition, it is **mandatory** to create or add your team in the 'Team' tab.

Please note that teams have **4 members**, except for the cases already agreed with us.

### Evaluation

For each team, the evaluation of this challenge comprises the **final leaderboard score** and the **report score**. The combined total of these scores will range from 0 to 6, and will be followed by an **oral exam**. The challenge score is the same for all the members of a team, while the oral exam is graded individually. We will give 0.5 additional points for exceptional works.

### 🥇 Leaderboard Metrics

Your models will be evaluated according to the **weighted F1-Score**. For each class,

$$
F1_c = \frac{2 \times Precision_c \times Recall_c}{Precision_c + Recall_c} = \frac{TP_c}{TP_c + \frac{1}{2}(FP_c + FN_c)}
$$

and the final score averages the ten classes, each weighted by its share of the test images:

$$
F1_{weighted} = \sum_{c=0}^{9} \frac{n_c}{N} F1_c
$$

where `n_c` is the number of test images of class `c` and `N` is the number of all test images.

To prevent overfitting, during the entire competition period your submissions will be evaluated on a specific subset of the test set. The final results evaluated on a separate test subset will be available at the end of the challenge.

### 📤 Submission File

You must submit a .csv file containing the predictions. For each ID in the test set, you must predict the class, an integer from 0 to 9. The file should contain a header and have the following format:

```csv
id,label
test_00000,3
test_00001,7
test_00002,0
etc.
```

### ✏️ Final Report

Before the end of the challenge, you are required to submit a report detailing your activities. The report should include:

- Information about team members.
- The development process of your model.
- The ideas behind your final solution.
- All necessary information to demonstrate your work.

The final report is part of your challenge grade, alongside your results from the Leaderboard.

The report must be a PDF file with a maximum length of 3 pages excluding references. It is mandatory to use the template provided here: [LaTeX Template](https://www.overleaf.com/project/6b04bff3f198011de6fb3958/share#13c2310504d6bfed83ddb0a7b03666d1d0ef3d2e20ea59b6) on Overleaf. This is to ensure a cohesive structure for all your reports. **Please note that any change to the template and any additional page after the 3 allowed will result in penalties**.

To submit your report, one member of the team must send an email to [airlab.official.polimi@gmail.com](mailto:airlab.official.polimi@gmail.com). Attach the report to this email.

In addition to the report, you must attach to the email a `zip` file containing one (or more) notebook(s) that precisely demonstrate the models described in the report. This includes the code for creating and training the models, along with the local performance results, visible in the notebook output cells. The notebooks must be fully executed, with all outputs visible. Ensure that your code is **well-commented** and **reproducible**, highlighting the roles of functions and variables, as well as the main steps.

⚠️ The deadline for sending the email is **December 8 (23:59)**.

The email must adhere to the following content. No additional text is needed. Emails that do not follow this format will not be considered:

Subject: `AN2DL2627 - Challenge`

Body:

```text
GROUP_NAME: [Your group name]

STUDENT_1_NAME: [Name Surname]
STUDENT_1_ID: [matricola]
STUDENT_1_EMAIL: [email]

STUDENT_2_NAME: [Name Surname]
STUDENT_2_ID: [matricola]
STUDENT_2_EMAIL: [email]

STUDENT_3_NAME: [Name Surname]
STUDENT_3_ID: [matricola]
STUDENT_3_EMAIL: [email]

STUDENT_4_NAME: [Name Surname]
STUDENT_4_ID: [matricola]
STUDENT_4_EMAIL: [email]

REPORT_FILENAME: [Your report filename .pdf]
ZIP_FILENAME: [Your zip filename .zip]
```

### Miscellaneous Information

### 💬 Using the Competition Forum

We ask that you avoid sending direct emails to the course team or professors for code-specific issues.
Instead, please post any questions or clarifications in the Discussion tab, so that they are available to everyone.
The forum is a space for collaboration, as this challenge is about learning how to train deep learning models, not competing against each other!

Feel free to share ideas, ask questions, and support one another.

### 📕The Logbook

If you would like to receive suggestions, strategy proposals and generally take part in the - long-running - Lomurno's Turkey Game 🦃, you can keep an eye on [this document](https://docs.google.com/document/d/1cT5GYReh-sJcn__1TwDsN3SzjSfok1MXo9M94wS7K70/edit?usp=sharing).

### 🚀 GPU Usage Recommendations

To tackle this challenge, use the frameworks we discussed during practical sessions.

[Google Colaboratory](https://colab.research.google.com/) offers free cloud GPU access with usage limits, so review their guidelines for more details.
[Kaggle](https://www.kaggle.com/) also provides access to free GPUs, albeit with some limitations.
For local GPU users, ensure that your device has the correct GPU drivers installed for your CUDA version.

Good luck, and may the best model win!

## Dataset Description

### 🔭 The SPAGHETTI-1 Archive

Welcome to Mission Control, cadet! SPAGHETTI-1 has been staring at the sky for weeks, and the scientists have sorted its best shots into **10 classes of galaxies**. Mission Control, being Italian, named them after pasta shapes:

- **0 — Spaghetti alla rinfusa**: a tangled mess; nobody knows what happened here.
- **1 — Gemelli**: two of them, getting a bit too close.
- **2 — Gnocchi**: round, smooth, reassuringly boring.
- **3 — Ravioli**: round-ish, smooth-ish, somewhere in between.
- **4 — Penne**: smooth and cigar-shaped.
- **5 — Fusilli con la sbarra**: a spiral with a bar across the middle.
- **6 — Fusilli stretti**: a tightly wound spiral.
- **7 — Riccioli**: a loose, relaxed spiral.
- **8 — Linguine**: thin and flat, seen from the side.
- **9 — Lasagna**: flat, seen from the side, with a bump in the middle.

---

### 📂 Files

All images are RGB PNG files of **256 × 256 pixels**.

| File | Description |
|---|---|
| `train/` | 4,328 training images, `train_00000.png` to `train_04327.png` |
| `test/` | 14,736 test images, `test_00000.png` to `test_14735.png` (no labels provided) |
| `train.csv` | the class of each training image: columns `id` (file name without extension) and `label` (0 to 9) |
| `sample_submission.csv` | a valid submission, with every test `id` |

One clean example of each class:

![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F23681321%2F2e96bdee6b65ebb6219df86f5a52e690%2Fdata_examples.png?generation=1795473121152502&alt=media)

The classes are not balanced: some pasta shapes are much rarer than others.

---

### 🛰️ Data Loading

```python
import pandas as pd
import numpy as np
from PIL import Image

train = pd.read_csv('train.csv')
image = np.array(Image.open(f"train/{train.loc[0, 'id']}.png"))   # (256, 256, 3), values 0-255
label = train.loc[0, 'label']
```

---

### 🚨 A Word from Mission Control

SPAGHETTI-1 has had a rough couple of weeks. Do not assume that the training archive and the new observations look alike, or that every entry in the archive can be trusted.

---

### 🗺️ Validation

No validation split is provided. Plot your own course through the training data.
