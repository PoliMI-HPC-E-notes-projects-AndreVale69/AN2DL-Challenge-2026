# The measuring protocol of the learning ladder

Frozen on 27/11/2026 by `L03_honest_measuring.ipynb` (step 3). From step 4 on, every experiment is measured with what is in this folder, and nothing here changes any more: a better idea for the validation images would make every later number incomparable with every earlier one.

## Files

| File | Rows | What it holds |
|---|---|---|
| `split.csv` | 4,328 | every training image: `id`, `label`, `kind` and `group` (step 1), `fold` (0 to 4), `side` (`validation` is fold 0, `training` the rest), `scored` |
| `alterations.csv` | 1,794 | the three test-like copies of each of the 598 scored images: `id`, `copy`, `test_id` (the test image that lent its look), `tone` and `blur` (the signs of that test image), `gain`, `gamma`, `sigma`, `noise_seed`, `channels` |
| `leaderboard.csv` | one per upload | the public leaderboard scores we were told: `experiment`, `seed`, `file`, `public_score`, `date` |

## Rules

1. **Images.** Train on the `training` side, or on a part of it. Never on an image of the `validation` side: its bright copies and aliens are not scored, and they are not training images either.
2. **Clean score.** Weighted F1 on the 598 images marked `scored`, as they are.
3. **Test-like score.** Weighted F1 on the 1,794 copies described by `alterations.csv`. A copy is made from the full-size image (256 px), before any resizing: tone `y = 255 · gain · (x / 255)^gamma`, then, if `sigma > 0`, a Gaussian blur of `sigma` followed by noise of sigma 3 drawn with `noise_seed`, then the channels stored in the order `channels`.
4. **Metric.** Weighted F1, the competition metric.
5. **Seeds.** 42, 43, 44 for the initial weights and the batch order; report mean ± standard deviation of the three runs.
6. **Early stopping**, where a recipe uses it, watches the clean score only. The test-like score never steers training or the choice of an epoch.
7. **Comparing two experiments.** On the same pictures, with a paired bootstrap over pictures (a picture is drawn together with its three copies). A difference counts when its 95 % interval does not contain zero and it is larger than the spread of the seeds.
8. **The leaderboard** is asked rarely; its answers go to `leaderboard.csv`.

## Checksums

A notebook that uses the protocol asserts these three values before it scores anything. The table checksums are the first 16 hexadecimal digits of the SHA-256 of the table as pandas reads it and writes it back with `\n` line ends (Git on Windows may rewrite line ends, so the bytes of the file are not hashed). The image checksum is taken over the bytes of all 1,794 full-size copies, in the order of `alterations.csv`.

| What | Checksum |
|---|---|
| `split.csv` | `823043b145a172ea` |
| `alterations.csv` | `6aa6137d036004c8` |
| altered validation images | `ca751106a64799e8` |

## The code a notebook needs

`checksum_table`, `tone`, `blur`, `noise_field`, `reorder`, `to_uint8`, `alter`, `weighted_f1`, `bootstrap`, `interval` and `compare` are defined in `L03_honest_measuring.ipynb` (parts B, C3 and D) and are copied unchanged into later notebooks, so that each notebook runs on its own.

## What the test-like copies are, and what they are not

Each copy borrows the look of one randomly drawn test image: its background level and white point (if they are outside the range of normal training images), its sharpness (if its noise is below that range) and, with the share measured in the test set, a shuffled channel order. Test images were only measured; none was labelled.

Not imitated: a change of saturation, a raised contrast, a gain above 1 (it is imitated by a gamma curve), and any alteration mild enough to leave an image inside the normal range. Step 3 measured that the first two cost the baseline network less than 0.02.
