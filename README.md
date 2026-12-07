<h1 align="center">Galaxy Morphology Classification: AN2DL Challenge 2026/27</h1>

<p align="center">
  <strong>Team Al Dente Layers</strong> · Artificial Neural Networks and Deep Learning · Politecnico di Milano
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB.svg?logo=python&logoColor=white">
  <img alt="PyTorch 2.14.1" src="https://img.shields.io/badge/PyTorch-2.14.1-EE4C2C.svg?logo=pytorch&logoColor=white">
  <a href="https://github.com/AndreVale69/AN2DL-Challenge-2026/actions/workflows/environment-smoke.yml"><img alt="Environment CI" src="https://github.com/AndreVale69/AN2DL-Challenge-2026/actions/workflows/environment-smoke.yml/badge.svg"></a>
</p>

An ensemble of fine-tuned self-supervised vision backbones (DINOv2 ViTs and DINOv3 ConvNeXts) that classifies
256×256 galaxy images into ten morphology classes. Before training anything, we worked out how the training data
had been deliberately corrupted, and the cleaning and validation protocol built on that analysis accounts for most
of the score. The final ensemble reaches a **weighted F1 of 0.870 on the public Kaggle leaderboard**, up from 0.57
for our first classical baseline.

## Highlights

- **Data forensics first.** We found and documented the hidden traps in the training set: grey copies of images with
  swapped labels, a pasted "alien" overlay on 332 images, near-duplicates with conflicting labels and colour-channel
  permutations in 4,522 test images. Removing or correcting them shaped every later decision.
- **Validation that predicts the leaderboard.** A group-safe 4-fold protocol, with a fold sealed for the whole
  project, gives out-of-fold scores that track the public leaderboard with a Pearson correlation of 0.99 over
  10 submissions.
- **Ensembling different model families.** Six families (DINOv2 ViT-B/L and DINOv3 ConvNeXt-T/B/L, some on a
  log-polar view of the image) are averaged with test-time augmentation over the symmetries of the image. The mix
  scores about 0.01 higher than the best single member.
- **Reproducible delivery.** Executed notebooks rebuild both submitted CSV files byte for byte from stored member
  predictions. The environment is locked with uv across CPU, CUDA and Intel XPU backends.
- **Negative results kept.** More than 40 ideas that did not help, including pseudo-labelling, distillation, LoRA,
  focal losses and stacking, are recorded with the evidence against them.

## The challenge

SPAGHETTI-1, an imaginary telescope, sends 256×256 RGB images of galaxies in ten classes named after pasta shapes.
There are 4,328 labelled training images and 14,736 test images, with strong class imbalance (the smallest class
is 1.9 % of the training set). Submissions are scored by **weighted F1**. The rules allow general-purpose pretrained
models but forbid external data. The competition ran as a private, invitation-only Kaggle competition for the
students of the course, so its page is not publicly accessible; [CHALLENGE.md](CHALLENGE.md) keeps a copy of the
official description.

## Approach

<p align="center">
  <img src="docs/journey/img/pipeline.svg" alt="Pipeline: channel-order check, six fine-tuned members in two families, per-family averages, 35/65 weighted mix, submission CSV" width="100%">
</p>

1. **Clean the training set** down to 2,979 trusted images, then build a split that keeps near-duplicate groups
   inside one fold.
2. **Fine-tune six members** on all approved images, with several seeds for most of them:

   | Member | Backbone | Fine-tuned part | Input | Strict OOF F1 |
   |---|---|---|---|---:|
   | HP6 | DINOv2 ViT-B/14 | last 6 of 12 blocks | 224 px | 0.816 |
   | ViT-L | DINOv2 ViT-L/14 | last 12 of 24 blocks | 224 px | 0.823 |
   | LP | DINOv3 ConvNeXt-T | full network | log-polar | 0.838 |
   | B | DINOv3 ConvNeXt-B | full network | 224 px | 0.834 |
   | L | DINOv3 ConvNeXt-L | full network | 224 px | 0.841 |
   | LPL | DINOv3 ConvNeXt-L | full network | log-polar | 0.842 |

3. **Predict the test set** with test-time augmentation; for channel-permuted test images, also average over the
   detected channel orders.
4. **Average probabilities** with fixed weights: 0.35 for the ViT members, 0.65 for the ConvNeXt members.

## Results

| Submission | Recipe | Strict OOF F1 | Public LB F1 |
|---|---|---:|---:|
| `S-next-12` | 0.35·HP6 + 0.65·mean(LP, B, L, LPL) | 0.8521 | 0.8685 |
| `W6-ViTL14-D4-s42-44_ctl` | 0.35·mean(HP6, ViT-L) + 0.65·mean(LP, B, L) | 0.8535 | **0.8700** |

The full story, including the phases of the work, what we learned and everything that did not work, is in
[docs/PROJECT_JOURNEY.md](docs/PROJECT_JOURNEY.md).

### Incremental baseline

Alongside the final ensemble, a second line of experiments started from the simplest possible model and added one
idea per step, each measured under a fixed validation protocol with clean and test-like scores
([src/experiments/incremental_baseline](src/experiments/incremental_baseline/REPORT.md)):

| Step | Idea | Offline weighted F1 (clean / test-like) | Public LB F1 |
|---|---|---:|---:|
| 2 | Naive CNN from the course lab, 128 px | 0.453 / 0.386 | — |
| 4-5 | Cleaned training set, geometric and test-like augmentation | 0.667 / 0.644 | 0.6574 |
| 7 | Batch normalisation, weight decay and budget chosen by cross-validation, 200 epochs, 8-view TTA | 0.782 / 0.778 | 0.7974 |
| 9 | Frozen ImageNet ConvNeXt-T with a new linear head | 0.617 / 0.598 | — |
| 10 | The same ConvNeXt-T, fully fine-tuned, 8-view TTA | 0.810 / 0.806 | — |

Offline scores are means over several seeds; step 7's offline score is for single-view prediction and its public score
for 8-view TTA. The line shows how far a well-tuned CNN trained from scratch can go, and that general-purpose
pretraining helps only once the whole network is fine-tuned.

## Repository structure

```text
├── src/
│   ├── final/                            # delivery notebooks 00-08, executed, plus the submitted CSV files
│   ├── experiments/                      # experiment lines outside the delivery
│   │   └── incremental_baseline/         # step-by-step line: CNN from scratch, then transfer learning (L01-L10)
│   ├── 01_…-12_….ipynb                   # early exploration: data, corruption detection, baselines, custom CNNs
│   └── dell_* / hp_* / RESEARCH_LOG*.md  # research scripts and logs from each team machine
├── docs/
│   ├── PROJECT_JOURNEY.md      # plain-language account of the project
│   ├── report/                 # LaTeX report and figures
│   ├── research/               # research index and experiment registry
│   ├── reproducibility/        # artifacts, environments, checksums
│   └── academic/               # report checklist, AI and external tools, contributions
├── results/                    # metrics, histories and configurations from each machine
├── tests/                      # independent verification suites
├── scripts/                    # environment setup and Kaggle CLI launchers
└── knowledge/                  # local search tool over the course materials (separate environment)
```

## Getting started

**Requirements:** Git, and a supported platform: Linux x86-64/AArch64, Windows x86-64 or Apple Silicon macOS 14+.
The setup script installs uv and Python 3.12 if they are missing.

```bash
git clone https://github.com/AndreVale69/AN2DL-Challenge-2026.git
cd AN2DL-Challenge-2026
./scripts/prepare-env.sh          # Windows: .\scripts\prepare-env.ps1
```

The script detects your GPU, installs the matching locked PyTorch build, runs a short training step to check it, and
offers a CPU fallback if the GPU setup fails.

**Data.** The dataset is not in this repository, and the Kaggle competition that distributed it is private. To run
the notebooks you need a copy of the competition data, extracted so that `data/` contains `train.csv`,
`sample_submission.csv`, `train/` and `test/`. Course participants with access to the competition can download it
with:

```bash
kaggle-cli competitions download an2dl2627 -p data --unzip
```

**Run the notebooks:**

```bash
uv run --locked --no-sync jupyter lab src/final
```

> [!IMPORTANT]
> Always pass `--locked --no-sync` to `uv run`. A plain `uv run` may replace your GPU build of PyTorch with the CPU
> build.

Model weights, checkpoints and stored predictions are not in Git. [src/final/README.md](src/final/README.md) lists
what each notebook needs, the environment variables that point to it, and a quick smoke-test mode
(`AN2DL_SMOKE=1`).

<details>
<summary><strong>Setup options</strong></summary>

| Option | What it does |
| --- | --- |
| *(none)* | Detect hardware automatically |
| `--detect-only` | Show the selected backend without installing project packages |
| `--extra cpu` | Force CPU |
| `--extra cu126` / `cu130` / `cu132` | Force CUDA 12.6 / 13.0 / 13.2 |
| `--extra xpu` | Force Intel GPU |
| `--yes` | Approve all installation prompts |
| `--skip-kaggle` | Skip the global `kaggle-cli` shortcut |

If Windows blocks the script:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/prepare-env.ps1
```

</details>

<details>
<summary><strong>PyTorch backends</strong></summary>

All profiles share PyTorch **2.14.1** and a single `uv.lock`.

| Profile | Hardware | Required driver CUDA |
| --- | --- | --- |
| `cpu` (default) | CPU / Apple Silicon MPS | none |
| `cu126` | older NVIDIA GPUs, e.g. GTX 1050 Ti | 12.6+ |
| `cu130` | Turing and newer NVIDIA GPUs | 13.0+ |
| `cu132` | modern NVIDIA GPUs, e.g. RTX 5090 | 13.2+ |
| `xpu` | Intel Arc / Core Ultra graphics | compatible Intel driver |

Manual installation, with exactly one profile:

```bash
uv sync --locked                                   # CPU / MPS (default)
uv sync --locked --no-group cpu-default --extra cu130   # or cu126, cu132, xpu
```

GPU profiles disable the default CPU dependency group; never use `--all-extras`. CUDA and XPU profiles are
configured for x86-64 Linux and Windows only.

</details>

<details>
<summary><strong>Kaggle CLI</strong></summary>

If you accepted the shortcut during setup, `kaggle-cli` is on your PATH:

```bash
kaggle-cli auth login   # sign in
kaggle-cli quota        # check accelerator quota
```

To install it later: `uv run --locked --no-sync python scripts/kaggle-cli/install.py`
(add `--completion bash` for shell completion). Never commit Kaggle credentials.

</details>

<details>
<summary><strong>Managing dependencies</strong></summary>

Use uv, not pip. Add or remove packages with `uv add --no-sync PACKAGE` / `uv remove --no-sync PACKAGE`, then rerun
the setup script to resynchronise your backend. Commit `pyproject.toml` and `uv.lock`, never `.venv`.

</details>

## Testing

The [environment CI](https://github.com/AndreVale69/AN2DL-Challenge-2026/actions/workflows/environment-smoke.yml)
checks the setup on Ubuntu, Windows and Apple Silicon macOS. To run the checks locally:

```bash
uv run --locked --no-sync python -m unittest discover -s scripts/tests -v
uv run --locked --no-sync python scripts/tests/smoke_environment.py
```

## Team

**Al Dente Layers**

| Member | GitHub |
|---|---|
| AndreVale69 | [@AndreVale69](https://github.com/AndreVale69) |
| Valeriia | [@ValeryPotrebina](https://github.com/ValeryPotrebina) |
| Samuel Andre Brunot Mueller | — |
| Roméo Matisse Rizzon-Pallia | — |

## Acknowledgements

- The AN2DL course staff at Politecnico di Milano (AIRLab) for designing the challenge.
- [DINOv2](https://github.com/facebookresearch/dinov2) (Meta AI) and DINOv3 ConvNeXt weights via
  [timm](https://github.com/huggingface/pytorch-image-models), the pretrained backbones of the ensemble.
- AI assistants were used during development (planning, coding, debugging and review). The tools and their roles
  are listed in [docs/academic/AI_EXTERNAL_TOOLS.md](docs/academic/AI_EXTERNAL_TOOLS.md).

## License

Code released under the [MIT License](LICENSE). The competition data is not included and is subject to the
competition rules.
