<h1 align="center">Galaxy Morphology Classification: AN2DL Challenge 2026/27</h1>

<p align="center">
  <strong>Team Al Dente Layers</strong> · Artificial Neural Networks and Deep Learning · Politecnico di Milano
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB.svg?logo=python&logoColor=white">
  <img alt="PyTorch 2.14.1" src="https://img.shields.io/badge/PyTorch-2.14.1-EE4C2C.svg?logo=pytorch&logoColor=white">
  <a href="https://github.com/PoliMI-HPC-E-notes-projects-AndreVale69/AN2DL-Challenge-2026/actions/workflows/environment-smoke.yml"><img alt="Environment CI" src="https://github.com/PoliMI-HPC-E-notes-projects-AndreVale69/AN2DL-Challenge-2026/actions/workflows/environment-smoke.yml/badge.svg"></a>
</p>

|           |                                                                                                                                                                                                                                                        |
|-----------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Task**  | Classify 256×256 galaxy images into 10 morphology classes, scored by weighted F1                                                                                                                                                                       |
| **Model** | An ensemble of 5 fine-tuned pretrained vision models: 2 DINOv2 Vision Transformers and 3 DINOv3 ConvNeXts. Each model's class probabilities are averaged over rotated and mirrored copies of the image, then the two families are combined 35 % / 65 % |
| **Score** | **54th of 176 teams** with **0.8758** weighted F1 on the final Kaggle leaderboard (best public score: 0.8700)                                                                                                                                                                                |

## Trained models on Hugging Face

Both submitted ensembles have a Hugging Face model repository with trained weights, a model card and a
self-contained inference script. Open the model card for setup and inference instructions. If prompted, sign in
with a Hugging Face account that has access to the repository.

- **S-next-12**, our highest-scoring submission on the final leaderboard (0.8758 weighted F1). [Hugging Face model](https://huggingface.co/AndreVale69/aldente-galaxy-logpolar)
- **W6-ViTL14**, our highest-scoring submission on the public leaderboard (0.8700 weighted F1). [Hugging Face model](https://huggingface.co/AndreVale69/aldente-galaxy-vitl)

## The challenge

SPAGHETTI-1, an imaginary telescope, sends 256×256 RGB images of galaxies in ten classes named after pasta shapes
(from *Spaghetti*, a disturbed galaxy, to *Lasagna*, an edge-on galaxy with a bulge). There are 4,328 labelled
training images and 14,736 test images, and the classes are imbalanced: the smallest is 1.9 % of the training set.
General-purpose pretrained models are allowed; external data is not. [CHALLENGE.md](CHALLENGE.md) has the full
official description.

## The model

This section describes `W6-ViTL14-D4-s42-44_ctl`, our highest-scoring submission on the public leaderboard (0.8700).
`S-next-12`, which earned our final leaderboard score of 0.8758, drops the ViT-L/14 and adds a ConvNeXt-L on the
log-polar view.

<p align="center">
  <img src="docs/journey/img/pipeline_w6.svg" alt="W6-ViTL14 pipeline: channel-order check, five fine-tuned members in two families, per-family averages, 35/65 weighted mix, submission CSV" width="100%">
</p>

Five pretrained backbones are fine-tuned on the cleaned training set, most of them with several random seeds:

| Family             | Backbone          | What is fine-tuned   | Input           | Validation F1 |
|--------------------|-------------------|----------------------|-----------------|---------------|
| Vision Transformer | [DINOv2 ViT-B/14](https://huggingface.co/facebook/dinov2-base) | last 6 of 12 blocks  | 224 px          | 0.816         |
| Vision Transformer | [DINOv2 ViT-L/14](https://huggingface.co/facebook/dinov2-large) | last 12 of 24 blocks | 224 px          | 0.823         |
| ConvNeXt           | [DINOv3 ConvNeXt-T](https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m) | whole network        | log-polar view¹ | 0.838         |
| ConvNeXt           | [DINOv3 ConvNeXt-B](https://huggingface.co/timm/convnext_base.dinov3_lvd1689m) | whole network        | 224 px          | 0.834         |
| ConvNeXt           | [DINOv3 ConvNeXt-L](https://huggingface.co/timm/convnext_large.dinov3_lvd1689m) | whole network        | 224 px          | 0.841         |

At test time each model predicts on the rotated and mirrored copies of every image, and the predictions are averaged.
Some test images have their colour channels swapped; for those, a detector finds the likely channel orders and the
predictions are averaged over them too. Finally, the two families are averaged separately and mixed with weights
0.35 (Vision Transformers) and 0.65 (ConvNeXts).

**Vision Transformers.** The first half of each pretrained network stays frozen; the second half and a new head on
the CLS token are trained.

<p align="center">
  <img src="docs/journey/img/members_vit.svg" alt="DINOv2 ViT-B/14 and ViT-L/14: patch embedding and first half of the blocks frozen, second half fine-tuned, frozen final LayerNorm, new head on the CLS token" width="100%">
</p>

**ConvNeXts.** The whole pretrained network is trained, with smaller learning rates for the early stages, and a new
two-layer head replaces the classifier.

<p align="center">
  <img src="docs/journey/img/members_convnext.svg" alt="DINOv3 ConvNeXt-T (log-polar), ConvNeXt-B and ConvNeXt-L: all stages fine-tuned with layer-wise learning rates, global pooling, new MLP head" width="100%">
</p>

**Putting it together.** The W6 ensemble combines 21 trained networks. Each predicts several rotated and mirrored copies of
the test image, and the probabilities are averaged per member, per family, and finally mixed 35 / 65.

<p align="center">
  <img src="docs/journey/img/members_assembly.svg" alt="21 trained networks, each predicting 4 or 8 test-time views, averaged per member, per family and mixed 0.35 / 0.65" width="100%">
</p>

**A worked example.** What each piece does to one image, from the raw input to the predicted class. The galaxy is a
drawing (the competition images cannot be redistributed) and the probabilities are illustrative.

<p align="center">
  <img src="docs/journey/img/worked_example.svg" alt="Worked example: a galaxy image is checked, resized and copied in 8 orientations; Vision Transformers cut it into patches, ConvNeXts build feature maps; each head outputs 10 class probabilities, mixed 0.35 / 0.65 into the prediction" width="100%">
</p>

¹ The image resampled in polar coordinates around its centre, so that a rotation of the galaxy becomes a sideways
shift.

The backbone names link to the original pretrained models on Hugging Face. The ConvNeXt weights are the linked `timm`
releases; the DINOv2 checkpoints were loaded from Meta's [DINOv2 repository](https://github.com/facebookresearch/dinov2)
through `torch.hub`, and the links point to Meta's official Hugging Face release of the same models. *Validation F1*
is the out-of-fold weighted F1 of our cross-validation protocol (see the glossary below).

## Results

| Model                                                                                                   | Public leaderboard F1 |
|---------------------------------------------------------------------------------------------------------|-----------------------|
| First baseline: hand-crafted features + gradient boosting                                               | 0.574                 |
| CNN trained from scratch, tuned step by step ([report](src/experiments/incremental_baseline/REPORT.md)) | 0.797                 |
| **W6 ensemble**                                                                                      | **0.870**             |

### The two submitted models

Al Dente Layers finished **54th of 176 teams** with **0.8758 weighted F1** from S-next-12. [Final Kaggle leaderboard](https://www.kaggle.com/competitions/an2dl2627/leaderboard)

The competition allowed two final submissions. Both are ensembles of five fine-tuned members; they differ only in
which members they use.

| Submission | Members | Validation F1 (OOF) | Public leaderboard F1 | Final leaderboard F1 | Hugging Face model |
|---|---|---:|---:|---:|---|
| `W6-ViTL14-D4-s42-44_ctl` | 0.35 · mean(ViT-B, ViT-L) + 0.65 · mean(ConvNeXt-T log-polar, ConvNeXt-B, ConvNeXt-L) | 0.8535 | **0.8700** | 0.8744 | [aldente-galaxy-vitl](https://huggingface.co/AndreVale69/aldente-galaxy-vitl) |
| **`S-next-12`** | 0.35 · ViT-B + 0.65 · mean(ConvNeXt-T log-polar, ConvNeXt-B, ConvNeXt-L, ConvNeXt-L log-polar) | 0.8521 | 0.8685 | **0.8758** | [aldente-galaxy-logpolar](https://huggingface.co/AndreVale69/aldente-galaxy-logpolar) |

<p align="center">
  <img src="docs/journey/img/pipeline_w6.svg" alt="Submission 1, W6-ViTL14: ViT-B and ViT-L averaged, ConvNeXt-T log-polar, ConvNeXt-B and ConvNeXt-L averaged, mixed 0.35 / 0.65; public F1 0.8700" width="100%">
</p>

<p align="center">
  <img src="docs/journey/img/pipeline_snext12.svg" alt="Submission 2, S-next-12: ViT-B alone, four ConvNeXts averaged (T log-polar, B, L, L log-polar), mixed 0.35 / 0.65; public F1 0.8685" width="100%">
</p>

The full story, including more than 40 ideas that did not help, is in [docs/PROJECT_JOURNEY.md](docs/PROJECT_JOURNEY.md).

<details>
<summary><strong>Glossary</strong></summary>

- **Ensemble:** several models whose predicted class probabilities are averaged.
- **Fine-tuning:** continuing to train a model that was pretrained on a large generic image collection, here on our
  galaxy images.
- **DINOv2 / DINOv3:** self-supervised pretrained models from Meta AI; we use their Vision Transformer (ViT) and
  ConvNeXt (a modern convolutional network) versions.
- **Test-time augmentation (TTA):** predicting on rotated and mirrored copies of an image and averaging the results.
- **Out-of-fold validation:** the training set is split into 4 parts; each model is evaluated on the part it was not
  trained on, so every training image gets an honest prediction.

</details>

<details>
<summary><strong>Where the data comes from</strong></summary>

The course staff never named the source, but the images appear to come from the public
[Galaxy10 DECaLS](https://github.com/henrysky/Galaxy10) dataset: its ten classes match the pasta classes one to one,
in the same order, and its images are also 256×256 colour cut-outs. This is our inference, not a confirmed fact: to
respect the ban on external data we never downloaded Galaxy10 or compared it with the competition images.

</details>

## Repository structure

```text
├── src/
│   ├── final/                            # delivery notebooks 00-08, executed, plus the submitted CSV files
│   └── experiments/                      # everything outside the delivery
│       ├── exploration/                  # early notebooks 01-12: data, corruption detection, baselines, custom CNNs
│       └── incremental_baseline/         # step-by-step line: CNN from scratch, then transfer learning (L01-L10)
├── docs/
│   ├── PROJECT_JOURNEY.md      # plain-language account of the project
│   ├── report/                 # first LaTeX draft of the report and its figures (the final report is kept on Overleaf)
│   ├── research/               # research index and experiment registry
│   ├── reproducibility/        # artifacts, environments, checksums
│   └── academic/               # report checklist, AI and external tools, contributions
├── research_archive/           # research history: per-machine code and logs (dell/, hp/, x58/, shared/), snapshots
├── results/                    # recorded metrics, training histories and experiment configurations
├── tests/                      # independent verification suites
└── scripts/                    # environment setup, Kaggle CLI launchers, delivery ZIP builder (make-delivery-zip.sh)
```

## Getting started

**Requirements:** Git, and a supported platform: Linux x86-64/AArch64, Windows x86-64 or Apple Silicon macOS 14+.
The setup script installs uv and Python 3.12 if they are missing.

```bash
git clone https://github.com/PoliMI-HPC-E-notes-projects-AndreVale69/AN2DL-Challenge-2026.git
cd AN2DL-Challenge-2026
./scripts/prepare-env.sh          # Windows: .\scripts\prepare-env.ps1
```

The script detects your GPU, installs the matching locked PyTorch build, runs a short training step to check it, and
offers a CPU fallback if the GPU setup fails.

**Data.** The dataset is not publicly available: it belongs to the AN2DL course staff and was distributed only through a
private Kaggle competition, so we cannot share it. Course participants with access to the competition can download
it and extract it so that `data/` contains `train.csv`, `sample_submission.csv`, `train/` and `test/`:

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

For inference with the released weights, see [Trained models on Hugging Face](#trained-models-on-hugging-face).
The [notebook README](src/final/README.md) lists the artifacts and environment variables for reproducing the
experiments, plus a quick smoke-test mode (`AN2DL_SMOKE=1`).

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

The [environment CI](https://github.com/PoliMI-HPC-E-notes-projects-AndreVale69/AN2DL-Challenge-2026/actions/workflows/environment-smoke.yml)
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

Code released under the [MIT License](LICENSE). The competition dataset is private: it is not included in this
repository, is not covered by this licence and remains subject to the competition rules. The trained weights on
Hugging Face have their own licences, set by the pretrained backbones: DINOv3 License for the ConvNeXt members,
Apache-2.0 for the DINOv2 members (see each model card).
