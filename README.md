# AN2DL Challenge 2026/27 — Al Dente Layers

Private team repository for the Politecnico di Milano Artificial Neural Networks and Deep Learning challenge: classify 256×256 RGB galaxy morphology images into ten classes using weighted F1. Official dataset: 4,328 labelled training and 14,736 test images. Our conservative v1 selection contains 2,985 clean images; development uses 2,382 in folds 1–4, original duplicate groups retained.

## Research snapshot — 25 November 2026

| Model | Complete development OOF F1 | Actual public Kaggle F1 |
|---|---:|---:|
| Classical HGB | — | 0.5741 |
| Original CNN ensemble | — | 0.6661 |
| EfficientNetV2-S (Dell) | 0.718537 | 0.7074 |
| Shared C4 CNN (X58) | 0.736651 | — |
| Two-block DINOv2 (HP) | 0.785618 | 0.7846 |
| HP70/Dell30 | 0.796385 | 0.7933 |
| HP60/X58 20/Dell20 | 0.802023 | — |
| HP50/X58 50 | 0.804026 | — |

Public scores verified from the authorized team submissions list. OOF estimates are exploratory and not competition scores. Historical HGB/CNN validation used a different fold-0 protocol. Fold 0 remains locked during current development; the approved final fits include it, without scoring it.

## Navigate

- [Research index and registry](docs/research/INDEX.md): chronology, all model families, negative results and current status.
- [Artifact restoration](docs/reproducibility/ARTIFACTS.md) and [environment inventory](docs/reproducibility/ENVIRONMENTS.md): pinned source hashes, checkpoint references, off-Git storage and backend profiles.
- [Verification suites](tests/independent_review/README.md): original 26 tests and 14 Wave5 checks; restore private golden fixtures.
- [Academic checklist](docs/academic/REPORT_CHECKLIST.md): report, oral study, contributions and AI-use inventory.
- [Official challenge](CHALLENGE.md), [agent instructions](AGENTS.md), [course reference](knowledge/README.md).
- `src/`: original notebooks, historical research modules and validated submission adapters, retained at their original paths. `docs/`: consolidated documentation. `tests/`: verification. `data/`, `outputs/`, `tmp/` and local environments are ignored.

This branch preserves source rather than rewriting training loops or moving pinned files. Restore private authorized artifacts and exact configs before reproducing runs; no raw competition data, predictions, checkpoints or credentials are distributed through Git. Use the setup below and the model-specific reproduction entry points in the artifact guide. The vision dependency lock and self-contained final training notebooks remain open reproducibility tasks. HP Wave4 and X58 independent seed43 are ongoing and their incomplete results are excluded.

<h1>AN2DL Challenge 2026/2027 — Al Dente Layers</h1>

## Research results — X58

[Browse the experiment outputs](results/x58/README.md) — metrics, histories, configurations and aggregate analyses. [Research log](src/RESEARCH_LOG_X58.md).

## Research results — HP

[Browse the experiment outputs](results/hp/README.md) — metrics, histories, configurations and aggregate analyses. [Research log](src/RESEARCH_LOG_HP.md).

## Research results — DELL

[Browse the experiment outputs](results/dell/README.md) — metrics, histories, configurations and aggregate analyses. [Research log](src/RESEARCH_LOG_DELL.md).


<h2>Contents</h2>

- [Quick start](#quick-start)
- [Run notebooks and Python](#run-notebooks-and-python)
  - [Option A — Use uv (no activation needed)](#option-a--use-uv-no-activation-needed)
  - [Option B — Activate the environment](#option-b--activate-the-environment)
- [Kaggle CLI](#kaggle-cli)
  - [Data and notebooks](#data-and-notebooks)
- [PyTorch backends](#pytorch-backends)
- [Manage dependencies](#manage-dependencies)
- [Tests](#tests)

## Quick start

**1.** Clone the repository using [Git](https://git-scm.com/downloads).

**2.** Open a terminal in the repository folder and run the setup script:

| Linux / macOS | Windows (PowerShell) |
| --- | --- |
| `./scripts/prepare-env.sh` | `.\scripts\prepare-env.ps1` |

**3.** Follow the numbered choices shown in the terminal.

The script handles everything:

- Installs uv and Python 3.12 if missing (with your permission).
- Detects your GPU and installs the compatible PyTorch version.
- Creates `.venv` with all locked dependencies and tests a training step.
- Offers CPU fallback if GPU setup fails.
- Optionally installs the global `kaggle-cli` shortcut and configures PATH.

**4.** Start JupyterLab:

```bash
uv run --locked --no-sync jupyter lab src
```

That's it! No administrator access is needed for Python packages.

> **Tip:** If a newly installed command is not found, reopen your terminal. GPU system drivers must be installed separately.

<details>
<summary>Setup options and troubleshooting</summary>

If Windows blocks the script, run it with a temporary execution-policy override:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/prepare-env.ps1
```

The setup script accepts these options on every platform:

| Option | What it does |
| --- | --- |
| No option | Detect hardware automatically |
| `--detect-only` | Show the selected backend without installing project packages |
| `--extra cpu` | Force CPU |
| `--extra cu126` | Force CUDA 12.6 |
| `--extra cu130` | Force CUDA 13.0 |
| `--extra cu132` | Force CUDA 13.2 |
| `--extra xpu` | Force Intel GPU |
| `--yes` | Approve all installation prompts automatically |
| `--skip-kaggle` | Skip the global Kaggle shortcut |

For example, to force CPU on Linux/macOS:

```bash
./scripts/prepare-env.sh --extra cpu
```

The Windows entry point accepts the same options. Even with `--detect-only`, the bootstrap may ask to install missing uv/Python.

</details>

## Run notebooks and Python

Choose either approach after setup.

### Option A — Use uv (no activation needed)

```bash
uv run --locked --no-sync jupyter lab src
uv run --locked --no-sync python script.py
```

### Option B — Activate the environment

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Then, on any platform:

```bash
jupyter lab src
python script.py
deactivate
```

In VS Code, select the Python interpreter inside `.venv` as the notebook kernel.

> **Important:** Always use `--locked --no-sync` when running the root project through uv. Plain `uv run` may silently replace your GPU build with CPU. Running Python directly in the activated environment is also safe.

<details>
<summary>Execute a notebook without opening JupyterLab</summary>

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute src/baseline.ipynb
```

Replace the example filename with your notebook. The executed notebook is saved separately.

</details>

## Kaggle CLI

If you selected the Kaggle shortcut during setup, it is already installed and PATH is configured automatically.

```bash
kaggle-cli auth login  # Sign in to your Kaggle account.
kaggle-cli quota       # Check your accelerator quota.
kaggle-cli --help      # List available commands.
```

You can use it from any directory. Relative file paths are resolved from your current directory. Never commit Kaggle credentials.

<details>
<summary>Install the shortcut later or enable shell completion</summary>

If you skipped it during setup:

```bash
uv run --locked --no-sync python scripts/kaggle-cli/install.py
```

The installer configures PATH for future terminals; reopen your terminal if the command is not immediately available. If you move the checkout, remove the old launcher from the directory reported by `uv tool dir --bin` and reinstall.

Bash (persistent completion):

```bash
uv run --locked --no-sync python scripts/kaggle-cli/install.py --completion bash
```

Zsh (requires `compinit`):

```zsh
eval "$(uv run --locked --no-sync register-python-argcomplete --shell zsh kaggle-cli)"
```

PowerShell:

```powershell
uv run --locked --no-sync register-python-argcomplete --shell powershell kaggle-cli | Out-String | Invoke-Expression
```

Press Tab after `kaggle-cli` for commands or after `--` for options. Completion does not query remote datasets. For persistent Zsh/PowerShell completion, place the registration command in your shell profile and add `--project /path/to/repository` to the uv invocation.

</details>

### Data and notebooks

Join the competition and accept its rules on Kaggle before downloading. Replace `COMPETITION` with its URL slug.

```bash
kaggle-cli competitions files COMPETITION                         # List competition files.
kaggle-cli competitions download COMPETITION -p data/raw --unzip   # Download and extract data.
kaggle-cli datasets download OWNER/DATASET -p data/raw --unzip      # Download a Kaggle dataset (if permitted).
```

For remote notebooks, prepare a folder containing your notebook and `kernel-metadata.json` (keep it private and follow the competition rules).

```bash
kaggle-cli kernels init -p NOTEBOOK_DIR                  # Create metadata template.
kaggle-cli kernels push -p NOTEBOOK_DIR                  # Upload and run the notebook.
kaggle-cli kernels status OWNER/NOTEBOOK                 # Check run status.
kaggle-cli kernels logs OWNER/NOTEBOOK --follow          # Follow execution logs.
kaggle-cli kernels output OWNER/NOTEBOOK -p outputs/run  # Download results.
```

Add `--accelerator NvidiaTeslaT4` to `kernels push` to request a GPU, subject to availability.

### Challenge notebooks

Extract the competition data to `data/` (`train/`, `test/`, `train.csv`, `sample_submission.csv`) and run the notebooks in `src/` in order: each writes cached results to `outputs/` (ignored by Git) for the next. `01` fixes the validation split, `02`–`03` analyse and detect corrupted training images, `04`–`07` cover preprocessing, features and baselines, `08` trains the CNN longer and writes a candidate submission. Experiments and measured results are summarised in [src/RESEARCH_LOG.md](src/RESEARCH_LOG.md).

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute src/01_dataset_reading.ipynb --output-dir outputs/executed
```

To review corruption candidates (development training images only), run the local review tool after notebook 03 and open <http://127.0.0.1:8765>:

```bash
uv run --locked --no-sync python src/review_app.py --reviewer YOUR_INITIALS
```

Decisions are appended to `outputs/review/annotations_v1.csv`. The dataset itself is never modified.

## PyTorch backends

All profiles share PyTorch **2.14.1** and a single `uv.lock`. Normally, the setup script chooses the correct profile for you.

| Profile | Hardware | Required driver CUDA |
| --- | --- | --- |
| `cpu` (default) | CPU / Apple Silicon MPS | None |
| `cu126` | Older NVIDIA GPUs, e.g. GTX 1050 Ti | 12.6+ |
| `cu130` | Supported Turing and newer NVIDIA GPUs | 13.0+ |
| `cu132` | Supported modern NVIDIA GPUs, e.g. RTX 5090 | 13.2+ |
| `xpu` | Supported Intel Arc / Core Ultra graphics | Compatible Intel GPU driver |

Supported platforms: Linux x86-64 and AArch64, Windows x86-64, and Apple Silicon macOS 14+. CUDA and XPU extras are configured for x86-64 Linux/Windows only. Intel Macs, Windows ARM and AMD ROCm are not configured.

<details>
<summary>Manual installation and compatibility details</summary>

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12, then choose **one** profile:

```bash
uv python install 3.12
uv sync --locked                                  # Default CPU / MPS.
uv sync --locked --extra cpu                      # Explicit CPU.
uv sync --locked --no-group cpu-default --extra cu126
uv sync --locked --no-group cpu-default --extra cu130
uv sync --locked --no-group cpu-default --extra cu132
uv sync --locked --no-group cpu-default --extra xpu
uv sync --locked --no-group cpu-default            # Base packages, without PyTorch.
```

GPU profiles disable the default CPU dependency group. Do not use `--all-extras`. A locked sync changes only the local environment, not `uv.lock`.

The detector uses the GPU compute capability and the driver's maximum supported CUDA version, not a locally installed toolkit. It chooses the newest compatible **locked** wheel; a newer driver may run older wheels. Unknown architectures may require a future PyTorch upgrade. No separate CUDA toolkit is needed for standard training.

Keep notebook device selection portable: check CUDA, XPU (if present), MPS and CPU at runtime instead of hardcoding an accelerator.

References: [PyTorch releases](https://pytorch.org/get-started/previous-versions/), [PyTorch architecture matrix](https://dev-discuss.pytorch.org/t/introducing-cuda-13-2-and-deprecating-cuda-12-8-release-2-12/3337), [NVIDIA compatibility](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html), [GPU compute capabilities](https://developer.nvidia.com/cuda-gpus), [Intel XPU](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html), [uv integration](https://docs.astral.sh/uv/guides/integration/pytorch/).

</details>

## Manage dependencies

Use uv, not pip, to keep the project reproducible.

| Command | Purpose |
| --- | --- |
| `uv add --no-sync PACKAGE` | Add a package |
| `uv add --no-sync "PACKAGE==VERSION"` | Pin an exact version |
| `uv add --no-sync --dev PACKAGE` | Add a development tool |
| `uv remove --no-sync PACKAGE` | Remove a package |
| `uv lock --upgrade-package PACKAGE` | Upgrade one dependency |
| `uv lock --check` | Check the lockfile |
| `uv tree --locked` | Inspect dependencies |

After adding or removing packages, rerun the setup script to synchronize your chosen backend. Commit `pyproject.toml` and `uv.lock`, never `.venv`. Coordinate PyTorch/torchvision changes across all profiles.

The course RAG environment is separate: see [knowledge/README.md](knowledge/README.md).

## Tests

[Environment CI](https://github.com/AndreVale69/AN2DL-Challenge-2026/actions/workflows/environment-smoke.yml) checks Ubuntu, Windows and Apple Silicon macOS. Local CPU and Intel XPU training passed on the Dell; NVIDIA GPU training and Windows XPU still require physical hardware validation.

```bash
uv run --locked --no-sync python -m unittest discover -s scripts/tests -v
uv run --locked --no-sync python scripts/tests/smoke_environment.py
```
