# AN2DL Challenge 2026/2027 — Al Dente Layers

## Table of contents

- [Quick start](#quick-start)
- [PyTorch backends](#pytorch-backends)
  - [Manual setup](#manual-setup)
- [Useful uv commands](#useful-uv-commands)
  - [Activate the virtual environment (optional)](#activate-the-virtual-environment-optional)
  - [Jupyter notebooks](#jupyter-notebooks)
- [Kaggle CLI](#kaggle-cli)
  - [Optional: shell autocompletion](#optional-shell-autocompletion)
  - [Data and notebooks](#data-and-notebooks)

## Quick start

Clone the repository with [Git](https://git-scm.com/downloads), then run the setup script from its root. A [Kaggle account](https://www.kaggle.com/) is only required for Kaggle services.

Linux / macOS (Bash or Zsh):

```bash
./scripts/prepare-env.sh
```

Windows (PowerShell):

```powershell
.\scripts\prepare-env.ps1
```

If PowerShell blocks the script, use `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/prepare-env.ps1` for that invocation only.

The script asks before installing missing uv/Python 3.12, detects hardware, installs the appropriate locked dependencies, and runs a small PyTorch training smoke test. It offers CPU fallback if an accelerator fails. It can optionally install the global Kaggle shortcut. On Linux/macOS, open a new terminal or refresh PATH after installing uv or the shortcut; on Bash/Zsh run `export PATH="$HOME/.local/bin:$PATH"` then `export PATH="$(uv tool dir --bin):$PATH"`. No administrator access is needed for Python packages. GPU system drivers must be installed separately.

```bash
./scripts/prepare-env.sh --detect-only       # Detect without syncing project dependencies.
./scripts/prepare-env.sh --extra cpu        # Explicitly select CPU.
./scripts/prepare-env.sh --extra xpu        # Explicitly select Intel GPU.
./scripts/prepare-env.sh --extra cu126      # Explicitly select CUDA 12.6.
./scripts/prepare-env.sh --yes --skip-kaggle # Noninteractive environment setup; no shortcut.
```

The PowerShell entry point accepts the same flags. The bootstrap can still ask to install uv/Python with `--detect-only` if they are missing.

## PyTorch backends

One `uv.lock` covers all profiles with **PyTorch 2.14.1**. Only one backend is installed at a time. CPU is the default if no extra is selected; Apple Silicon uses the native CPU/MPS wheel.

| Profile | Hardware | Driver/runtime selection |
| --- | --- | --- |
| `cpu` (default) | CPU; Apple Silicon CPU/MPS | No NVIDIA/Intel GPU driver required |
| `cu126` | NVIDIA Maxwell, Pascal, Volta and supported newer pre-Blackwell GPUs | Driver reports CUDA >= 12.6; legacy GTX 1050/1050 Ti |
| `cu130` | NVIDIA Turing or newer supported architectures, including Blackwell | Driver reports CUDA >= 13.0 |
| `cu132` | NVIDIA Turing or newer supported architectures, including RTX 5090 | Driver reports CUDA >= 13.2 |
| `xpu` | Supported Intel Arc / Core Ultra graphics | Compatible Intel GPU driver; runtime smoke test |

The detector checks the NVIDIA driver's reported maximum CUDA version and GPU compute capability, **not** the version of a locally installed CUDA toolkit. It selects the newest compatible *locked* build, not the newest available online. A newer driver can still run an older compatible wheel; a new architecture may require updating the PyTorch pin and lockfile. Unknown or unsupported accelerators fall back to CPU with a warning. The CUDA wheel includes its user-space runtime; no separate toolkit is required for standard PyTorch training. The script is deliberately conservative about minor-version driver compatibility.

Supported lock platforms: Linux x86-64 and AArch64, Windows x86-64, macOS Apple Silicon (macOS 14 or later for the pinned PyTorch wheel). GPU extras are configured only for x86-64 Linux/Windows. Intel Macs and Windows ARM are not supported by this lock. AMD ROCm is not configured. Platform coverage in the lock does not guarantee that a particular driver or operating system version will work. CPU and Intel XPU training were tested on the Dell; CUDA and other platforms need runtime validation.

References: [PyTorch release and architecture matrix](https://dev-discuss.pytorch.org/t/introducing-cuda-13-2-and-deprecating-cuda-12-8-release-2-12/3337), [PyTorch CUDA builds](https://pytorch.org/get-started/previous-versions/), [NVIDIA CUDA/driver/architecture compatibility](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html), [NVIDIA GPU compute capabilities](https://developer.nvidia.com/cuda-gpus), [Intel XPU setup](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html), [uv PyTorch integration](https://docs.astral.sh/uv/guides/integration/pytorch/).

### Manual setup

If you prefer to install uv yourself, follow the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv python install 3.12
uv sync --locked                                  # Default CPU (native CPU/MPS on Apple Silicon).
uv sync --locked --extra cpu                      # Explicit CPU.
uv sync --locked --no-group cpu-default --extra cu126
uv sync --locked --no-group cpu-default --extra cu130
uv sync --locked --no-group cpu-default --extra cu132
uv sync --locked --no-group cpu-default --extra xpu
uv sync --locked --no-group cpu-default            # Base dependencies only; no PyTorch.
```

Choose **one** of the sync commands. uv supports default dependency groups, not default optional extras, so GPU profiles explicitly disable the CPU group. Do not use `--all-extras`. Selecting an extra with `--locked` does not rewrite `uv.lock`; it only changes the local environment. The automatic script handles the flags and smoke test for you.

## Useful uv commands

`uv sync` creates `.venv/` and installs project dependencies. Commit `pyproject.toml`, `uv.lock` and `.python-version`, never `.venv/`. The challenge and `knowledge/` environments are separate.

After choosing a backend, **use `uv run --locked --no-sync`** for execution; plain `uv run` or `uv sync` can replace the selected GPU build with the default CPU build. After changing dependencies, run the setup script again or explicitly sync your chosen extra.

```bash
uv add --no-sync PACKAGE                          # Add a dependency without switching backend.
uv add --no-sync "PACKAGE==VERSION"               # Require an exact version.
uv add --no-sync --dev PACKAGE                    # Add a development dependency.
uv remove --no-sync PACKAGE                       # Remove a dependency.
uv lock --upgrade-package PACKAGE                 # Update one package within its constraints.
uv lock --check                                   # Verify that the lockfile is up to date.
uv tree --locked                                  # Show the dependency tree.
uv run --locked --no-sync python --version        # Check the project's Python version.
uv run --locked --no-sync python script.py        # Run a Python script.
```

Use `uv add` / `uv remove` rather than `pip install` to keep dependency requirements and the lockfile consistent. Do not add an unconditional PyTorch or torchvision requirement; coordinate accelerator-specific dependencies and pins.

### Activate the virtual environment (optional)

For interactive work you can activate the already prepared standard Python virtual environment instead of using `uv run --locked --no-sync`.

Linux/macOS (Bash or Zsh):

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Once activated, run `python script.py` or `jupyter lab src` directly. Use `deactivate` when finished. Activation and ordinary execution do not synchronize packages or change the backend or lockfile. Do not use pip to mutate the shared environment. For automated scripts, prefer `uv run --locked --no-sync` without relying on activation.

### Jupyter notebooks

JupyterLab and its Python kernel are included in the locked environment. After setup, launch JupyterLab from the repository root:

```bash
uv run --locked --no-sync jupyter lab src
```

Select the project Python kernel when opening a notebook. To execute an existing notebook non-interactively (replace the example filename):

```bash
uv run --locked --no-sync jupyter nbconvert --to notebook --execute src/baseline.ipynb
```

The executed notebook is saved separately by default. In VS Code, select the Python interpreter in `.venv/` as the notebook kernel. Notebooks should detect available devices via `torch.cuda.is_available()`, `torch.xpu.is_available()` (if present), and `torch.backends.mps.is_available()`, otherwise CPU; do not hardcode a device.

## Kaggle CLI

Install the shortcut once from the repository root. It forwards commands to the [official Kaggle CLI](https://github.com/Kaggle/kaggle-cli) in the locked project environment.

Linux / macOS (Bash or Zsh):

```bash
uv run --locked --no-sync python scripts/kaggle-cli/install.py && export PATH="$(uv tool dir --bin):$PATH"
```

Windows (PowerShell):

```powershell
uv run --locked --no-sync python scripts/kaggle-cli/install.py
if ($LASTEXITCODE -eq 0) { $env:Path = "$(uv tool dir --bin);$env:Path" }
```

The installer configures PATH for future terminals; the second part updates the current terminal immediately. No administrator privileges are required.

```bash
kaggle-cli auth login  # Sign in via your browser.
kaggle-cli quota       # Show your accelerator quota.
kaggle-cli --help      # List available commands.
```

Use your own Kaggle account and never commit credentials. Commands work from any directory; relative paths resolve from your current directory. If you move the checkout, remove the old launcher from the directory shown by `uv tool dir --bin` and reinstall.

### Optional: shell autocompletion

From the repository root, enable Tab completion for your shell.

Bash (persistent and active immediately):

```bash
uv run --locked --no-sync python scripts/kaggle-cli/install.py --completion bash && source "$(uv tool dir --bin)/.kaggle-cli-completion.bash"
```

Zsh (requires `compinit`):

```zsh
eval "$(uv run --locked --no-sync register-python-argcomplete --shell zsh kaggle-cli)"
```

PowerShell:

```powershell
uv run --locked --no-sync register-python-argcomplete --shell powershell kaggle-cli | Out-String | Invoke-Expression
```

Press Tab after `kaggle-cli` for commands or after `-` / `--` for options. Completion does not query remote dataset names. For persistent Zsh or PowerShell completion, add the corresponding command to your shell profile, using `uv run --project /path/to/repository --locked --no-sync` instead of `uv run --locked --no-sync`.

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
