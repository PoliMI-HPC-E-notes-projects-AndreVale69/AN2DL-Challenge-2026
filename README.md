# AN2DL Challenge 2026/2027 — Al Dente Layers

## Prerequisites

- [Git](https://git-scm.com/downloads) to clone the repository.
- [Kaggle account](https://www.kaggle.com/) for downloads and remote execution.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) to manage Python and dependencies.

### Install uv

Linux / macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Alternatively, on macOS: `brew install uv`.

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Alternatively: `winget install --id=astral-sh.uv -e`.

Run `uv --version` to verify installation. If `uv` is not found, follow the installer's shell setup instructions. See the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/) for other methods.

### Setup

From the repository root (all platforms):

```bash
uv python install 3.12  # Install the project Python version.
uv sync --locked        # Create .venv and install locked dependencies.
```

No manual environment activation is needed. The challenge and `knowledge/` environments are separate.

## Useful uv commands

`uv sync` automatically creates `.venv/` and installs project dependencies. Commit `pyproject.toml`, `uv.lock` and `.python-version`, but never `.venv/` (already ignored by Git).

Run these commands from the repository root. Package names and versions below are examples.

```bash
uv add numpy                       # Add a package.
uv add "numpy==2.2.6"              # Require an exact version.
uv add "numpy>=2.2,<3"             # Specify a version range.
uv remove numpy                    # Remove a dependency.
uv lock --upgrade-package numpy    # Update one package within its constraints.
uv lock --upgrade                  # Update all packages within their constraints.
uv sync --locked                   # Install the locked versions without changing uv.lock.
uv lock --check                    # Verify that the lockfile is up to date.
uv tree                            # Show the dependency tree.
uv run --locked python --version   # Check the project's Python version.
uv run --locked python script.py   # Run a Python script in the project environment.
```

Use `uv add` / `uv remove` rather than `pip install` to keep dependency requirements and the lockfile consistent. After intentional dependency changes, commit both `pyproject.toml` and `uv.lock`.

### Jupyter notebooks

JupyterLab and its Python kernel are included in the locked environment. After `uv sync --locked`, launch JupyterLab from the repository root:

```bash
uv run --locked jupyter lab src     # Open the notebook directory in JupyterLab.
```

Select the project Python kernel when opening a notebook. To execute an existing notebook non-interactively (replace the example filename):

```bash
uv run --locked jupyter nbconvert --to notebook --execute src/baseline.ipynb
```

The executed notebook is saved separately by default. In VS Code, select the Python interpreter in `.venv/` as the notebook kernel.

## Kaggle CLI

Install the shortcut once from the repository root. It forwards commands to the [official Kaggle CLI](https://github.com/Kaggle/kaggle-cli) in the locked project environment.

Linux / macOS (Bash or Zsh):

```bash
uv run --locked python scripts/kaggle-cli/install.py && export PATH="$(uv tool dir --bin):$PATH"
```

Windows (PowerShell):

```powershell
uv run --locked python scripts/kaggle-cli/install.py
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
uv run --locked python scripts/kaggle-cli/install.py --completion bash && source "$(uv tool dir --bin)/.kaggle-cli-completion.bash"
```

Zsh (requires `compinit`):

```zsh
eval "$(uv run --locked register-python-argcomplete --shell zsh kaggle-cli)"
```

PowerShell:

```powershell
uv run --locked register-python-argcomplete --shell powershell kaggle-cli | Out-String | Invoke-Expression
```

Press Tab after `kaggle-cli` for commands or after `-` / `--` for options. Completion does not query remote dataset names. For persistent Zsh or PowerShell completion, add the corresponding command to your shell profile, using `uv run --project /path/to/repository --locked` instead of `uv run --locked`.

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
