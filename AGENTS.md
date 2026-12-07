# AN2DL Challenge 2026 — agent instructions

## Project and status

This is the Artificial Neural Networks and Deep Learning (AN2DL) course project at Politecnico di Milano, A.Y. 2026/2027, developed by **Al Dente Layers**. This year's course has one coding challenge. The official challenge overview has been released and is recorded in the root `CHALLENGE.md`, including the task, evaluation metric, submission format, and final report requirements. The separate Kaggle Data and Rules tabs are not yet included in that document.

Read [CHALLENGE.md](CHALLENGE.md) before working on the challenge. It preserves the official Kaggle Overview text; consult the [competition page](https://www.kaggle.com/competitions/an2dl2627) for the Data and Rules tabs and any updates. Do not invent requirements, labels, dataset structure, architecture, or competition constraints. The deliverables include a predictions CSV, a PDF report, and a ZIP archive of fully executed, well-commented, reproducible Jupyter notebooks, as specified in `CHALLENGE.md`.

The course introduction explicitly cautions that using an LLM to solve the challenge can undermine learning and evaluation. All team members are expected to understand the whole solution and report for the oral interview (course introduction, slides 17–18). Assist the team with explanation, implementation, debugging, experimental design and review within the applicable academic-integrity and challenge rules. Do not conceal AI assistance or fabricate results. Every important design decision must be explainable by all team members.

## Repository layout

- `README.md`: setup, accelerator profiles and notebook/Kaggle workflow.
- `CHALLENGE.md`: official challenge overview, evaluation metric, dates and submission/report requirements, transcribed from Kaggle.
- `scripts/prepare-env.sh` / `scripts/prepare-env.ps1`: bootstrap Python/uv and select a hardware-compatible PyTorch backend; shared logic in `scripts/prepare-env.py`.
- `scripts/kaggle-cli/`: local launchers and optional shortcut/completion installer for the official Kaggle CLI.
- `src/`: challenge Jupyter notebooks containing architectures and experiments, from data preparation through training, validation and inference.

Keep datasets, generated checkpoints, predictions, experiment outputs and local environments out of Git. Use relative paths or explicit configurable dataset paths in notebooks; never require a teammate's machine-specific filesystem.

## Sources of truth and startup workflow

1. Read the root `CHALLENGE.md` and check the official Kaggle Data and Rules tabs before making task-specific decisions; identify the task, data contract, metric, allowed resources and submission requirements. Read `README.md` for setup and workflow. If any necessary specification is missing, report the gap and do not assume it.
2. Check the official instructor logbook for current announcements as described below.
3. Consult the relevant lectures and labs through authorized course channels when a decision depends on course material.
4. Inspect the current notebooks under `src/`, experiment notes, and Git status before editing. Preserve teammates' changes.
5. For technical changes, state the hypothesis, evidence and validation plan; implement the smallest useful change and report measured outcomes.

Priority: official current challenge rules and explicit instructor clarifications > current task/data specification > verified experimental evidence > course examples > team interpretations and hypotheses > historical projects. Course examples are guidance, not mandatory architectures. Ask the team about material conflicts or ambiguity.

## Course material (read-only reference)

Use authorized course slides and lab notebooks for course-specific questions. Cite the filename and original page or notebook cell. Keep course materials and derived corpora outside this repository.

## Instructor logbook

Official live source: [Logbook](https://docs.google.com/document/d/1cT5GYReh-sJcn__1TwDsN3SzjSfok1MXo9M94wS7K70/edit?usp=drive_link).

Instructors may publish explicit corrections, tips or playful riddles during the challenge. Check it at the start of a new working session involving modeling/data/submission, before major decisions and before final submission, when authorized access is available. Use a Google Docs/Drive connector (or an authorized browser/reader). If inaccessible, state that the latest announcements could not be verified and request the latest text; do not bypass access controls or claim to have checked it.

Distinguish literal instructor clarifications from team interpretations and hypotheses. Explicit clarifications are authoritative within the rules; inferred meanings are not. Record supporting evidence in relevant experiment notes when needed. Do not treat cryptic text as proof that a particular model is required. Never edit the live logbook.

## Development and notebook requirements

- Prefer Python and PyTorch, as used in the course, unless the official rules require otherwise. Keep dependencies minimal and record versions, device, random seeds and environment.
- The root project uses Python 3.12 and one uv lock for CPU (default), CUDA 12.6/13.0/13.2 and Intel XPU profiles, with PyTorch 2.14.1. The setup script detects the driver and compute capability, checks a real training step, and offers CPU fallback. Apple Silicon uses the native CPU/MPS wheel. Use the README for explicit extras; the GPU profiles must disable `cpu-default`.
- Preserve the chosen backend: after setup run `uv run --locked --no-sync` for notebooks/scripts; plain `uv run`/sync can switch back to CPU. For dependency edits use `uv add --no-sync` or `uv remove --no-sync` and explicitly resync the intended profile. Never silently change the backend or the PyTorch pin. Interactive users may activate the prepared .venv and run Python/Jupyter directly; agents and automation must use uv run --locked --no-sync for root-project execution, not implicit synchronization. Bootstrap and intentional locked sync are separate operations. Keep accelerator-specific requirements in the corresponding profile and do not use all extras together.
- Write device-independent training code, verify accelerator availability at runtime, and keep a CPU fallback. Do not assume a GPU is faster for every workload; measure synchronized execution when benchmarking. Local Intel XPU is available on the tested Dell, but that is not a guarantee for other computers.
- Establish a simple reproducible baseline before adding complexity. Inspect data and labels, validate shapes/types/ranges, identify duplicates, missing values, outliers and imbalance when relevant.
- Define the validation strategy and official metric before tuning. Split at the correct independent unit (e.g. subject/group/time when relevant); fit preprocessing only on training folds; avoid leakage. Do not tune on hidden labels, use prohibited external data, or exploit leaderboard feedback as a substitute for validation.
- Use course-relevant methods and compare alternatives on the same split, metric, and comparable budget. Track configuration, seed, data split, metric, runtime and observations; distinguish measured results from proposed experiments.
- Develop architecture and experiment notebooks under `src/` with descriptive filenames (e.g. `baseline.ipynb` when appropriate) and logical Markdown sections, configuration, data checks, EDA, preprocessing, model, training, evaluation and inference/submission as applicable. Keep important tensor shapes, assumptions and design choices documented. Avoid unnecessary abstraction and duplicate code; use helper modules only when useful and permitted.
- Keep the submission notebook executable from a clean kernel, top-to-bottom, without relying on hidden notebook state, private absolute paths, or unavailable helper files. If helpers are used in development, ensure the final deliverable is self-contained or explicitly allowed by the rules. Validate notebook structure and run a small smoke test before expensive training. Run a full reproducibility check when resources allow.
- Do not launch expensive training, install major dependencies, upload submissions or use external compute without team approval. Report failures and limitations honestly. Never invent metrics, results, citations or completed runs.
- Keep the root README for human setup/workflow documentation and `CHALLENGE.md` for the official challenge description; do not replace it with AI instructions. Keep experiment rationale and measured outcomes in the relevant notebooks or concise experiment records as needed. Do not create unrelated documentation or framework scaffolding by default.

## Repository hygiene

Keep datasets, weights, outputs, caches, credentials, and restricted material out of Git. Do not commit/push, publish, submit or rewrite history without authorization. Respect the existing repository conventions and use Conventional Commits when asked to commit, unless the repository establishes another convention. Commit coherent changes separately. Stage only intended files and keep local agent credentials and approval state out of Git.

## Historical references (2025/2026, not current requirements)

- [Challenge 1 — Time Series Classification](https://github.com/PoliMI-HPC-E-notes-projects-AndreVale69/AN2DL-Challenge-1): previous team organized prerequisite, EDA/preprocessing, feature engineering and modeling notebooks; used TCN/BiLSTM with attention; kept report and submissions separate.
- [Challenge 2 — Image Classification](https://github.com/PoliMI-HPC-E-notes-projects-AndreVale69/AN2DL-Challenge-2): histology classification, optional masks, exploratory notebooks, training utilities and a submitted notebook.

Use these as examples of development organization and lessons learned, not as a template for the unknown 2026 task or a source of unapproved training data. Do not copy prior solutions blindly. Current course materials and official rules take priority.
