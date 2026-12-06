# Environment and reproducibility plan

Date: 2026-11-25. Investigation only: no environment, `pyproject.toml` or `uv.lock` was modified; nothing was installed or downloaded. No cache was regenerated.

## 1. Current state (measured)

| Item | Finding |
|---|---|
| Root lock | `uv.lock` SHA `d6e8b77f…`, identical in the main repo and the Dell worktree, and equal to the `lock_sha256` recorded by Wave 5 `environment.json`. Python ≥ 3.12, < 3.13 (3.12.16 in use) |
| Torch profiles | extras `cpu`, `cu126`, `cu130`, `cu132`, `xpu` (+ `triton-xpu==3.8.0`), all `torch==2.14.1`; mutually exclusive via `[tool.uv] conflicts`; `cpu-default` group must be disabled for accelerator extras |
| **Packages outside the lock (Dell)** | `timm 1.0.31`, `torchvision 0.29.1+xpu`, `safetensors 0.8.0`, `huggingface-hub 2.4.0`, installed `--no-deps` into `outputs/runs/dell/direct_deps` and used via `PYTHONPATH`. `uv.lock` contains **neither timm nor torchvision**. huggingface-hub logs a missing optional `httpcore2` (harmless for local weights) |
| Dell pretrained weights | `outputs/runs/dell/direct_weights/tf_efficientnetv2_s.in1k.safetensors` SHA `b8a4b546…`, with config and HF revision file (`3af791b4…`) |
| **DINOv2 weights** | **not on the Dell.** HP loads a **vendored DINOv2 source tree** (`outputs/runs/hp/vendor/dinov2`) plus `dinov2_vitb14_pretrain.pth` (SHA `0b8b82f8…`, revision `7764ea0f…`, official public URL recorded in HP metadata) via `dinov2.hub.backbones` |
| X58 | no pretrained weights; FP32; CUDA on GTX 1050 Ti |
| Library versions in run configs | Wave 5 records full versions (`environment.json`). **Dell v1 final configs do not** (only device/precision). HP and X58 configs record hardware and commit but not the full library set |
| Dataset fingerprints | competition archive `an2dl2627.zip` SHA `e3d25fb1aff5a495108fe5d52e23ec312c6aafbc6164c555a60ae0b5ed2620e5` (2,693,026,767 bytes; bytes hashed, contents not opened); `train.csv` `e83f0024…`; `sample_submission.csv` `417de953…`; training-image directory fingerprint `6c12408e…` (T11); manifest/split v1 `99caedaf…` / `bad273c3…`. Test-image directory not fingerprinted (not read) |

## 2. Gaps and proposed fixes (team actions)

### G1. Dell vision packages outside the lock (highest priority)

- **Risk:** a fresh clone cannot reproduce Dell results with `uv run --locked`.
- **Proposal:** add a dedicated optional extra per backend in `pyproject.toml`, e.g. `vision-xpu`, `vision-cu126`, `vision-cpu`, each pinning `timm==1.0.31` and `safetensors==0.8.0`, plus a `torchvision` build **matching the backend's torch wheel index**. Keep the existing conflict rules, and relock with `uv lock` on a branch. huggingface-hub is not needed when loading local safetensors; avoid it if timm allows.
- **Acceptance:**
  - in the new environment, `equivalence` T3 (EfficientNet prefix/tail) and T4 (Dell 3-seed D4 replay ≤ 2e-4 vs recorded, ≤ 1e-5 vs golden) pass on CPU;
  - `tests/t12` re-verifies the v1 artifact.
- Until then, archive `direct_deps/*.dist-info` (versions and RECORD hashes) in the off-Git bundle.

### G2. DINOv2 weights and vendored source not on the Dell

- **Proposal:** treat the vendored DINOv2 tree and `.pth` as pinned external inputs:
  - record the vendored repository's commit and a tree hash, plus the weight SHA;
  - store both in the off-Git bundle, transferring them within the team over the existing authenticated channel. No new download is needed while the HP copy exists.
- Licence: Apache-2.0 (general-purpose, allowed). Document the official URL as provenance only.
- **Acceptance:** on any machine, `hp_wave3_train.predict_development` (or the package equivalent) replays a fold's C4 logits to ≤ 1e-5 on CPU against `inference/fold*/logits.npz`.

### G3. Hardware-specific PyTorch profiles

- Record, per machine: `torch.__version__`, `torch.version.cuda` / XPU runtime, driver version, GPU name and compute capability. This goes in every run config (`environment.json`-style, as Wave 5 already does) and in the report appendix compute table.
- GTX 1050 / 1050 Ti are Pascal (compute capability 6.1). The HP and X58 runs prove their current profile works. **Verify and record which `cu*` extra each machine uses.** Wheel support for older GPUs varies across CUDA builds; not checked here.

### G4. Checkpoint portability and native CPU reconstruction

| Family | Status |
|---|---|
| Dell | full `state_dict`, loadable with `map_location='cpu', weights_only=True`. CPU replay = recorded XPU probabilities to 1.7e-7 (equivalence T4) |
| X58 | legacy checkpoints need `torch.serialization.safe_globals` with an explicit NumPy allowlist (implemented hash-guarded in `dell_gate_x58_native_v2.py`). CPU replay = recorded GPU to 5.4e-7 |
| HP | checkpoints store **only trainable tensors** (`train_state`), so reconstruction requires the pinned DINOv2 backbone (G2). Not verified on CPU here |

Recommendation: new checkpoints store trainable tensors, a reference to the pretrained-weight SHA, the config, and library versions. Never pickle arbitrary objects (`weights_only=True` everywhere).

### G5. XPU vs CUDA vs CPU numerical differences

- Training precision differs: Dell BF16 autocast on XPU; HP/X58 FP32 on CUDA. Training is **not** bitwise reproducible across backends; claim only metric-level reproducibility.
- Inference is FP32 everywhere. Measured cross-device deltas are ≤ 2e-4 on probabilities (Dell replay threshold), typically ~1e-7. The prefix cache differs from the earlier Wave 2 cache by 3.5e-5 (XPU run to run).
- **Equivalence tolerances must therefore be tolerance-based across devices; byte equality only within the same device and library build.**

### G6. Cached-prefix portability

- Caches are derived artifacts, keyed by frozen-weight digest, ID-list hash, preprocessing name and (Wave 5) device. They are not byte-portable across devices.
- **Proposal:** never ship caches as reproducibility evidence. Ship their metadata (hash, replay tolerance) and regenerate per machine. Size reference: Dell D4 dev cache 2.4 GB; HP C4 cache ≈ 7.5–9.4 GB.
- **Acceptance:** regenerated cache replays the first batch within 1e-6 (same device) or 2e-5 (cross-device), as the existing guards do.

### G7. Off-Git artifact storage

Bundle by role (from the T11 inventory):
- inference ≈ 0.70 GB;
- training ≈ 0.39 GB, plus training images (fingerprinted, not copied: the dataset is the official archive with SHA above);
- science ≈ 3.2 GB.

Each bundle ships `SHA256SUMS` and the inventory CSV, and is stored only in private team storage (competition data must not be redistributed). Exclude regenerable caches (G6).

### G8. Dataset fingerprints

Use the official archive SHA (`e3d25fb1…`) as the root fingerprint, plus `train.csv`, template, manifest and split hashes. Every notebook asserts these at start-up (as the research code already does for manifest and split).

## 3. Proposed clean strategy for the three machines

1. **One lock, profile extras** (existing design) + **vision extras per backend** (G1). Never mix profiles; always run with `uv run --locked --no-sync` after an explicit `uv sync --extra <profile> --extra vision-<profile> --no-default-groups`.
2. **Pinned external inputs:** EfficientNet safetensors, the vendored DINOv2 tree and weights. Each is identified by SHA in a single `external_inputs.json`, checked at load time.
3. **Per-run `environment.json`:** Python, library versions, lock SHA, backend, driver, device, precision, Git revision, script SHAs. Wave 5 already does this; adopt it in the package's training loops.
4. **CPU equivalence as the portability gate:** every family must replay its stored development probabilities on CPU (T4-style) before results are archived.
5. **Archive** (CONSOLIDATION_EXECUTION_PLAN §4) + off-Git bundles with hash manifests.

## 4. Remaining blockers

| Blocker | Severity |
|---|---|
| timm/torchvision not in the lock | high for reproducibility, none for the existing results |
| DINOv2 weights and vendored tree only on the HP | high for HP reproduction on other machines |
| No library versions in Dell v1 configs | medium; recoverable from the lock + `direct_deps` |
| HP/X58 CUDA profile and driver not recorded centrally | medium |
| HP CPU reconstruction untested | medium |
