# Dell Wave 11 foundation optimization

Run from the Dell worktree root. The frozen protocol and all results are under
`outputs/runs/dell/wave11_foundation_optimization_20261128/`. The campaign uses
the existing Python environment and the original Wave 10 accelerator lock.
The supervisor runs the separate F bootstrap and selects the hash-verified
release. Use these commands for checks, an authorized manual launch, or resume.

```bash
export WAVE10_ROOT="$PWD"
export PYTHONPATH="$PWD/outputs/runs/dell/direct_deps"
uv run --locked --no-sync python -B -m unittest discover -s src/wave11_foundation -v
uv run --locked --no-sync python -B src/wave11_foundation/controller.py --audit-receipts
```

On Dell, after the supervisor or other process releases the shared lock:

```bash
uv run --locked --no-sync python -B -u src/wave11_foundation/stage2.py
uv run --locked --no-sync python -B -u src/wave11_foundation/controller.py
```

The first command is the standalone Phase 2 option. Use the full controller
for the ordered campaign. It can reuse standalone Phase 2 results if their
source snapshot and configuration match. Re-run the same command after an
interruption. Append `--retry-blocked` after correcting the reported cause to
retry training workers that exited with a failure. Ctrl-C stops the child.
Each epoch writes a SHA256-verified checkpoint containing optimizer, scheduler,
CPU/XPU/NumPy RNG state and EMA/SWA state as applicable. Results are committed
per completed condition and verified on reuse. Qualification checks batch 32
at each progressive depth. If qualification fails, that configuration is
blocked so exposure and effective batch stay fixed.

## Experimental contracts

- **RGB and TTA.** The controller verifies Wave 12 fold checkpoints and all
  bootstrap membership, source and output hashes. Only missing or invalid
  bootstrap folds use the separate fallback. Both paths fit six synthetic
  channel orders per training image, serialize scaler and multinomial logistic
  coefficients, and marginalize corrected **probabilities**. Hard correction
  abstains at posterior maximum below .80. The eight modes share an actual
  view bank. The bank runtime is measured jointly. Per-policy standalone
  latency cannot be reconstructed from the received bank timings.
- **Depth and optimization.** D2 uses stages 2 and 3. Last-three adds stage 1,
  full includes stage 0 and the stem, and progressive opens these at epochs
  5 and 9. Full-depth LR variants compare against the same-depth matched
  control. Residual adapters and rank-eight factorization start as identity
  updates. EMA uses decay .99 per update. SWA uses an equal average of epochs
  9–12 under the same cosine schedule. Only separately promoted parents can
  trigger a depth–averaging combination.
- **Multiscale and polar.** Frozen multiscale variants use a frozen stage-3
  control. Adapted variants compare with D2. Feature maps come from timm stages
  1, 2 and 3, using zero-based numbering. Polar arm changes are evaluated
  against a retained Cartesian foundation classifier. Center stress uses
  image-center substitution and a fixed normalized offset of (+.16, −.12).
  Class 6 and 7 outcomes and cross-confusions appear in the architecture report.
- **ConvNeXt V2 and scratch.** V2 depth variants require evidence from a clean
  last-stage screen with the same schedule. The group-CNN and Haar diagnostics
  use two seeds and at most two examples per class from the screening fold.
  A normalization intervention must reproducibly recover tiny-set fitting
  while preserving D4 equivariance where applicable before further training.
  B2 enters the tiny diagnostic only with the verified historical qualification.
  X58 comparisons consume the received Wave 9 artifact bundle and launch no
  remote jobs.
- **Evidence.** Candidates screen on folds 1 and 4, then eligible comparisons
  confirm on folds 2 and 3. The fixed reference uses .50 HP6, .25 ResN2 and
  .25 D2. The grouped bootstrap shares resamples across competing policies.
  The registry keeps expected class order, source, membership and coverage.
  HP Wave 11 received prediction milestones are exploratory on fold 2 only.
  X58 Wave 9 contains D42, D44, A42 and A44. C42, C44 and E42 were skipped.
  HP's nested teacher fragment does not supply the aligned inner/outer fits
  required for nested ensemble-weight selection.

Qualification validates XPU backward, finite gradients, peak memory and
checkpoint replay. The included tests use CPU and synthetic images. Live
Kaggle Data and Rules were inaccessible during implementation. The queue uses
the checked-in Challenge description and Wave 12's archived official rules.
The connected instructor logbook was checked before implementation. The
transfer-learning reference is `knowledge/course-materials/theory/2026_AN2DL_08_CNN_TL_Data_Scarcity.pdf`,
PDF page 122.

## Historical final D2 audit and authorization

Run the CPU-only audit with the same environment. It verifies and restores the
exact trained D2 checkpoint and checks the approved 2,979-row population, family
membership and submission template. It prints the exact F-hard recipe SHA256.

```bash
uv run --locked --no-sync python -B src/wave11_foundation/final_recipe.py
```

The following is an execution command for use only after a new user
authorization explicitly covers the printed recipe digest. The authorization
JSON must have `status` equal to `USER_AUTHORIZED`, that `recipe_sha256`,
`no_upload` equal to true, and `scopes` equal to
`["fit_F_order_classifier_2979", "infer_F_hard_D2_test_and_write_candidate"]`.
The command checks both the file SHA256 and the recipe SHA256 before fitting
the order classifier or reading a test image.

```bash
uv run --locked --no-sync python -B src/wave11_foundation/final_recipe.py \
  --run --authorization /path/to/user-authorization.json \
  --authorization-sha256 '<authorization-file-sha256>'
```

Authorized output would be written under `final_recipe_F_hard/` with batch
checkpoints, probabilities and a local submission CSV. The development
controller performs only the audit.
