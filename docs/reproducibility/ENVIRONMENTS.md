# Reproducibility environments

[Measured package inventory](environment_inventory.json) records actual environments without installing or upgrading anything. The root Python 3.12 constraint, CPU default, CUDA 12.6/13.0/13.2 and Intel XPU profiles and uv.lock are unchanged. Use the existing README/setup scripts and explicit backend selection. After preparation, always use `uv run --locked --no-sync`.

| Research family | Python | PyTorch | Precision |
|---|---|---|---|
| Dell | 3.12.16 | 2.14.1+xpu, triton-xpu 3.8.0 | BF16 fine-tuning; FP32 frozen prefix/inference |
| HP | 3.12.3 | 2.14.1+cu126 | FP32 |
| X58 | 3.12.14 | 2.14.1+cu126 | FP32 |

HP runtime driver reported NVIDIA 580.178.04, supported CUDA 13.0, compute capability 6.1; the wheel is CUDA 12.6. X58 nvidia-smi was unavailable in noninteractive shell; use recorded run configs for device info; driver not independently reverified. Dell XPU driver was recorded as Level Zero 1.14.37020 during Wave6. Do not assume byte-identical results across backends.

## Additional direct dependencies (not currently locked)
Dell uses an off-Git targeted dependency directory on PYTHONPATH: timm 1.0.31, torchvision 0.29.1+xpu, safetensors 0.8.0, huggingface-hub 2.4.0. Torchvision must match the selected torch backend. The optional HF API import warning (missing httpcore2) does not affect local pretrained weights. HP/X58 do not have timm/torchvision in their active environments. No lock or environment changes were made here. A proposed future change is backend-exclusive vision extras and a verified relock in an isolated branch; do not sync existing active environments.

## Pinned model inputs
- EfficientNetV2-S: general-purpose ImageNet weights `tf_efficientnetv2_s.in1k`, revision `3af791b42d7e895c9da9b5aa4ed4e6b648e4ac0b`, SHA-256 `b8a4b5462df66612e3c0e63781f73f7890ccdac8bcd950b4fc0ba0c0f29bda1f`. Source https://huggingface.co/timm/tf_efficientnetv2_s.in1k, Apache-2.0. Restore local safetensors + config + revision under outputs/runs/dell/direct_weights.
- ConvNeXt tiny screening: `convnext_tiny.fb_in1k`, revision `b43a6303c9fcf176d2d707478a128c2c91e93528`, SHA-256 `08b9dc9c3a3a29421de7996761e176501896d1ae7fc3085cf56a643772329276`. Source https://huggingface.co/timm/convnext_tiny.fb_in1k.
- DINOv2 ViT-B/14: source https://github.com/facebookresearch/dinov2 revision `7764ea0f912e53c92e82eb78a2a1631e92725fc8`; weights https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth SHA-256 `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`. Restore exact vendored source/weight from authorized team store. The Dell received a verified copy during Wave6; no astronomy-specific pretraining.
- X58: from scratch; no downloaded pretrained model.

The [historical environment review](opus_environment_reproducibility_plan.md) identifies remaining gaps. Its earlier DINOv2-on-HP-only limitation has been partly resolved by the Wave6 private transfer, not by a general packaging fix. Full clean-clone reproducibility has not been demonstrated. Cached activations are derived, tied to preprocessing, IDs, frozen weights and device; regenerate on the appropriate backend rather than redistribute huge arrays.

## Verification execution
The historical equivalence suites use CPU operators and the existing locked XPU wheel on Dell with additional local dependencies, not a newly installed independent CPU environment. For a fresh CPU install, the corresponding vision extras still need qualification. Exact historical tests and golden digests are tracked separately from private fixture bytes.
