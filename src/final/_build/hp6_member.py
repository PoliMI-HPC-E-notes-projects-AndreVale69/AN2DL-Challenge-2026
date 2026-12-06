# %% [markdown]
# # Member HP6: DINOv2 ViT-B/14, last six blocks fine-tuned
#
# **Al Dente Layers — AN2DL Challenge 2026/27.** The foundation-model member of **both** final submissions,
# with the largest single weight (0.35):
#
# * **S-next-12** = 0.35 · HP6 + 0.65 · mean(LP, B, L, LPL)
# * **W6-ViTL14** = 0.35 · mean(HP6, ViT-L) + 0.65 · mean(LP, B, L)
#
# HP6 was the best single model of our project (strict OOF weighted F1 ≈ 0.816). It was reached step by step:
# frozen DINOv2 features + linear head → last block trained → last 2/4 blocks → last 6 blocks (each step
# validated on the same strict folds; see the report).
#
# **What this notebook does**
# 1. configuration; 2. data; 3. model; 4. frozen-prefix cache; 5. **final fit, executed here** (seed 42, the
# seed of the submitted model); 6. strict 4-fold OOF performance from the saved fold predictions of the same
# recipe; 7. test inference with the selective RGB-order correction, plus a reproduction check against the
# submitted HP6 probabilities on a fixed random subset of the test set.

# %% [markdown]
# ## 1. Configuration and environment
#
# | variable | meaning |
# |---|---|
# | `AN2DL_DATA` | competition data folder |
# | `AN2DL_DINOV2_REPO` | local clone of `facebookresearch/dinov2` at revision `7764ea0f` (model code) |
# | `AN2DL_DINOV2_WEIGHTS` | public `dinov2_vitb14_pretrain.pth` |
# | `AN2DL_OOF` | saved strict-OOF predictions (`hp6_s42/probabilities.csv`) |
# | `AN2DL_REF` | optional: submitted HP6 checkpoint (`hp6/final.pt`) and probabilities (`hp6/hp6_rgb_probabilities.csv`) |
# | `AN2DL_WORK` | output folder (checkpoint, ~9.4 GB frozen-prefix cache, predictions) |

# %%
import contextlib, json, math, os, platform, random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt

HERE = Path.cwd()
DATA = Path(os.environ.get("AN2DL_DATA", HERE / "../../data")).resolve()
INPUTS = Path(os.environ.get("AN2DL_INPUTS", HERE / "inputs")).resolve()
DINOV2_REPO = Path(os.environ.get("AN2DL_DINOV2_REPO", HERE / "../../outputs/weights/dinov2")).resolve()
DINOV2_WEIGHTS = Path(os.environ.get("AN2DL_DINOV2_WEIGHTS", HERE / "../../outputs/weights/dinov2_vitb14_pretrain.pth")).resolve()
OOF_DIR = Path(os.environ.get("AN2DL_OOF", HERE / "../../outputs/oof")).resolve()
REF = Path(os.environ["AN2DL_REF"]).resolve() if os.environ.get("AN2DL_REF") else None
WORK = Path(os.environ.get("AN2DL_WORK", HERE / "../../outputs/final")).resolve() / "hp6_dinov2_vitb"
WORK.mkdir(parents=True, exist_ok=True)

SEED = int(os.environ.get("AN2DL_FIT_SEED", "42"))
RUN_FIT = os.environ.get("AN2DL_RUN_FIT", "1") == "1"
SUBSET = int(os.environ.get("AN2DL_TEST_SUBSET", "2048"))
SMOKE = os.environ.get("AN2DL_SMOKE") == "1"

# Fixed recipe.
TRAINABLE_BLOCKS = 6            # last 6 of 12 transformer blocks are fine-tuned, the first 6 stay frozen
BATCH, MICRO = 32, 16           # effective batch 32 = 2 micro-batches of 16 (fits a 4 GB GPU in fp32)
EPOCHS, WARMUP_EPOCHS = 20, 2
LR_BLOCKS, LR_HEAD, WEIGHT_DECAY, CLIP = 3e-5, 1e-3, 0.01, 1.0
MEAN = np.array([.485, .456, .406], np.float32); STD = np.array([.229, .224, .225], np.float32)
ORDERS = ("RGB", "RBG", "GRB", "GBR", "BRG", "BGR")
PC = [f"p{i}" for i in range(10)]
if SMOKE:
    EPOCHS, WARMUP_EPOCHS, SUBSET = 2, 1, min(SUBSET, 32)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
torch.set_num_threads(4)
name = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else str(DEVICE)
print(f"python/torch: {platform.python_version()} / {torch.__version__}   device: {name} (float32 training)")
print(f"seed {SEED}  run_fit={RUN_FIT}  test subset={SUBSET}  smoke={SMOKE}")

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if DEVICE.type == "cuda": torch.cuda.manual_seed_all(seed)

# %% [markdown]
# ## 2. Data
#
# Same approved population as every member: 2,979 clean training images (see `00_data_preparation.ipynb`).
# Images are resized 256 → 224 (bicubic) and normalised with the ImageNet statistics used by DINOv2.
# Training augmentation and TTA use the four 90° rotations (C4).

# %%
train_pop = pd.read_csv(INPUTS / "final_train.csv")
if SMOKE: train_pop = train_pop.head(64)
template = pd.read_csv(DATA / "sample_submission.csv")
assert SMOKE or len(train_pop) == 2979

def to_tensor(img):
    """256x256x3 uint8 -> normalised 3x224x224 float tensor."""
    a = np.asarray(Image.fromarray(np.ascontiguousarray(img)).resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255
    return torch.from_numpy(((a - MEAN) / STD).transpose(2, 0, 1).copy())

def read_image(folder, id_):
    with Image.open(folder / f"{id_}.png") as im:
        return np.asarray(im.convert("RGB"))

y_train = train_pop.label.to_numpy()
print("training images:", len(train_pop), " class counts:", np.bincount(y_train, minlength=10).tolist())

# %% [markdown]
# ## 3. Model
#
# Backbone: **DINOv2 ViT-B/14** (86 M parameters, self-supervised on LVD-142M, public weights), built from the
# official repository code. Input 224×224 → 16×16 patches + CLS token = 257 tokens of width 768.
#
# * blocks 1–6 and the patch/position embedding: **frozen**;
# * blocks 7–12: **trained** (learning rate 3e-5); the final LayerNorm stays frozen;
# * head on the CLS token: LayerNorm (no affine) → Dropout(0.1) → Linear(768, 10) (learning rate 1e-3).
#
# Why six blocks: training more blocks improved the strict OOF score step by step (1 → 2 → 4 → 6 blocks), while
# full fine-tuning did not fit our 4 GB GPUs in fp32 and LoRA variants were not better.

# %%
sys.path.insert(0, str(DINOV2_REPO))
from dinov2.hub.backbones import dinov2_vitb14

class HP6(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = dinov2_vitb14(pretrained=False)
        self.model.load_state_dict(torch.load(DINOV2_WEIGHTS, map_location="cpu"), strict=True)
        self.model.requires_grad_(False)
        for block in self.model.blocks[-TRAINABLE_BLOCKS:]:
            block.requires_grad_(True)
        self.head = nn.Sequential(nn.LayerNorm(768, elementwise_affine=False), nn.Dropout(.1), nn.Linear(768, 10))

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()                                   # frozen part always in eval mode
        for block in self.model.blocks[-TRAINABLE_BLOCKS:]:
            block.train(mode)
        return self

    @torch.no_grad()
    def prefix(self, x):
        """Frozen part: tokens after block 6, shape (N, 257, 768). Computed once and cached."""
        z = self.model.prepare_tokens_with_masks(x)
        for block in self.model.blocks[:-TRAINABLE_BLOCKS]:
            z = block(z)
        return z

    def forward(self, z):
        """Trainable part: blocks 7-12 -> frozen final norm -> CLS token -> head."""
        for block in self.model.blocks[-TRAINABLE_BLOCKS:]:
            z = block(z)
        return self.head(self.model.norm(z)[:, 0])

    def images(self, x):
        return self(self.prefix(x))

    def trainable_state(self):
        return {k: p.detach().cpu().clone() for k, p in self.named_parameters() if p.requires_grad}

seed_all(SEED)                       # the head initialisation depends on this seed
net = HP6().to(DEVICE)
n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
print(f"parameters: {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M total, {n_train:,} trainable")
assert n_train == 42544138

# %% [markdown]
# ## 4. Frozen-prefix cache
#
# The first six blocks never change, so their output is computed **once** for every training image and each
# of the 4 rotations and stored in a float32 memory-mapped array (2,979 × 4 × 257 × 768 ≈ 9.4 GB).
# Each training step then only runs blocks 7–12, which roughly halves the training time. This is exact:
# the cached tokens equal the on-the-fly ones (checked below).

# %%
cache_path = WORK / ("prefix_smoke.npy" if SMOKE else "prefix.npy")
shape = (len(train_pop), 4, 257, 768)
done_flag = cache_path.with_suffix(".done")
if not done_flag.exists():
    cache = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.float32, shape=shape)
    net.eval(); t = time.time()
    for j in range(0, len(train_pop), 16):
        x = torch.stack([to_tensor(read_image(DATA / "train", i)) for i in train_pop.id.iloc[j:j + 16]]).to(DEVICE)
        for v in range(4):
            cache[j:j + len(x), v] = net.prefix(torch.rot90(x, v, (-2, -1))).cpu().numpy()
    cache.flush(); del cache; done_flag.write_text("ok")
    print(f"prefix cache built in {time.time() - t:.0f}s")
cache = np.load(cache_path, mmap_mode="r")
x = torch.stack([to_tensor(read_image(DATA / "train", i)) for i in train_pop.id.iloc[:4]]).to(DEVICE)
err = (net.prefix(torch.rot90(x, 1, (-2, -1))).cpu() - torch.from_numpy(np.array(cache[:4, 1]))).abs().max().item()
print("cache", cache.shape, f"max |cached - recomputed| = {err:.1e}")

# %% [markdown]
# ## 5. Final fit (executed here)
#
# AdamW (lr 3e-5 for the blocks, 1e-3 for the head, weight decay 0.01), effective batch 32 (2 × 16, losses summed
# and divided by 32), gradient-norm clipping at 1.0, 20 epochs, 2 epochs of linear warm-up then cosine decay
# (stepped per update), float32. Every epoch re-seeds the generator with `seed + epoch + 1000`, which fixes
# the data order and a random rotation per image. This reproduces the submitted HP6 recipe (seed 42).

# %%
def fit():
    ckpt = WORK / ("final_smoke.pt" if SMOKE else f"final_s{SEED}.pt")
    if not RUN_FIT and ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True); net.load_state_dict(state["state"], strict=False)
        return state["history"]
    groups = [dict(params=[p for p in net.model.parameters() if p.requires_grad], lr=LR_BLOCKS),
              dict(params=list(net.head.parameters()), lr=LR_HEAD)]
    opt = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    updates = math.ceil(len(train_pop) / BATCH); warm = WARMUP_EPOCHS * updates; total = EPOCHS * updates
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else .5 * (1 + math.cos(math.pi * min(1, (s - warm) / max(1, total - warm)))))
    history = []
    for epoch in range(EPOCHS):
        seed_all(SEED + epoch + 1000); rng = np.random.default_rng(SEED + epoch + 1000)
        order = rng.permutation(len(train_pop)); views = rng.integers(0, 4, len(order))
        net.train(); t = time.time(); loss_sum = 0.
        for start in range(0, len(order), BATCH):
            batch = order[start:start + BATCH]; opt.zero_grad(set_to_none=True)
            for j in range(0, len(batch), MICRO):
                ii = batch[j:j + MICRO]; vv = views[start + j:start + j + len(ii)]
                z = torch.from_numpy(np.stack([cache[i, v] for i, v in zip(ii, vv)])).to(DEVICE)
                loss = F.cross_entropy(net(z), torch.from_numpy(y_train[ii]).to(DEVICE), reduction="sum")
                assert torch.isfinite(loss)
                (loss / len(batch)).backward(); loss_sum += loss.item()
            nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], CLIP, error_if_nonfinite=True)
            opt.step(); sched.step()
        history.append(dict(epoch=epoch + 1, loss=loss_sum / len(order), seconds=time.time() - t))
        print(f"epoch {epoch + 1:2d}/{EPOCHS}  train loss {history[-1]['loss']:.4f}  ({history[-1]['seconds']:.0f}s)", flush=True)
    torch.save(dict(state=net.trainable_state(), history=history, seed=SEED, torch=str(torch.__version__)), ckpt)
    print("saved", ckpt)
    return history

history = fit()
plt.figure(figsize=(5, 3)); plt.plot([h["epoch"] for h in history], [h["loss"] for h in history], "o-")
plt.xlabel("epoch"); plt.ylabel("training cross-entropy"); plt.yscale("log"); plt.title("HP6 final fit"); plt.grid(alpha=.3); plt.show()

# %% [markdown]
# ## 6. Local performance: strict 4-fold OOF
#
# The same recipe (seed 42) trained on three of the strict development folds and predicting the fourth, for
# each of folds 1–4 (4 fold models, run on the same GTX 1050 GPU during development). The saved out-of-fold
# predictions (C4 TTA) are scored here with the official metric.

# %%
oof = pd.read_csv(OOF_DIR / "hp6_s42" / "probabilities.csv").set_index("id").sort_index()
y_dev, P_dev, fold = oof.label.to_numpy(), oof[PC].to_numpy(), oof.fold.to_numpy()
assert len(oof) == 2104 and sorted(set(fold)) == [1, 2, 3, 4]
wf1 = lambda y, p: f1_score(y, p.argmax(1), average="weighted")
print("HP6 strict OOF, n = 2104")
for k in (1, 2, 3, 4):
    print(f"  fold {k}: weighted F1 {wf1(y_dev[fold == k], P_dev[fold == k]):.4f}  (n = {(fold == k).sum()})")
print(f"  all   : weighted F1 {wf1(y_dev, P_dev):.4f}   accuracy {(P_dev.argmax(1) == y_dev).mean():.4f}")
print(classification_report(y_dev, P_dev.argmax(1), digits=3))
cm = confusion_matrix(y_dev, P_dev.argmax(1), normalize="true")
plt.figure(figsize=(5.5, 4.5)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
for i in range(10):
    for j in range(10):
        if cm[i, j] >= .05: plt.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.xlabel("predicted"); plt.ylabel("true"); plt.title("HP6 OOF, row-normalised"); plt.xticks(range(10)); plt.yticks(range(10)); plt.show()

# %% [markdown]
# ## 7. Test inference
#
# 4-rotation TTA (mean of the softmax outputs). For test images flagged by the channel-order detector
# (`00_data_preparation.ipynb`; max posterior ≥ 0.8 and not RGB) the prediction is marginalised over the channel
# orders: p = Σ_c post[c] · HP6(image re-ordered by the inverse of c), using the orders with posterior ≥ 0.01
# (renormalised). On strict OOF this policy was neutral on clean images (+0.0008) and helped a lot on permuted
# ones (+0.0185 on average over the 5 permutations).
#
# Checks on a fixed random test subset (seed 2026): **A** the submitted HP6 checkpoint re-run here vs the
# submitted HP6 probabilities; **B** the model trained above vs the submitted one.

# %%
rgb_model = json.loads((INPUTS / "rgb_order_model.json").read_text())

def color_features(img):
    a = img[::4, ::4].astype(np.float32) / 255.
    edge = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[8:-8, :8].reshape(-1, 3), a[8:-8, -8:].reshape(-1, 3)])
    centre = a[16:48, 16:48].reshape(-1, 3); dx = (a[:, 1:] - a[:, :-1]).reshape(-1, 3); cov = np.cov(dx.T)
    return np.concatenate([np.quantile(edge, [.1, .5, .9], axis=0).ravel(), np.quantile(centre, [.1, .5, .9, .99], axis=0).ravel(),
                           dx.std(0), cov[np.triu_indices(3, 1)]])

def order_posterior(images):
    x = np.stack([color_features(im) for im in images])
    z = ((x - rgb_model["mean"]) / rgb_model["scale"]) @ np.asarray(rgb_model["coef"]).T + rgb_model["intercept"]
    z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)

def permute(img, order): return img[..., ["RGB".index(c) for c in order]]
def inverse(order): return "".join("RGB"[order.index(c)] for c in "RGB")

@torch.inference_mode()
def c4(model, images):
    x = torch.stack([to_tensor(a) for a in images]).to(DEVICE)
    return np.mean([model.images(torch.rot90(x, v, (-2, -1))).float().softmax(-1).cpu().numpy() for v in range(4)], 0)

def predict_test(model, images, batch=16):
    model.eval(); post = order_posterior(images); selected = (post.max(1) >= .8) & (post.argmax(1) != 0)
    out = np.zeros((len(images), 10))
    for j in range(0, len(images), batch):
        ii = np.arange(j, min(j + batch, len(images)))
        plain = ii[~selected[ii]]
        if len(plain): out[plain] = c4(model, images[plain])
        for i in ii[selected[ii]]:
            w = post[i] * (post[i] >= .01); v = np.zeros(10)
            for c, o in enumerate(ORDERS):
                if w[c] > 0: v += w[c] * c4(model, permute(images[i], inverse(o))[None])[0]
            out[i] = v / v.sum()
    return out, selected

rng = np.random.default_rng(2026)
subset_ids = template.id.to_numpy()[np.sort(rng.choice(len(template), SUBSET, replace=False))]
test_images = np.stack([read_image(DATA / "test", i) for i in subset_ids])
t = time.time(); p_new, selected = predict_test(net, test_images)
print(f"model trained here: {time.time() - t:.0f}s on {len(subset_ids)} test images ({selected.sum()} RGB-corrected)")
pd.DataFrame(p_new, columns=PC).assign(id=subset_ids)[["id", *PC]].to_csv(WORK / f"test_subset_s{SEED}.csv", index=False)

# %%
if REF is None:
    print("AN2DL_REF not set: reproduction check skipped.")
else:
    ref = HP6().to(DEVICE)
    state = torch.load(REF / "hp6" / "final.pt", map_location="cpu", weights_only=True)["state"]
    missing, unexpected = ref.load_state_dict(state, strict=False)
    assert not unexpected and all(not p.requires_grad for k, p in ref.named_parameters() if k in missing)
    t = time.time(); p_orig, _ = predict_test(ref, test_images)
    sub = pd.read_csv(REF / "hp6" / "hp6_rgb_probabilities.csv").set_index("id").loc[subset_ids, PC].to_numpy()
    print(f"[A] submitted checkpoint re-run here ({time.time() - t:.0f}s) vs submitted HP6 probabilities:")
    print(f"    max |dp| = {np.abs(p_orig - sub).max():.2e}   label agreement = {(p_orig.argmax(1) == sub.argmax(1)).mean():.4f}")
    print(f"[B] model trained in this notebook vs submitted HP6: label agreement = {(p_new.argmax(1) == sub.argmax(1)).mean():.4f}"
          f"   mean |dp| = {np.abs(p_new - sub).mean():.4f}")

# %% [markdown]
# ## Summary
#
# The notebook contains the complete HP6 training code and executes its final fit; Section 6 reports its strict
# out-of-fold weighted F1 and Section 7 checks that the inference code reproduces the submitted HP6 probabilities
# and how closely the re-trained model agrees with them. The combination with the other members is in
# `07_final_ensembles.ipynb`.
