# %% [markdown]
# # <<TITLE>>
#
# **Al Dente Layers — AN2DL Challenge 2026/27.** One member of our final ensembles.
#
# <<ROLE>>
#
# **What this notebook does, top to bottom**
#
# 1. *Configuration and environment*: paths, accelerator and seeds.
# 2. *Data*: the approved 2,979-image training population and the <<VIEW_LONG>> input view.
# 3. *Model*: DINOv3 <<BACKBONE_LONG>> with a small MLP head, fully fine-tuned.
# 4. *Final fit*: the exact final-fit recipe, **executed in this notebook** for seed <<FIT_SEED>>.
# 5. *Local performance*: strict 4-fold out-of-fold (OOF) weighted F1 of the same recipe.
#    The fold models were trained earlier (Kaggle T4 runs). Here we recompute the metric from their saved
#    fold predictions; the cell outputs below are produced by those computations, not typed in.
# 6. *Test inference*: selective RGB-order correction + 8-view test-time augmentation (TTA).
#    It is applied to the model trained here and to the original submitted checkpoint, on a fixed
#    random subset of <<SUBSET>> test images, to show that this code reproduces the submitted member probabilities.
#
# Fold 0 of the development split was sealed for the whole project and is never read here.
# Test images are only used for inference (never for training or model selection).

# %% [markdown]
# ## 1. Configuration and environment
#
# Every path is configurable through an environment variable, so that the notebook runs on any machine:
#
# | variable | meaning |
# |---|---|
# | `AN2DL_DATA` | competition data folder (`train/`, `test/`, `train.csv`, `sample_submission.csv`) |
# | `AN2DL_WEIGHTS` | folder with the public DINOv3 ConvNeXt weights (`<<WEIGHTS_FILE>>`) |
# | `AN2DL_OOF` | folder with the saved strict-OOF fold predictions (`<arm>_s<seed>/fold<k>.csv`) |
# | `AN2DL_REF` | optional: original final-fit checkpoints and member test probabilities (reproduction check) |
# | `AN2DL_WORK` | where this notebook writes its checkpoint and predictions |

# %%
import contextlib, json, math, os, platform, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from scipy.ndimage import map_coordinates
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt

# ---- member definition (the only thing that changes between the four ConvNeXt member notebooks) ----
MEMBER = <<MEMBER_DICT>>

HERE = Path.cwd()
DATA = Path(os.environ.get("AN2DL_DATA", HERE / "../../data")).resolve()
INPUTS = Path(os.environ.get("AN2DL_INPUTS", HERE / "inputs")).resolve()
WEIGHTS = Path(os.environ.get("AN2DL_WEIGHTS", HERE / "../../outputs/weights")).resolve()
OOF_DIR = Path(os.environ.get("AN2DL_OOF", HERE / "../../outputs/oof")).resolve()
REF = Path(os.environ["AN2DL_REF"]).resolve() if os.environ.get("AN2DL_REF") else None
WORK = Path(os.environ.get("AN2DL_WORK", HERE / "../../outputs/final")).resolve() / MEMBER["name"]
WORK.mkdir(parents=True, exist_ok=True)

FIT_SEED = int(os.environ.get("AN2DL_FIT_SEED", MEMBER["fit_seed"]))  # seed trained in this notebook
RUN_FIT = os.environ.get("AN2DL_RUN_FIT", "1") == "1"                 # set 0 to reuse a finished fit
SUBSET = int(os.environ.get("AN2DL_TEST_SUBSET", "<<SUBSET>>"))         # test images for the inference checks
MICRO_BATCH = int(os.environ.get("AN2DL_MICRO_BATCH", "32"))          # <32 = gradient accumulation (small GPUs)
SMOKE = os.environ.get("AN2DL_SMOKE") == "1"                          # quick pipeline test: tiny data, 2 epochs

# Fixed recipe (identical for every ConvNeXt member).
BATCH, EPOCHS, WEIGHT_DECAY = 32, 12, 0.05
if SMOKE:
    EPOCHS, SUBSET = 2, min(SUBSET, 64)
LR_EARLY, LR_LATE, LR_HEAD = 2e-5, 5e-5, 1e-3  # stem + stages 0-2 / stage 3 + final norm / new head
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # DINOv3 pretrained_cfg
ORDERS = ("RGB", "RBG", "GRB", "GBR", "BRG", "BGR")        # the 6 possible channel orders
PC = [f"p{i}" for i in range(10)]

# Accelerator: CUDA uses fp16 autocast + GradScaler, Intel XPU uses bf16 autocast (as in the original run), CPU fp32.
if torch.cuda.is_available():
    DEVICE, AMP_DTYPE = torch.device("cuda"), torch.float16
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    DEVICE, AMP_DTYPE = torch.device("xpu"), torch.bfloat16
else:
    DEVICE, AMP_DTYPE = torch.device("cpu"), None
torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

def device_name():
    if DEVICE.type == "cuda": return torch.cuda.get_device_name(0)
    if DEVICE.type == "xpu": return torch.xpu.get_device_name(0)
    return platform.processor() or "cpu"

print(f"member      : {MEMBER['name']}  ({MEMBER['backbone']}, view={MEMBER['view']})")
print(f"python/torch: {platform.python_version()} / {torch.__version__}")
print(f"device      : {DEVICE} - {device_name()}  autocast={AMP_DTYPE}")
print(f"data        : {DATA}")
print(f"fit seed    : {FIT_SEED}  run_fit={RUN_FIT}  micro_batch={MICRO_BATCH}  test subset={SUBSET}  smoke={SMOKE}")

# %% [markdown]
# ## 2. Data
#
# **Training population.** The official training set has 4,328 labelled 256×256 RGB images. Our data-cleaning
# notebooks (see `00_data_preparation.ipynb`) remove corrupted/unusable images and keep **2,979 approved
# images** (`final_train.csv`). The final fit uses all of them.
#
# **Development split.** Model selection used a *strict* group-aware split of the clean images: folds 1–4
# (2,104 images, 2,097 near-duplicate safety groups, a group never crosses folds); fold 0 was sealed.

# %%
train_pop = pd.read_csv(INPUTS / "final_train.csv")      # id, label, fold, group
labels_all = pd.read_csv(DATA / "train.csv").set_index("id")
assert len(train_pop) == 2979 and train_pop.id.is_unique
assert (labels_all.loc[train_pop.id, "label"].to_numpy() == train_pop.label.to_numpy()).all(), "labels must match train.csv"
template = pd.read_csv(DATA / "sample_submission.csv")
assert len(template) == 14736

if SMOKE:
    train_pop = train_pop.head(64)
    WORK = WORK.with_name(WORK.name + "_smoke"); WORK.mkdir(exist_ok=True)
print("final training population:", len(train_pop), "images", "(SMOKE TEST SUBSET)" if SMOKE else "")
print("class counts:", np.bincount(train_pop.label, minlength=10).tolist())

# %% [markdown]
# **Input view.** <<VIEW_DOC>>
#
# **Augmentation / TTA.** Galaxy morphology does not depend on orientation, so the dihedral group D4
# (4 rotations × optional mirror) is a label-preserving transformation. Training draws a random view per
# image; at test time the softmax outputs of the 8 views are averaged.

# %%
# Log-polar sampling grid: rows = radius log-spaced from 1.5 px to 128 px, columns = angle 0..2*pi.
_r = 1.5 * (128 / 1.5) ** (np.arange(224) / 223)
_t = 2 * np.pi * np.arange(224) / 224
_LPY = 127.5 + _r[:, None] * np.sin(_t)[None]
_LPX = 127.5 + _r[:, None] * np.cos(_t)[None]

def to_view(img):
    """256x256x3 uint8 -> 224x224x3 uint8 network input (cartesian bicubic resize or log-polar resample)."""
    if MEMBER["view"] == "logpolar":
        a = img.astype(np.float32)
        out = np.stack([map_coordinates(a[..., c], [_LPY, _LPX], order=1, mode="nearest") for c in range(3)], -1)
        return out.clip(0, 255).round().astype(np.uint8)
    return np.asarray(Image.fromarray(np.ascontiguousarray(img)).resize((224, 224), Image.Resampling.BICUBIC))

def d4(x, v):
    """Apply view v to a batch x (N,C,H,W).
    cartesian: v in 0..7 = rot90^(v%4), mirrored if v>=4.
    log-polar: v < 8  = TTA view: angle shift (v%4)*56 columns (=90 deg), angle flip if v>=4;
               v >= 8 = training view: any circular angle shift (v-8)%224, flip if (v-8)>=224."""
    if MEMBER["view"] == "logpolar":
        if v < 8: shift, flip = (v % 4) * 56, v >= 4
        else: shift, flip = (v - 8) % 224, (v - 8) >= 224
        x = torch.roll(x, shift, 3)
        return torch.flip(x, (3,)) if flip else x
    x = torch.rot90(x, v % 4, (2, 3))
    return torch.flip(x, (3,)) if v >= 4 else x

def random_views(rng, n):
    """Random training views: 8 dihedral views (cartesian) or 448 shift/flip views (log-polar)."""
    return 8 + rng.integers(0, 448, n) if MEMBER["view"] == "logpolar" else rng.integers(0, 8, n)

def read_images(ids, folder):
    out = np.empty((len(ids), 256, 256, 3), np.uint8)
    for i, id_ in enumerate(ids):
        with Image.open(folder / f"{id_}.png") as im:
            out[i] = np.asarray(im.convert("RGB"))
    return out

def input_batch(pixels, views):
    """uint8 views (N,224,224,3) -> normalised float tensor on DEVICE, each image in its own view."""
    x = torch.from_numpy(pixels).permute(0, 3, 1, 2).float().div_(255)
    x = (x - torch.tensor(MEAN)[None, :, None, None]) / torch.tensor(STD)[None, :, None, None]
    out = torch.empty_like(x)
    for v in np.unique(views):
        idx = np.flatnonzero(views == v)
        out[idx] = d4(x[idx], int(v))
    return out.contiguous().to(DEVICE)

t0 = time.time()
train_pixels = np.stack([to_view(im) for im in read_images(train_pop.id, DATA / "train")])
train_y = train_pop.label.to_numpy()
print("training tensor:", train_pixels.shape, train_pixels.dtype, f"({time.time() - t0:.0f}s to load + transform)")

# A look at the input view for one image of each class.
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for c, ax in enumerate(axes.flat):
    ax.axis("off")
    if (train_y == c).any():
        ax.imshow(train_pixels[np.flatnonzero(train_y == c)[0]]); ax.set_title(f"class {c}")
fig.suptitle(f"{MEMBER['name']}: {MEMBER['view']} input view"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 3. Model
#
# DINOv3 <<BACKBONE_LONG>> (self-supervised on LVD-1689M, public weights `<<WEIGHTS_FILE>>`) is the
# backbone. The implementation below is a dependency-free ConvNeXt with the same parameter names as `timm`,
# so the public weights load with `strict=True`.
#
# **Head:** global average pooling → the backbone's LayerNorm → Linear(width, 256) → GELU → Dropout(0.3) →
# Linear(256, 10).
#
# **Fine-tuning ("D2_full"):** all layers are trained, with layer-wise learning rates:
# 2e-5 for the stem and stages 0–2, 5e-5 for the last stage and the final norm, 1e-3 for the new head.
# This recipe was selected over partial fine-tuning, adapters and LoRA on the strict development folds (see report).

# %%
class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over channels of an NCHW tensor."""
    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias, self.eps).permute(0, 3, 1, 2)

class Mlp(nn.Module):
    def __init__(self, d):
        super().__init__(); self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

class Block(nn.Module):
    """ConvNeXt block: 7x7 depthwise conv -> LayerNorm -> MLP (x4) -> layer scale -> residual."""
    def __init__(self, d):
        super().__init__()
        self.conv_dw = nn.Conv2d(d, d, 7, padding=3, groups=d)
        self.norm = nn.LayerNorm(d, eps=1e-6)
        self.mlp = Mlp(d)
        self.gamma = nn.Parameter(torch.full((d,), 1e-6))
    def forward(self, x):
        y = self.conv_dw(x).permute(0, 2, 3, 1)
        y = self.mlp(self.norm(y)) * self.gamma
        return x + y.permute(0, 3, 1, 2)

class Stage(nn.Module):
    def __init__(self, cin, cout, depth):
        super().__init__()
        self.downsample = nn.Identity() if cin == cout else nn.Sequential(LayerNorm2d(cin, eps=1e-6), nn.Conv2d(cin, cout, 2, 2))
        self.blocks = nn.Sequential(*[Block(cout) for _ in range(depth)])
    def forward(self, x):
        return self.blocks(self.downsample(x))

def read_safetensors(path):
    """Minimal reader for the .safetensors format (avoids an extra dependency)."""
    import struct
    raw = open(path, "rb").read(); n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8 + n]); body = memoryview(raw)[8 + n:]
    dtypes = {"F32": np.float32, "F16": np.float16}
    return {k: torch.from_numpy(np.frombuffer(body[v["data_offsets"][0]:v["data_offsets"][1]], dtype=dtypes[v["dtype"]])
                                .reshape(v["shape"]).copy()).float()
            for k, v in head.items() if k != "__metadata__"}

class GalaxyConvNeXt(nn.Module):
    def __init__(self, depths, dims, pretrained=None):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, dims[0], 4, 4), LayerNorm2d(dims[0], eps=1e-6))
        self.stages = nn.Sequential(*[Stage(i, o, d) for i, o, d in zip((dims[0],) + dims[:-1], dims, depths)])
        self.head_norm = LayerNorm2d(dims[-1], eps=1e-6)
        if pretrained is not None:  # public DINOv3 weights, timm naming: head.norm.* -> head_norm.*
            sd = {k.replace("head.norm.", "head_norm."): v for k, v in read_safetensors(pretrained).items()}
            missing, unexpected = self.load_state_dict(sd, strict=False)
            assert not unexpected and not missing, (missing, unexpected)
        # new classification head (initialised after the backbone, from the seeded torch RNG)
        self.head = nn.Sequential(nn.Linear(dims[-1], 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 10))

    def forward(self, x):
        with torch.autocast(x.device.type, dtype=AMP_DTYPE) if AMP_DTYPE is not None else contextlib.nullcontext():
            z = self.stages(self.stem(x)).mean((2, 3), keepdim=True)  # global average pooling
            return self.head(self.head_norm(z).flatten(1)).float()

    def parameter_groups(self):
        early = [*self.stem.parameters(), *self.stages[0].parameters(), *self.stages[1].parameters(), *self.stages[2].parameters()]
        return [dict(params=early, lr=LR_EARLY),
                dict(params=[*self.stages[3].parameters(), *self.head_norm.parameters()], lr=LR_LATE),
                dict(params=list(self.head.parameters()), lr=LR_HEAD)]

def build_net(pretrained=True):
    return GalaxyConvNeXt(tuple(MEMBER["depths"]), tuple(MEMBER["dims"]), WEIGHTS / MEMBER["weights_file"] if pretrained else None)

_probe = build_net(pretrained=False)
print(f"{MEMBER['backbone']}: {sum(p.numel() for p in _probe.parameters()) / 1e6:.1f} M parameters "
      f"(head {sum(p.numel() for p in _probe.head.parameters()):,})")
print("output shape for a 2-image batch:", tuple(_probe(torch.zeros(2, 3, 224, 224)).shape)); del _probe

# %% [markdown]
# ## 4. Final fit (executed here)
#
# Recipe: AdamW (weight decay 0.05), batch 32, 12 epochs, 1 epoch of linear warm-up then cosine decay
# (scheduler stepped per batch), cross-entropy, random D4 view per image, 2,979 images
# → 94 updates/epoch, 1,128 updates in total. The data order and views come from a NumPy generator
# seeded with the run seed; torch is seeded for the head initialisation and dropout.
#
# The original submitted fits of this member ran on an Intel Arc GPU (bf16) with seeds <<ORIG_SEEDS>>.
# This notebook re-runs the fit for seed <<FIT_SEED>>. Bit-exact equality is not expected (different
# accelerator/kernels); Section 6 measures how closely the predictions agree.

# %%
def fit(seed):
    ckpt = WORK / f"final_s{seed}.pt"
    if not RUN_FIT and ckpt.exists():
        print("reusing", ckpt); return torch.load(ckpt, map_location="cpu", weights_only=True)["history"]
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = build_net().to(DEVICE)
    opt = torch.optim.AdamW(net.parameter_groups(), weight_decay=WEIGHT_DECAY)
    steps = math.ceil(len(train_y) / BATCH); total = steps * EPOCHS
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / steps if s < steps else .5 * (1 + math.cos(math.pi * (s - steps) / (total - steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    history = []
    for epoch in range(EPOCHS):
        net.train(); t = time.time(); running = 0.; order = rng.permutation(len(train_y))
        for j in range(0, len(order), BATCH):
            idx = order[j:j + BATCH]; views = random_views(rng, len(idx))
            opt.zero_grad(set_to_none=True)
            for k in range(0, len(idx), MICRO_BATCH):  # gradient accumulation if MICRO_BATCH < BATCH
                sub = slice(k, k + MICRO_BATCH)
                loss = F.cross_entropy(net(input_batch(train_pixels[idx[sub]], views[sub])),
                                       torch.from_numpy(train_y[idx[sub]]).to(DEVICE))
                assert torch.isfinite(loss), "non-finite loss"
                scaler.scale(loss * len(idx[sub]) / len(idx)).backward()
                running += loss.item() * len(idx[sub])
            scaler.step(opt); scaler.update(); sched.step()
        history.append(dict(epoch=epoch + 1, loss=running / len(order), lr_head=opt.param_groups[2]["lr"], seconds=time.time() - t))
        print(f"epoch {epoch + 1:2d}/{EPOCHS}  train loss {history[-1]['loss']:.4f}  ({history[-1]['seconds']:.0f}s)", flush=True)
    assert SMOKE or sched.last_epoch == total == 1128
    torch.save(dict(model={k: v.cpu() for k, v in net.state_dict().items()}, history=history, seed=seed,
                    device=device_name(), torch=str(torch.__version__)), ckpt)
    print("saved", ckpt)
    return history

history = fit(FIT_SEED)
plt.figure(figsize=(5, 3)); plt.plot([h["epoch"] for h in history], [h["loss"] for h in history], "o-")
plt.xlabel("epoch"); plt.ylabel("training cross-entropy"); plt.title(f"final fit, seed {FIT_SEED}"); plt.grid(alpha=.3); plt.show()

# %% [markdown]
# ## 5. Local performance: strict 4-fold OOF
#
# The final fit has no held-out data by design (it uses every approved image). The performance of the
# recipe is estimated with the **strict development protocol**: for each fold k in 1–4, the same recipe is
# trained on the other three folds and predicts fold k (8-view TTA). Concatenating the four folds gives one
# out-of-fold prediction for each of the 2,104 development images. These fold models were trained on
# Kaggle T4 GPUs (fp16) with seeds <<OOF_SEEDS>>; their fold predictions are loaded and scored here.
#
# Metric: **weighted F1**, the official competition metric.

# %%
def load_oof(arm, seed):
    parts = [pd.read_csv(OOF_DIR / f"{arm}_s{seed}" / f"fold{k}.csv") for k in (1, 2, 3, 4)]
    return pd.concat(parts).set_index("id").sort_index()

oof = {s: load_oof(MEMBER["oof_arm"], s) for s in MEMBER["oof_seeds"]}
ref_ids = oof[MEMBER["oof_seeds"][0]].index
y_dev = oof[MEMBER["oof_seeds"][0]].loc[ref_ids, "label"].to_numpy()
assert len(ref_ids) == 2104 and sorted(set(oof[MEMBER["oof_seeds"][0]].fold)) == [1, 2, 3, 4]

def wf1(y, p): return f1_score(y, p.argmax(1), average="weighted")

rows = []
for s, d in oof.items():
    p = d.loc[ref_ids, PC].to_numpy()
    rows.append(dict(seed=s, **{f"fold {k}": wf1(y_dev[d.loc[ref_ids, 'fold'].to_numpy() == k],
                                                  p[d.loc[ref_ids, 'fold'].to_numpy() == k]) for k in (1, 2, 3, 4)},
                     weighted_F1=wf1(y_dev, p), accuracy=(p.argmax(1) == y_dev).mean()))
bag = np.mean([d.loc[ref_ids, PC].to_numpy() for d in oof.values()], 0)
rows.append(dict(seed="bag (mean of seeds)", weighted_F1=wf1(y_dev, bag), accuracy=(bag.argmax(1) == y_dev).mean()))
table = pd.DataFrame(rows).set_index("seed")
print(f"{MEMBER['name']} strict OOF (n = {len(y_dev)})")
print(table.round(4).to_string())
print(f"\nseed-to-seed std of weighted F1: {table.weighted_F1.iloc[:-1].std():.4f}")

# %%
print(classification_report(y_dev, bag.argmax(1), digits=3))
cm = confusion_matrix(y_dev, bag.argmax(1), normalize="true")
plt.figure(figsize=(5.5, 4.5)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
for i in range(10):
    for j in range(10):
        if cm[i, j] >= .05: plt.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.xlabel("predicted"); plt.ylabel("true"); plt.title(f"{MEMBER['name']} OOF bag, row-normalised"); plt.xticks(range(10)); plt.yticks(range(10)); plt.show()

# %% [markdown]
# ## 6. Test inference
#
# **Selective RGB-order correction.** Part of the test set has its colour channels permuted (a corruption
# not present in the clean training images). `00_data_preparation.ipynb` fits a small logistic-regression
# *channel-order detector* on 27 colour statistics of the 2,979 training images (each shown in all 6 channel
# orders). For a test image, if the detector is confident (max posterior ≥ 0.8) that the order is **not**
# RGB, we run the network on all 6 re-orderings and average the corrected predictions weighted by the
# detector posterior ("soft marginalisation"), with a confidence-weighted average over the 8 TTA views.
# Every other image gets the plain 8-view D4 TTA average. On the full test set 4,522 of 14,736 images are
# selected.
#
# The checks run on a fixed random subset of test images (seed 2026) to keep the runtime reasonable:
# * **A**: the original submitted checkpoint (seed <<REF_SEED>>) is re-run with this notebook's code and compared
#   with the member probabilities that went into the submissions (expected: equal up to float rounding);
# * **B**: the model trained in Section 4 is compared with the submitted model (agreement of predicted labels).

# %%
rgb_model = json.loads((INPUTS / "rgb_order_model.json").read_text())

def color_features(img):
    """27 channel statistics of a 256x256 RGB image (border/centre quantiles, edge texture, channel covariance)."""
    a = img[::4, ::4].astype(np.float32) / 255.
    edge = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[8:-8, :8].reshape(-1, 3), a[8:-8, -8:].reshape(-1, 3)])
    centre = a[16:48, 16:48].reshape(-1, 3)
    dx = (a[:, 1:] - a[:, :-1]).reshape(-1, 3)
    cov = np.cov(dx.T)
    return np.concatenate([np.quantile(edge, [.1, .5, .9], axis=0).ravel(), np.quantile(centre, [.1, .5, .9, .99], axis=0).ravel(),
                           dx.std(0), cov[np.triu_indices(3, 1)]])

def order_posterior(images):
    x = np.stack([color_features(im) for im in images])
    z = ((x - rgb_model["mean"]) / rgb_model["scale"]) @ np.asarray(rgb_model["coef"]).T + rgb_model["intercept"]
    z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)

def permute(images, order): return images[..., ["RGB".index(c) for c in order]]
def inverse(order): return "".join("RGB"[order.index(c)] for c in "RGB")

@torch.inference_mode()
def view_probs(net, images):
    """Softmax of the 8 TTA views: (N, 8, 10)."""
    px = np.stack([to_view(im) for im in images])
    return np.stack([net(input_batch(px, np.full(len(px), v))).softmax(-1).float().cpu().numpy() for v in range(8)], 1)

def predict_test(net, images, batch=32):
    """Selective soft RGB marginalisation + TTA, as used for the submitted member probabilities."""
    post = order_posterior(images)
    selected = (post.max(1) >= .8) & (post.argmax(1) != 0)
    out = np.zeros((len(images), 10))
    for kind, idx in (("ordinary", np.flatnonzero(~selected)), ("selective", np.flatnonzero(selected))):
        for j in range(0, len(idx), batch):
            ii = idx[j:j + batch]; imgs = images[ii]
            if kind == "ordinary":
                out[ii] = view_probs(net, imgs).mean(1)
            else:
                bank = np.stack([view_probs(net, permute(imgs, o)) for o in ORDERS], 1)          # (n, 6, 8, 10)
                corrected = bank[:, [ORDERS.index(inverse(c)) for c in ORDERS]]                 # undo each hypothesis
                soft = np.einsum("bo,bovc->bvc", post[ii], corrected)                           # posterior-weighted
                w = .5 + .5 * soft.max(-1)                                                      # confidence weights
                out[ii] = (w[..., None] * soft).sum(1) / w.sum(1)[:, None]
    return out, selected

rng = np.random.default_rng(2026)
subset_ids = template.id.to_numpy()[np.sort(rng.choice(len(template), SUBSET, replace=False))]
test_images = read_images(subset_ids, DATA / "test")
print("test subset:", test_images.shape)

def load_trained(path):
    net = build_net(pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    missing, unexpected = net.load_state_dict(state, strict=False)
    assert not unexpected and not missing, (missing, unexpected)
    return net.to(DEVICE).eval()

t = time.time()
p_new, selected = predict_test(load_trained(WORK / f"final_s{FIT_SEED}.pt"), test_images)
print(f"retrained model (seed {FIT_SEED}): {time.time() - t:.0f}s, RGB-corrected images in subset: {selected.sum()} / {len(selected)}")
pd.DataFrame(p_new, columns=PC).assign(id=subset_ids)[["id", *PC]].to_csv(WORK / f"test_subset_s{FIT_SEED}.csv", index=False)

# %%
if REF is None:
    print("AN2DL_REF not set: reproduction check skipped.")
else:
    ref_dir = REF / MEMBER["ref_folder"]
    t = time.time()
    p_orig, _ = predict_test(load_trained(ref_dir / f"training_s{MEMBER['ref_seed']}" / "final.pt"), test_images)
    submitted = pd.read_csv(ref_dir / f"d2_s{MEMBER['ref_seed']}_probabilities.csv").set_index("id").loc[subset_ids, PC].to_numpy()
    print(f"[A] original checkpoint s{MEMBER['ref_seed']} re-run here ({time.time() - t:.0f}s) vs submitted member probabilities:")
    print(f"    max |dp| = {np.abs(p_orig - submitted).max():.2e}   label agreement = {(p_orig.argmax(1) == submitted.argmax(1)).mean():.4f}")
    print(f"[B] model trained in this notebook (s{FIT_SEED}) vs submitted member (s{MEMBER['ref_seed']}):")
    print(f"    label agreement = {(p_new.argmax(1) == submitted.argmax(1)).mean():.4f}   mean |dp| = {np.abs(p_new - submitted).mean():.4f}")
    bag = np.mean([pd.read_csv(ref_dir / f"d2_s{s}_probabilities.csv").set_index("id").loc[subset_ids, PC].to_numpy()
                   for s in MEMBER["orig_seeds"]], 0)
    print(f"    vs the submitted {len(MEMBER['orig_seeds'])}-seed bag: label agreement = {(p_new.argmax(1) == bag.argmax(1)).mean():.4f}")
    other = [s for s in MEMBER["orig_seeds"] if s != MEMBER["ref_seed"]]
    if other:
        q = pd.read_csv(ref_dir / f"d2_s{other[0]}_probabilities.csv").set_index("id").loc[subset_ids, PC].to_numpy()
        print(f"    reference: two submitted seeds (s{MEMBER['ref_seed']} vs s{other[0]}) agree on {(q.argmax(1) == submitted.argmax(1)).mean():.4f}")

# %% [markdown]
# ## Summary
#
# <<SUMMARY>>
