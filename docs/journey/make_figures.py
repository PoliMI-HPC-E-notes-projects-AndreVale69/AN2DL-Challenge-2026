"""Explanatory pictures for docs/PROJECT_JOURNEY.md.

Run from the repository root:  uv run --locked --no-sync python docs/journey/make_figures.py
Reads the competition images in data/ and the committed inputs in src/final/inputs/; writes PNGs to docs/journey/img/.
The log-polar grid is the one used by the LP/LPL members (src/final/_build/convnext_member.py).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[2]
DATA, INPUTS, OUT = ROOT / "data", ROOT / "src/final/inputs", ROOT / "docs/journey/img"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, BLUE, ORANGE, AQUA, GREY = "#191919", "#666666", "#257de0", "#f47230", "#00b894", "#b5b5b5"
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.edgecolor": INK2, "savefig.bbox": "tight", "figure.dpi": 150})
NAMES = ["Spaghetti\n(disturbed)", "Gemelli\n(pair)", "Gnocchi\n(round smooth)", "Ravioli\n(in between)", "Penne\n(cigar)",
         "Fusilli sbarra\n(barred spiral)", "Fusilli stretti\n(tight spiral)", "Riccioli\n(loose spiral)", "Linguine\n(edge-on)",
         "Lasagna\n(edge-on + bulge)"]

def img(i, folder="train"):
    with Image.open(DATA / folder / f"{i}.png") as im:
        return np.asarray(im.convert("RGB"))

def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150); plt.close(fig); print("wrote", OUT / f"{name}.png")

# 1. Two examples per class ------------------------------------------------------------------------------------
EXAMPLES = [("00864", "02981"), ("01964", "04309"), ("00709", "04320"), ("01521", "03374"), ("01482", "02568"),
            ("02025", "00951"), ("02395", "03684"), ("03491", "00766"), ("02384", "01493"), ("00460", "02361")]
LABEL = pd.read_csv(INPUTS / "final_train.csv").set_index("id").label
for c, pair in enumerate(EXAMPLES):  # every example must really carry its class label
    assert all(LABEL[f"train_{n}"] == c for n in pair), (c, pair)
fig, axes = plt.subplots(2, 10, figsize=(13, 3.4))
fig.subplots_adjust(left=0.01, right=0.99)
for c, pair in enumerate(EXAMPLES):
    for r, n in enumerate(pair):
        ax = axes[r, c]; ax.imshow(img(f"train_{n}")); ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(f"{c} {NAMES[c]}", fontsize=7.5)
fig.suptitle("The ten classes: two clean training images each", x=.01, ha="left", fontsize=10)
save(fig, "classes")

# 2. Grey copies: clean original vs its grey copy, with the labels as given --------------------------------------
ledger = pd.read_csv(INPUTS / "membership_ledger.csv")
lab = pd.read_csv(DATA / "train.csv").set_index("id").label
fam = ledger.groupby("acquisition_family")
pairs = []
for _, g in fam:
    clean, grey = g[g.disposition == "clean"], g[g.disposition == "grey_only"]
    if len(clean) == 1 and len(grey) >= 1 and lab[clean.id.iloc[0]] in (2, 3, 5, 6):
        pairs.append((clean.id.iloc[0], grey.id.iloc[0]))
rng = np.random.default_rng(3)
pick = [pairs[k] for k in rng.choice(len(pairs), 4, replace=False)]
fig, axes = plt.subplots(2, 4, figsize=(8.4, 4.6))
fig.subplots_adjust(left=0.01, right=0.99)
for k, (c, g) in enumerate(pick):
    for r, (i, kind) in enumerate(((c, "clean original"), (g, "grey copy"))):
        ax = axes[r, k]; ax.imshow(img(i)); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{kind}\nlabel {lab[i]}", fontsize=8, color=INK if r == 0 else ORANGE)
fig.suptitle("Grey copies: same galaxy, brighter and noisier, label swapped (2↔3, 5↔6). We removed them.", x=.01, ha="left", fontsize=9.5)
save(fig, "grey_copies")

# 3. The 8 dihedral (D4) views ----------------------------------------------------------------------------------
g = img("train_02025")
views = [np.rot90(g, k) for k in range(4)] + [np.fliplr(np.rot90(g, k)) for k in range(4)]
fig, axes = plt.subplots(1, 8, figsize=(12, 1.9))
fig.subplots_adjust(left=0.01, right=0.99)
titles = ["original", "rotated 90°", "180°", "270°", "mirrored", "mirror + 90°", "mirror + 180°", "mirror + 270°"]
for ax, v, t in zip(axes, views, titles):
    ax.imshow(v); ax.set_title(t, fontsize=8); ax.axis("off")
fig.suptitle("D4 views: all are the same galaxy (no 'up' in the sky). Used as training augmentation and averaged at test time.",
             x=.01, ha="left", fontsize=9.5, y=1.08)
save(fig, "d4_views")

# 4. Channel orders ---------------------------------------------------------------------------------------------
orders = ("RGB", "RBG", "GRB", "GBR", "BRG", "BGR")
fig, axes = plt.subplots(1, 6, figsize=(9.5, 2.0))
fig.subplots_adjust(left=0.01, right=0.99)
for ax, o in zip(axes, orders):
    ax.imshow(g[..., ["RGB".index(ch) for ch in o]]); ax.axis("off")
    ax.set_title(o + (" (correct)" if o == "RGB" else ""), fontsize=8.5, color=INK if o == "RGB" else ORANGE)
fig.suptitle("The same galaxy in the 6 possible channel orders. About 30% of the test images arrive in a wrong order;\n"
             "a small detector recognises the order from colour statistics and the models correct for it.",
             x=.01, ha="left", fontsize=9.5, y=1.16)
save(fig, "channel_orders")

# 5. Log-polar view -----------------------------------------------------------------------------------------------
r = 1.5 * (128 / 1.5) ** (np.arange(224) / 223)
t = 2 * np.pi * np.arange(224) / 224
LPY, LPX = 127.5 + r[:, None] * np.sin(t)[None], 127.5 + r[:, None] * np.cos(t)[None]
def logpolar(a):
    a = a.astype(np.float32)
    return np.stack([map_coordinates(a[..., c], [LPY, LPX], order=1, mode="nearest") for c in range(3)], -1).clip(0, 255).astype(np.uint8)
fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
for row, (n, name) in enumerate((("02395", "class 6, tight spiral"), ("03491", "class 7, loose spiral"))):
    assert LABEL[f"train_{n}"] == int(name[6]); a = img(f"train_{n}"); a90 = np.rot90(a)
    for col, (im, title) in enumerate(((a, f"{name}"), (logpolar(a), "its log-polar view"),
                                        (a90, "same galaxy rotated 90°"), (logpolar(a90), "log-polar of the rotated one"))):
        ax = axes[row, col]; ax.imshow(im, origin="upper"); ax.set_title(title, fontsize=8.5); ax.set_xticks([]); ax.set_yticks([])
        if col in (1, 3):
            ax.set_xlabel("angle 0° → 360°", fontsize=7.5, color=INK2); ax.set_ylabel("distance from centre\n(log scale, 1.5 → 128 px)", fontsize=7, color=INK2)
fig.suptitle("Log-polar view (members LP and LPL): a rotation becomes a sideways shift, spiral arms become slanted streaks\n"
             "(their slope tells how tightly the arms wind)", x=.01, ha="left", fontsize=9.5, y=1.02)
plt.tight_layout()
save(fig, "logpolar")

# 6. Final pipeline diagram ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 4.6); ax.axis("off")
def box(x, y, w, h, text, fc, ec=INK2, fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")
def arrow(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
box(0.1, 1.7, 1.5, 1.2, "test image\n256×256", "#f2f2f2")
box(1.95, 1.7, 1.7, 1.2, "channel-order\ndetector\n(fix ~30% of images)", "#fde3d6")
arrow(1.6, 2.3, 1.95, 2.3)
vit = [("HP6  DINOv2 ViT-B\n6 blocks tuned", 3.5), ("ViT-L  DINOv2 ViT-L\n(W6 only)", 2.75)]
conv = [("LP  ConvNeXt-T\nlog-polar", 1.85), ("B  ConvNeXt-B", 1.25), ("L  ConvNeXt-L", 0.65), ("LPL  ConvNeXt-L\nlog-polar (S-next-12 only)", 0.05)]
for text, y in vit:
    box(4.1, y, 2.3, 0.6, text, "#dbe9fb", fs=7.5); arrow(3.65, 2.3, 4.1, y + 0.3)
for text, y in conv:
    box(4.1, y, 2.3, 0.55, text, "#d6f3ec", fs=7.5); arrow(3.65, 2.3, 4.1, y + 0.27)
box(6.9, 2.75, 1.6, 1.35, "ViT slot\nmean of its\nmembers\n× 0.35", "#dbe9fb", bold=True)
box(6.9, 0.35, 1.6, 1.6, "ConvNeXt slot\nmean of its\nmembers\n× 0.65", "#d6f3ec", bold=True)
for _, y in vit: arrow(6.4, y + 0.3, 6.9, 3.4)
for _, y in conv: arrow(6.4, y + 0.27, 6.9, 1.15)
box(8.95, 1.7, 1.0, 1.2, "sum of\nprobabilities\n→ most\nlikely class", "#f2f2f2")
arrow(8.5, 3.4, 8.95, 2.5); arrow(8.5, 1.15, 8.95, 2.1)
box(10.15, 1.95, 0.8, 0.7, "CSV", "#f2f2f2", bold=True); arrow(9.95, 2.3, 10.15, 2.3)
ax.text(4.1, 4.35, "every member: rotated/mirrored views averaged (TTA), seed bag", fontsize=7.5, color=INK2)
ax.set_title("The final solution: two families of pretrained networks, each probability-averaged, then mixed 35 / 65",
             loc="left", fontsize=10)
save(fig, "pipeline")

# 7. Members and finals, strict OOF -----------------------------------------------------------------------------------
scores = [("HP6 (DINOv2 ViT-B)", .8161), ("ViT-L (DINOv2 ViT-L)", .8229), ("B (ConvNeXt-B)", .8339), ("LP (ConvNeXt-T, log-polar)", .8382),
          ("L (ConvNeXt-L)", .8408), ("LPL (ConvNeXt-L, log-polar)", .8417), ("S-next-12 (final)", .8521), ("W6-ViTL14 (final)", .8535)]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
y = np.arange(len(scores))[::-1]
for yy, (n, s) in zip(y, scores):
    final = "final" in n
    ax.barh(yy, s - .80, left=.80, height=.55, color=BLUE if final else GREY)
    ax.text(s + .001, yy, f"{s:.4f}", va="center", fontsize=7.5)
ax.set_yticks(y, [n for n, _ in scores], fontsize=8); ax.set_xlim(.80, .862)
ax.set_xlabel("strict out-of-fold weighted F1 (2,104 images)")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#e6e6e6", lw=.6); ax.set_axisbelow(True)
ax.set_title("Each member alone (grey) vs the two final ensembles (blue)", loc="left", fontsize=9.5)
save(fig, "members_vs_finals")
