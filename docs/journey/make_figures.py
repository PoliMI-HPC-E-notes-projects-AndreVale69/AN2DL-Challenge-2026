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
# Left-to-right stages. Members fan out from one vertical bus and merge into another, so no two arrows cross and no
# arrow passes over a box. Coordinates are in inches (1 data unit = 1 inch).
VIT_FC, VIT_EC, CNX_FC, CNX_EC = "#e3eefc", "#257de0", "#ddf5ee", "#00a383"
fig, ax = plt.subplots(figsize=(14.1, 6.0)); ax.set_xlim(0, 14.1); ax.set_ylim(-0.75, 5.3); ax.axis("off")

def box(x, yc, w, h, title, sub="", fc="#f4f4f4", ec=INK2, fs=8.5):
    """Rounded box centred vertically on yc, with a bold title line and an optional lighter subtitle."""
    ax.add_patch(FancyBboxPatch((x, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.09", fc=fc, ec=ec, lw=1.1, zorder=2))
    if sub:
        ax.text(x + w / 2, yc + 0.02, title, ha="center", va="bottom", fontsize=fs, fontweight="bold", zorder=3)
        ax.text(x + w / 2, yc - 0.02, sub, ha="center", va="top", fontsize=fs - 1, color=INK2, zorder=3, linespacing=1.25)
    else:
        ax.text(x + w / 2, yc, title, ha="center", va="center", fontsize=fs, fontweight="bold", zorder=3)

def line(xs, ys): ax.plot(xs, ys, color=INK2, lw=1.1, solid_capstyle="round", zorder=1)
def arrow(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), zorder=1,
                                       arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1, mutation_scale=9, shrinkA=0, shrinkB=0))

def panel(y0, y1, fc, ec, label):
    ax.add_patch(FancyBboxPatch((4.45, y0), 3.5, y1 - y0, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec,
                                lw=1, ls=(0, (4, 3)), alpha=0.55, zorder=0))
    ax.text(4.6, y1 - 0.1, label, ha="left", va="top", fontsize=8, color=ec, fontweight="bold")

# Stage headers.
for x, label in [(0.85, "INPUT"), (2.95, "PRE-PROCESSING"), (6.2, "SIX FINE-TUNED MEMBERS"), (9.5, "FAMILY AVERAGE"),
                 (11.65, "ENSEMBLE"), (13.3, "OUTPUT")]:
    ax.text(x, 5.25, label, ha="center", va="top", fontsize=7.5, color=INK2, fontweight="bold")

YMID = 2.45
box(0.15, YMID, 1.4, 1.0, "Test image", "256 × 256 RGB\n14,736 images")
box(1.95, YMID, 2.0, 1.25, "Channel-order check", "detects permuted RGB\nand averages over likely\norders (4,522 images)",
    fc="#fdeadf", ec=ORANGE)
arrow(1.55, YMID, 1.95, YMID)

vit = [("HP6", "ViT-B/14 · last 6 of 12 blocks", 4.2), ("ViT-L †", "ViT-L/14 · last 12 of 24 blocks", 3.5)]
cnx = [("LP", "ConvNeXt-T · log-polar input", 2.15), ("B", "ConvNeXt-B", 1.5), ("L", "ConvNeXt-L", 0.85),
       ("LPL ‡", "ConvNeXt-L · log-polar input", 0.2)]
panel(3.05, 4.95, VIT_FC, VIT_EC, "DINOv2 ViT · partial fine-tuning")
panel(-0.25, 2.8, CNX_FC, CNX_EC, "DINOv3 ConvNeXt · full fine-tuning")

XB_IN, XM, WM, XB_OUT = 4.2, 4.65, 3.1, 8.2          # input bus, member x and width, output bus
line([3.95, XB_IN], [YMID, YMID]); line([XB_IN, XB_IN], [cnx[-1][2], vit[0][2]])
for name, desc, y in vit + cnx:
    fc, ec = (VIT_FC, VIT_EC) if (name, desc, y) in vit else (CNX_FC, CNX_EC)
    arrow(XB_IN, y, XM, y)
    box(XM, y, WM, 0.48, "", fc="white", ec=ec)
    ax.text(XM + 0.12, y, name, ha="left", va="center", fontsize=8.5, fontweight="bold", zorder=3)
    ax.text(XM + 0.88, y, desc, ha="left", va="center", fontsize=7.8, zorder=3)
    line([XM + WM, XB_OUT], [y, y])

YV, YC = (vit[0][2] + vit[-1][2]) / 2, (cnx[0][2] + cnx[-1][2]) / 2
line([XB_OUT, XB_OUT], [vit[-1][2], vit[0][2]]); line([XB_OUT, XB_OUT], [cnx[-1][2], cnx[0][2]])
box(8.6, YV, 1.8, 0.95, "ViT average", "mean of the members'\nclass probabilities", fc=VIT_FC, ec=VIT_EC)
box(8.6, YC, 1.8, 0.95, "ConvNeXt average", "mean of the members'\nclass probabilities", fc=CNX_FC, ec=CNX_EC)
arrow(XB_OUT, YV, 8.6, YV); arrow(XB_OUT, YC, 8.6, YC)

box(10.95, YMID, 1.4, 1.15, "Weighted mix", "0.35 · ViT\n+ 0.65 · ConvNeXt")
for y0, w in [(YV, "× 0.35"), (YC, "× 0.65")]:
    up = y0 > YMID
    yin = YMID + (0.3 if up else -0.3)                          # where the arrow enters the mix box
    line([10.4, 10.65], [y0, y0]); line([10.65, 10.65], [y0, yin]); arrow(10.65, yin, 10.95, yin)
    ax.text(10.73, (y0 + yin) / 2 + (0.05 if up else -0.05), w, ha="left", va="center", fontsize=8, color=INK2, fontweight="bold")

box(12.7, YMID, 1.2, 1.0, "Submission", "arg max class\n→ CSV")
arrow(12.35, YMID, 12.7, YMID)

ax.text(0.15, -0.45, "Every member: test-time augmentation over rotated and mirrored views, probabilities averaged over a "
        "seed bag.     † only in W6-ViTL14 (public F1 0.8700)     ‡ only in S-next-12 (public F1 0.8685)",
        ha="left", va="center", fontsize=7.8, color=INK2)
ax.set_title("Final solution: two families of fine-tuned pretrained backbones, averaged per family, then mixed 35 / 65",
             loc="left", fontsize=11, pad=12)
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
