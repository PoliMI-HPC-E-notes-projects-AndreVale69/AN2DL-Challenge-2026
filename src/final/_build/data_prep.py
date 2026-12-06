# %% [markdown]
# # 00 — Data preparation: clean population, strict split and channel-order detector
#
# **Al Dente Layers — AN2DL Challenge 2026/27.** Shared inputs of every model notebook:
#
# 1. **Clean training population** (2,979 of 4,328 images): which images were removed and why.
# 2. **Strict development split** (folds 1–4, 2,104 images): the validation protocol of the whole project.
# 3. **Channel-order detector**: a small logistic regression that recognises test images whose colour
#    channels were permuted, used by the selective RGB correction at inference time.
#
# The per-image cleaning decisions come from our corruption analysis and detection notebooks
# (`src/02_corruption_analysis.ipynb`, `src/03_corruption_detection.ipynb`) followed by a manual review of the
# uncertain cases. Here we load the resulting ledger, look at examples and check its consistency.

# %%
import json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

HERE = Path.cwd()
DATA = Path(os.environ.get("AN2DL_DATA", HERE / "../../data")).resolve()
INPUTS = Path(os.environ.get("AN2DL_INPUTS", HERE / "inputs")).resolve()
REF = Path(os.environ.get("AN2DL_REF", HERE / "../../outputs/ref")).resolve()      # optional stored scan, for comparison
ENS = Path(os.environ.get("AN2DL_ENS", HERE / "../../outputs/ens")).resolve()      # optional stored test channel orders
ORDERS = ("RGB", "RBG", "GRB", "GBR", "BRG", "BGR")

def read(folder, id_):
    with Image.open(folder / f"{id_}.png") as im:
        return np.asarray(im.convert("RGB"))

train = pd.read_csv(DATA / "train.csv")
print("official training set:", len(train), "images;  test set:", len(pd.read_csv(DATA / "sample_submission.csv")), "images")
print("class counts:", np.bincount(train.label, minlength=10).tolist())

# %% [markdown]
# ## 1. Clean training population
#
# The training archive contains systematic corruptions found during exploration:
# * **grey_only** — grey-looking images (brighter sky, more noise), which also carry unreliable labels;
# * **detected_overlay** — a pasted cartoon overlay on top of the galaxy;
# * a few borderline or blank images.
#
# On top of that, near-duplicate copies of the same galaxy ("acquisition families") that were given *different*
# labels were removed entirely (6 images), because at least one of the labels must be wrong.

# %%
ledger = pd.read_csv(INPUTS / "membership_ledger.csv")
final_train = pd.read_csv(INPUTS / "final_train.csv")
assert len(ledger) == len(train) and set(ledger.id) == set(train.id)
print(ledger.groupby("reason").size().sort_values(ascending=False).to_string())
included = ledger[ledger.included].id
assert set(included) == set(final_train.id) and len(final_train) == 2979
lab = train.set_index("id").label
assert (lab.loc[final_train.id].to_numpy() == final_train.label.to_numpy()).all()
print("\napproved population:", len(final_train), "images; class counts:", np.bincount(final_train.label, minlength=10).tolist())

# %%
cats = ["clean", "grey_only", "detected_overlay", "grey_plus_overlay_flag", "nongrey_borderline", "blank"]
fig, axes = plt.subplots(len(cats), 5, figsize=(11, 2.3 * len(cats)))
rng = np.random.default_rng(0)
for r, cat in enumerate(cats):
    pool = ledger[ledger.disposition == cat].id.to_numpy()
    pick = rng.choice(pool, min(5, len(pool)), replace=False)
    for c in range(5):
        ax = axes[r, c]; ax.axis("off")
        if c < len(pick):
            ax.imshow(read(DATA / "train", pick[c])); ax.set_title(f"{cat}\n{pick[c]} (y={lab[pick[c]]})", fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2. Strict development split
#
# All model selection used a **strict** split of the clean images into 5 folds built on *safety groups*
# (near-duplicates and their relatives are always in the same fold). Fold 0 was sealed for the whole project
# as an untouched hold-out. Folds 1–4 form the development set (2,104 images after also removing development
# images related to the sealed fold): every model is trained on 3 folds and evaluated on the 4th, giving one
# out-of-fold (OOF) prediction per development image. The *final* fits then use all 2,979 approved images
# (fold 0 included, without ever scoring it).

# %%
dev = pd.read_csv(INPUTS / "strict_development.csv")
assert len(dev) == 2104 and sorted(dev.fold.unique()) == [1, 2, 3, 4] and dev.groupby("group").fold.nunique().max() == 1
assert set(dev.id) <= set(final_train.id)
print("strict development:", len(dev), "images,", dev.group.nunique(), "safety groups (a group never crosses folds)")
print(pd.crosstab(dev.fold, dev.label).to_string())

# %% [markdown]
# ## 3. Channel-order detector
#
# About 30% of the test images have their R, G, B channels permuted. Galaxies have characteristic colour
# statistics (e.g. the relation between channels in the sky background and in the bright centre), so the order
# can be recognised from 27 simple statistics: channel quantiles of the border and of the centre, horizontal
# gradient spread per channel and the cross-channel gradient covariances.
#
# **Training data for free:** each clean training image is shown in all 6 channel orders, and the classifier
# learns to recognise which order it is looking at (multinomial logistic regression on standardised features).
# The fit below is deterministic. With this library build it lands within ~4e-2 of the stored parameters used by all
# notebooks (the solver stops at its tolerance at a slightly different point); section 4 checks that both detectors take
# the same decisions on the test set.

# %%
def color_features(img):
    a = img[::4, ::4].astype(np.float32) / 255.
    edge = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[8:-8, :8].reshape(-1, 3), a[8:-8, -8:].reshape(-1, 3)])
    centre = a[16:48, 16:48].reshape(-1, 3); dx = (a[:, 1:] - a[:, :-1]).reshape(-1, 3); cov = np.cov(dx.T)
    return np.concatenate([np.quantile(edge, [.1, .5, .9], axis=0).ravel(), np.quantile(centre, [.1, .5, .9, .99], axis=0).ravel(),
                           dx.std(0), cov[np.triu_indices(3, 1)]])

def permute(img, order): return img[..., ["RGB".index(c) for c in order]]

t = time.time()
images = [read(DATA / "train", i) for i in final_train.id]
X = np.stack([color_features(permute(im, o)) for im in images for o in ORDERS])
Y = np.tile(np.arange(6), len(images))
img_fold = np.repeat(final_train.fold.to_numpy(), 6)
print(f"features: {X.shape} ({time.time() - t:.0f}s)")

# Honest estimate first: fit on 4 of the 5 folds, test on the remaining one.
acc, flagged_ok = [], []
for f in range(5):
    tr, te = img_fold != f, img_fold == f
    sc = StandardScaler().fit(X[tr]); lr = LogisticRegression(C=1., max_iter=500, random_state=42).fit(sc.transform(X[tr]), Y[tr])
    post = lr.predict_proba(sc.transform(X[te])); acc.append((post.argmax(1) == Y[te]).mean())
    flag = (post.max(1) >= .8) & (post.argmax(1) != 0)
    flagged_ok.append((post.argmax(1)[flag] == Y[te][flag]).mean())
print(f"cross-validated order accuracy: {np.mean(acc):.4f} (per fold {np.round(acc, 4).tolist()})")
print(f"accuracy among images that would be corrected (max posterior >= 0.8, non-RGB): {np.mean(flagged_ok):.4f}")

# Final detector: all 2,979 images.
scaler = StandardScaler().fit(X); lr = LogisticRegression(C=1., max_iter=500, random_state=42).fit(scaler.transform(X), Y)
stored = json.loads((INPUTS / "rgb_order_model.json").read_text())
diff = max(np.abs(scaler.mean_ - stored["mean"]).max(), np.abs(scaler.scale_ - stored["scale"]).max(),
           np.abs(lr.coef_ - np.asarray(stored["coef"])).max(), np.abs(lr.intercept_ - stored["intercept"]).max())
print(f"refit vs stored detector: max |difference| of all parameters = {diff:.2e}")

# %% [markdown]
# ## 4. Scanning the test set
#
# Policy (validated on strict OOF before use): an image is *corrected* only if the detector is confident
# (max posterior ≥ 0.8) that its order is not RGB. Confident detections are then handled by the soft
# marginalisation over orders inside each model notebook.

# %%
test_ids = pd.read_csv(DATA / "sample_submission.csv").id.to_numpy()
t = time.time()
F_test = np.stack([color_features(read(DATA / "test", i)) for i in test_ids])
z = ((F_test - stored["mean"]) / stored["scale"]) @ np.asarray(stored["coef"]).T + stored["intercept"]
post = np.exp(z - z.max(1, keepdims=True)); post /= post.sum(1, keepdims=True)
selected = (post.max(1) >= .8) & (post.argmax(1) != 0)
print(f"scanned {len(test_ids)} test images in {time.time() - t:.0f}s; flagged as permuted: {selected.sum()}")
print("detected order among flagged images:", pd.Series(np.array(ORDERS)[post.argmax(1)[selected]]).value_counts().to_dict())
order = pd.DataFrame({"id": test_ids, "order": np.where(selected, np.array(ORDERS)[post.argmax(1)], "RGB")})
# The refit detector (this run) differs slightly in its parameters from the stored one (different library builds of
# the solver); what matters is whether it takes the same decisions on the test set:
post_refit = lr.predict_proba(scaler.transform(F_test))
sel_refit = (post_refit.max(1) >= .8) & (post_refit.argmax(1) != 0)
print(f"refit detector on the test set: flagged {sel_refit.sum()}, same flagged images: {(sel_refit == selected).mean():.4f}, "
      f"same detected order among flagged: {(post_refit.argmax(1) == post.argmax(1))[selected].mean():.4f}, "
      f"max |posterior difference| = {np.abs(post_refit - post).max():.2e}")
if (REF / "posterior_scan.npz").exists():
    with np.load(REF / "posterior_scan.npz") as a:
        print(f"vs stored scan: max |posterior difference| = {np.abs(a['posterior'] - post).max():.2e}, "
              f"same selection: {np.array_equal((a['posterior'].max(1) >= .8) & (a['posterior'].argmax(1) != 0), selected)}")
if (ENS / "test" / "test_rgb_order.csv").exists():
    s = pd.read_csv(ENS / "test" / "test_rgb_order.csv").set_index("id").loc[test_ids, "order"].to_numpy()
    print("vs stored per-image orders used by the ViT-L member: identical =", bool((s == order.order.to_numpy()).all()))

# %%
show = np.flatnonzero(selected)[:6]
fig, axes = plt.subplots(2, 6, figsize=(13, 4.6))
for k, i in enumerate(show):
    img = read(DATA / "test", test_ids[i]); o = ORDERS[post[i].argmax()]
    fixed = img[..., [o.index(c) for c in "RGB"]]          # put the channels back in R, G, B order
    axes[0, k].imshow(img); axes[0, k].set_title(f"{test_ids[i]}\nas given ({o}, p={post[i].max():.2f})", fontsize=7)
    axes[1, k].imshow(fixed); axes[1, k].set_title("corrected", fontsize=7)
    for ax in axes[:, k]: ax.axis("off")
plt.tight_layout(); plt.show()
