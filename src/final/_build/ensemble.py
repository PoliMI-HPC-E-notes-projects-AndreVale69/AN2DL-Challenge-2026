# %% [markdown]
# # Final ensembles: S-next-12 and W6-ViTL14
#
# **Al Dente Layers — AN2DL Challenge 2026/27.** This notebook combines the members trained in notebooks
# 01–06 into our two final submissions and evaluates them:
#
# | submission | formula | members |
# |---|---|---|
# | **S-next-12** | 0.35 · HP6 + 0.65 · mean(LP, B, L, LPL) | HP6 (1 model), LP (3 seeds), B (2), L (3), LPL (3) |
# | **W6-ViTL14** | 0.35 · mean(HP6, ViT-L) + 0.65 · mean(LP, B, L) | HP6, ViT-L (3 seeds × 4 fold models), LP, B, L |
#
# Each member "bag" is the mean of the softmax probabilities of its seeds; members are then averaged with fixed
# weights (probability averaging = soft voting). The foundation-model slot (ViT, global self-attention) has weight
# 0.35 and the convolutional slot (ConvNeXt variants, local inductive bias, including two log-polar views) 0.65:
# the families make different mistakes, which is what makes the ensemble work. The weight 0.35 was chosen with
# nested out-of-fold selection (fit on 3 folds, evaluate on the 4th) early in the project and then kept fixed.
#
# Sections: 1. inputs; 2. strict OOF of every member; 3. the road to the final ensembles (one change at a time);
# 4. statistical comparison; 5. rebuilding the two submitted CSV files exactly; 6. how much the submissions depend
# on the particular training run (re-trained members from notebooks 01–06).

# %%
import hashlib, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt

HERE = Path.cwd()
DATA = Path(os.environ.get("AN2DL_DATA", HERE / "../../data")).resolve()
ENS = Path(os.environ.get("AN2DL_ENS", HERE / "../../outputs/ens")).resolve()      # member OOF + test probabilities
SUBMITTED = Path(os.environ.get("AN2DL_SUBMITTED", HERE / "submissions")).resolve()  # the CSV files we submitted
FINAL = Path(os.environ.get("AN2DL_WORK", HERE / "../../outputs/final")).resolve()  # outputs of notebooks 01-06
PC = [f"p{i}" for i in range(10)]
ids = pd.read_csv(DATA / "sample_submission.csv").id
print("member inputs:", ENS)
print("OOF folders:", sorted(p.name for p in (ENS / "oof").iterdir()))

# %% [markdown]
# ## 1. Strict out-of-fold predictions of every member
#
# All OOF predictions refer to the same 2,104 strict development images (folds 1–4; fold 0 sealed). For each
# member and seed, fold k was predicted by a model trained on the other three folds with exactly the member's
# recipe (see the member notebooks). We use the same seeds as in the submissions.

# %%
hp6_oof = pd.read_csv(ENS / "oof" / "hp6_s42" / "probabilities.csv").set_index("id").sort_index()
dev_ids, y, fold, group = hp6_oof.index, hp6_oof.label.to_numpy(), hp6_oof.fold.to_numpy(), hp6_oof.group.to_numpy()

def oof_seed(arm, seed):
    d = pd.concat([pd.read_csv(ENS / "oof" / f"{arm}_s{seed}" / f"fold{k}.csv") for k in (1, 2, 3, 4)]).set_index("id")
    assert (d.loc[dev_ids, "label"].to_numpy() == y).all()
    return d.loc[dev_ids, PC].to_numpy()

SEEDS = {"LP": ("lp", (42, 43, 44)), "B": ("cnb", (42, 43)), "L": ("cnl", (42, 43, 44)), "LPL": ("lpl", (42, 43, 44)),
         "ViT-L": ("vitl", (42, 43, 44)), "ctl (ViT-B, TPU)": ("ctl", (42, 43, 44))}
OOF = {"HP6": hp6_oof.loc[dev_ids, PC].to_numpy()}
wf1 = lambda p, mask=slice(None): f1_score(y[mask], p[mask].argmax(1), average="weighted")
rows = [dict(member="HP6", backbone="DINOv2 ViT-B/14, last 6 blocks", seeds="42", per_seed=f"{wf1(OOF['HP6']):.4f}", bag=wf1(OOF["HP6"]))]
BACKBONE = {"LP": "DINOv3 ConvNeXt-T, log-polar", "B": "DINOv3 ConvNeXt-B", "L": "DINOv3 ConvNeXt-L", "LPL": "DINOv3 ConvNeXt-L, log-polar",
            "ViT-L": "DINOv2 ViT-L/14, last 12 blocks (D4 TTA)", "ctl (ViT-B, TPU)": "DINOv2 ViT-B/14 HP6 recipe on TPU"}
for name, (arm, seeds) in SEEDS.items():
    per = [oof_seed(arm, s) for s in seeds]; OOF[name] = np.mean(per, 0)
    rows.append(dict(member=name, backbone=BACKBONE[name], seeds=",".join(map(str, seeds)),
                     per_seed=" / ".join(f"{wf1(p):.4f}" for p in per), bag=wf1(OOF[name])))
members = pd.DataFrame(rows).set_index("member")
print("Strict OOF weighted F1 (n = 2,104)")
print(members.to_string(formatters={"bag": "{:.4f}".format}))

# %% [markdown]
# ## 2. The road to the final ensembles, one change at a time
#
# Each row changes **one** thing with respect to an earlier row. The OOF column is computed here; the public
# leaderboard column is the score Kaggle reported when the file was submitted (public split only; recorded in
# our research log). The public scores of the last five rows lie within about ±0.002 of each other, which is
# comparable to the noise of the public split, so the choice between them was made on strict OOF evidence.

# %%
H, LP, B, L, LPL, V, CTL = (OOF[k] for k in ("HP6", "LP", "B", "L", "LPL", "ViT-L", "ctl (ViT-B, TPU)"))
steps = [
    ("HP6 alone (best single model)",                    "—",                         H,                                   None),
    ("10c: 0.35 HP6 + 0.65 mean(LP, B, L)",              "add 3 ConvNeXt families",   .35 * H + .65 * (LP + B + L) / 3,    0.8688),
    ("S-next-12: 10c + LPL in the ConvNeXt slot",         "add log-polar ConvNeXt-L",  .35 * H + .65 * (LP + B + L + LPL) / 4, 0.8685),
    ("13b: 10c with HP slot = mean(HP6, ctl bag)",        "add 2nd ViT-B (TPU) bag",   .35 * (H + CTL) / 2 + .65 * (LP + B + L) / 3, 0.8698),
    ("W6-ViTL14: 13b with ctl bag -> ViT-L bag",          "swap ViT-B bag for ViT-L",  .35 * (H + V) / 2 + .65 * (LP + B + L) / 3, 0.8700),
]
road = pd.DataFrame([dict(step=s, change=c, OOF_weighted_F1=wf1(p), OOF_macro_F1=f1_score(y, p.argmax(1), average="macro"),
                          OOF_errors=int((p.argmax(1) != y).sum()), public_LB=lb) for s, c, p, lb in steps]).set_index("step")
print(road.to_string(formatters={"OOF_weighted_F1": "{:.4f}".format, "OOF_macro_F1": "{:.4f}".format,
                                 "public_LB": lambda v: "—" if pd.isna(v) else f"{v:.4f}"}))
ENSEMBLES = {"S-next-12": steps[2][2], "W6-ViTL14": steps[4][2]}

# %% [markdown]
# ## 3. Is the difference real? Paired bootstrap over safety groups
#
# Near-duplicate images share a *safety group*, so we resample groups (not images) with replacement, 2,000
# times, and look at the distribution of the weighted-F1 difference on the same resampled images.

# %%
def paired_bootstrap(p, q, reps=2000, seed=0):
    rng = np.random.default_rng(seed); groups = np.unique(group); members_of = {g: np.flatnonzero(group == g) for g in groups}
    deltas = []
    for _ in range(reps):
        idx = np.concatenate([members_of[g] for g in rng.choice(groups, len(groups))])
        deltas.append(f1_score(y[idx], p[idx].argmax(1), average="weighted") - f1_score(y[idx], q[idx].argmax(1), average="weighted"))
    d = np.array(deltas); return wf1(p) - wf1(q), np.percentile(d, [2.5, 97.5]), (d > 0).mean()

for name, p, q in (("S-next-12 vs 10c", steps[2][2], steps[1][2]), ("W6-ViTL14 vs 13b", steps[4][2], steps[3][2]),
                   ("W6-ViTL14 vs S-next-12", steps[4][2], steps[2][2]), ("S-next-12 vs HP6 alone", steps[2][2], H)):
    delta, ci, prob = paired_bootstrap(p, q)
    print(f"{name:25s} delta = {delta:+.4f}   95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]   P(delta > 0) = {prob:.2f}")

# %% [markdown]
# **Reading.** The ensemble is far better than any single model. The two final candidates are close to each other
# and to their parents: small OOF gains with bootstrap probabilities below our pre-declared promotion threshold
# (P ≥ 0.9 and Δ ≥ +0.003). This is why we submitted *two* different final candidates: one keeps the ViT slot
# made of ViT-B models and adds a log-polar ConvNeXt-L (S-next-12); the other replaces the second ViT-B bag by
# a larger ViT-L (W6-ViTL14).

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, (name, p) in zip(axes, ENSEMBLES.items()):
    cm = confusion_matrix(y, p.argmax(1), normalize="true"); ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if cm[i, j] >= .04: ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"{name}: OOF wF1 {wf1(p):.4f}"); ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_xticks(range(10)); ax.set_yticks(range(10))
plt.tight_layout(); plt.show()
print("Per-class report, S-next-12 (OOF):"); print(classification_report(y, ENSEMBLES["S-next-12"].argmax(1), digits=3))
print("Per-class report, W6-ViTL14 (OOF):"); print(classification_report(y, ENSEMBLES["W6-ViTL14"].argmax(1), digits=3))
shared = np.all([OOF[k].argmax(1) != y for k in ("HP6", "LP", "B", "L", "ctl (ViT-B, TPU)")], 0)
print(f"images misclassified by every member family of 13b: {shared.sum()} of {(steps[3][2].argmax(1) != y).sum()} 13b errors")

# %% [markdown]
# ## 4. Rebuilding the submitted files exactly
#
# The member test probabilities below were produced by the submitted checkpoints with the inference code shown in
# the member notebooks (each member notebook re-runs its submitted checkpoint on a test subset and reproduces these
# values). Combining them with the formulas above must give **byte-identical** submission files.

# %%
def test_probs(name):
    t = pd.read_csv(ENS / "test" / f"{name}.csv").set_index("id").loc[ids, PC].to_numpy(np.float64)
    assert t.shape == (14736, 10) and np.allclose(t.sum(1), 1, atol=1e-3); return t

def fold_ensemble(arm, seeds):
    """Mean over seeds and the 4 strict-fold models (rows stored in test_ids.csv order)."""
    tid = pd.read_csv(ENS / "test" / arm / "test_ids.csv").id
    return np.mean([pd.DataFrame(np.load(ENS / "test" / arm / f"{arm}_s{s}" / f"test_fold{k}.npy").astype(np.float64), index=tid).loc[ids].to_numpy()
                    for s in seeds for k in (1, 2, 3, 4)], 0)

T = {"HP6": test_probs("hp6"),
     "LP": np.mean([test_probs(f"final_lp_s{s}") for s in (42, 43, 44)], 0),
     "B": np.mean([test_probs(f"final_cnb_s{s}") for s in (42, 43)], 0),
     "L": np.mean([test_probs(f"final_cnl_s{s}") for s in (42, 43, 44)], 0),
     "LPL": np.mean([test_probs(f"final_lpl_s{s}") for s in (42, 43, 44)], 0),
     "ViT-L": fold_ensemble("vitl", (42, 43, 44))}
FORMULA = {"S-next-12": lambda t: .35 * t["HP6"] + .65 * (t["LP"] + t["B"] + t["L"] + t["LPL"]) / 4,
           "W6-ViTL14": lambda t: .35 * (t["HP6"] + t["ViT-L"]) / 2 + .65 * (t["LP"] + t["B"] + t["L"]) / 3}
FILES = {"S-next-12": "S-next-12.csv", "W6-ViTL14": "W6-ViTL14-D4-s42-44_ctl.csv"}

def as_csv(p): return pd.DataFrame({"id": ids, "label": p.argmax(1)}).to_csv(index=False, lineterminator="\n").encode()

out_dir = FINAL / "submissions"; out_dir.mkdir(parents=True, exist_ok=True)
for name, formula in FORMULA.items():
    p = formula(T); data = as_csv(p); (out_dir / FILES[name]).write_bytes(data)
    ours, theirs = hashlib.sha256(data).hexdigest(), hashlib.sha256((SUBMITTED / FILES[name]).read_bytes()).hexdigest()
    print(f"{name:10s} rebuilt sha256 {ours[:16]}…  submitted {theirs[:16]}…  identical: {ours == theirs}")
    print(f"           predicted class counts: {np.bincount(p.argmax(1), minlength=10).tolist()}")
a, b = (FORMULA[k](T).argmax(1) for k in FORMULA)
print(f"\nthe two final submissions agree on {(a == b).mean():.4f} of the 14,736 test images ({(a != b).sum()} differ)")

# %% [markdown]
# ## 5. Dependence on the training run: re-trained members
#
# Notebooks 01–06 re-ran the final fit of every member (seed 42; ViT-L: seed 42 fold models) and predicted a fixed
# random subset of 2,048 test images (seed 2026). Here the seed-42 model of each member is replaced by its
# re-trained twin (for HP6, the only model of its slot) and the ensembles are recomputed on that subset. The
# agreement with the submitted labels measures how much the final predictions depend on run-to-run noise
# (different GPU, non-deterministic kernels), as opposed to the design itself.

# %%
RETRAINED = {"HP6": "hp6_dinov2_vitb", "LP": "lp_convnext_t_logpolar", "B": "b_convnext_b", "L": "l_convnext_l", "LPL": "lpl_convnext_l_logpolar"}
avail = {k: FINAL / v / "test_subset_s42.csv" for k, v in RETRAINED.items() if (FINAL / v / "test_subset_s42.csv").exists()}
vitl_new = FINAL / "vitl" / "vitl_s42_test_d4.csv"
print("re-trained members available:", sorted(avail) + (["ViT-L"] if vitl_new.exists() else []))
if avail:
    sub_ids = pd.read_csv(next(iter(avail.values()))).id
    pos = pd.Index(ids).get_indexer(sub_ids)
    swapped = {k: v[pos].copy() for k, v in T.items()}
    seeds_of = {"LP": (42, 43, 44), "B": (42, 43), "L": (42, 43, 44), "LPL": (42, 43, 44)}
    file_of = {"LP": "final_lp", "B": "final_cnb", "L": "final_cnl", "LPL": "final_lpl"}
    for k, f in avail.items():
        new = pd.read_csv(f).set_index("id").loc[sub_ids, PC].to_numpy()
        if k == "HP6":
            swapped[k] = new
        else:
            others = [test_probs(f"{file_of[k]}_s{s}")[pos] for s in seeds_of[k] if s != 42]
            swapped[k] = np.mean([new, *others], 0)
    if vitl_new.exists():
        tid = pd.read_csv(ENS / "test" / "vitl" / "test_ids.csv").id
        old42 = np.mean([pd.DataFrame(np.load(ENS / "test" / "vitl" / "vitl_s42" / f"test_fold{k}.npy").astype(np.float64), index=tid).loc[ids].to_numpy()[pos] for k in (1, 2, 3, 4)], 0)
        new42 = pd.read_csv(vitl_new).set_index("id").loc[sub_ids, PC].to_numpy()
        swapped["ViT-L"] = swapped["ViT-L"] + (new42 - old42) / 3       # replace the seed-42 third of the bag
        print(f"ViT-L seed 42 fold ensemble, re-run vs submitted: label agreement {(new42.argmax(1) == old42.argmax(1)).mean():.4f}")
    for name, formula in FORMULA.items():
        sub = formula({k: v[pos] for k, v in T.items()}).argmax(1); new = formula(swapped).argmax(1)
        print(f"{name:10s}: labels with re-trained members vs submitted, on {len(pos)} test images: agreement {(sub == new).mean():.4f}")

# %% [markdown]
# ## Summary
#
# * Both final submissions are rebuilt byte-for-byte from the member probabilities (Section 4).
# * Strict OOF weighted F1 of every member and of every ensemble step is computed above (Sections 1–3); the
#   ensembles improve clearly over the best single model, while the last refinements are within noise.
# * Section 5 quantifies the run-to-run variability of the final predictions using the members re-trained in
#   notebooks 01–06.
