# %% [markdown]
# # 08 — Benchmarks and figures for the report
#
# **Al Dente Layers — AN2DL Challenge 2026/27.** This notebook computes the analyses quoted in the report and
# writes every report figure as a vector PDF (`docs/report/figures/`, or `AN2DL_FIGURES`). It uses only stored
# predictions; nothing is trained here:
#
# * the strict out-of-fold (OOF) probabilities of every final member (2,104 development images, folds 1–4);
# * the member test probabilities used by the two submissions;
# * the team's Kaggle submission history (`inputs/kaggle_submissions.csv`, exported with
#   `kaggle competitions submissions an2dl2627 --csv` on 6 Dec 2026), the only source of public-leaderboard scores.
#
# Sections:
# 1. offline vs public leaderboard: how far can our validation be trusted;
# 2. development path;
# 3. ensemble weight sweep with nested selection;
# 4. leave-one-member-out ablation;
# 5. seed bagging;
# 6. per-class F1 and error overlap between members;
# 7. calibration;
# 8. paired bootstrap comparisons;
# 9. test-set behaviour on channel-permuted images;
# 10. data figure for the pre-processing section.

# %%
import itertools, os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import confusion_matrix, f1_score
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path.cwd()
DATA = Path(os.environ.get("AN2DL_DATA", HERE / "../../data")).resolve()
ENS = Path(os.environ.get("AN2DL_ENS", HERE / "../../outputs/ens")).resolve()
INPUTS = Path(os.environ.get("AN2DL_INPUTS", HERE / "inputs")).resolve()
FIG = Path(os.environ.get("AN2DL_FIGURES", HERE / "../../docs/report/figures")).resolve(); FIG.mkdir(parents=True, exist_ok=True)
PC = [f"p{i}" for i in range(10)]
CLASSES = ["0 Spaghetti", "1 Gemelli", "2 Gnocchi", "3 Ravioli", "4 Penne", "5 Fusilli sbarra",
           "6 Fusilli stretti", "7 Riccioli", "8 Linguine", "9 Lasagna"]

# Figure style: small vector figures that drop into a LaTeX column (3.4 in) or the full width (7 in).
# Three categorical hues at most per chart, recessive grid, text in neutral inks, direct labels where useful.
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#b5b5b5", "#191919", "#666666"
mpl.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": .6, "axes.axisbelow": True, "lines.linewidth": 2,
                     "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight", "pdf.fonttype": 42})
COL, WIDE = 3.4, 7.0

def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=200); plt.show()
    print("saved", FIG / f"{name}.pdf")

# %% [markdown]
# ## Inputs: OOF probabilities of every member (same loading code as notebook 07)

# %%
hp6_oof = pd.read_csv(ENS / "oof" / "hp6_s42" / "probabilities.csv").set_index("id").sort_index()
dev_ids, y, group = hp6_oof.index, hp6_oof.label.to_numpy(), hp6_oof.group.to_numpy()
fold = hp6_oof.fold.to_numpy()

def oof_seed(arm, seed):
    d = pd.concat([pd.read_csv(ENS / "oof" / f"{arm}_s{seed}" / f"fold{k}.csv") for k in (1, 2, 3, 4)]).set_index("id")
    assert (d.loc[dev_ids, "label"].to_numpy() == y).all()
    return d.loc[dev_ids, PC].to_numpy()

SEEDS = {"LP": ("lp", (42, 43, 44)), "B": ("cnb", (42, 43)), "L": ("cnl", (42, 43, 44)), "LPL": ("lpl", (42, 43, 44)),
         "ViT-L": ("vitl", (42, 43, 44)), "ctl": ("ctl", (42, 43, 44))}
PER_SEED = {"HP6": {42: hp6_oof.loc[dev_ids, PC].to_numpy()}}
PER_SEED.update({k: {s: oof_seed(arm, s) for s in seeds} for k, (arm, seeds) in SEEDS.items()})
OOF = {k: np.mean(list(v.values()), 0) for k, v in PER_SEED.items()}
wf1 = lambda p, idx=slice(None): f1_score(y[idx], p[idx].argmax(1), average="weighted")

def s_next_12(o, w=.35): return w * o["HP6"] + (1 - w) * (o["LP"] + o["B"] + o["L"] + o["LPL"]) / 4
def w6(o, w=.35): return w * (o["HP6"] + o["ViT-L"]) / 2 + (1 - w) * (o["LP"] + o["B"] + o["L"]) / 3
FINALS = {"S-next-12": s_next_12, "W6-ViTL14": w6}
for k, f in FINALS.items(): print(f"{k}: strict OOF weighted F1 {wf1(f(OOF)):.4f}")

# %% [markdown]
# ## 1. Offline vs public leaderboard
#
# Every submission whose recipe can be scored on the strict OOF protocol. Ensembles whose members are all stored
# are **recomputed** here; for older single models and ensembles whose fold predictions were not kept, the strict OOF
# score is the one **recorded** in the submission description at upload time (marked with a different symbol).

# %%
subs = pd.read_csv(INPUTS / "kaggle_submissions.csv", parse_dates=["date"]).set_index("ref")
recomputed = {
    58984202: ("HP6", OOF["HP6"]),
    59211509: ("10c", .35 * OOF["HP6"] + .65 * (OOF["LP"] + OOF["B"] + OOF["L"]) / 3),
    59236759: ("11c", .35 * OOF["HP6"] + .65 * (OOF["LP"] + OOF["B"] + OOF["LPL"]) / 3),
    59236761: ("S-next-12", s_next_12(OOF)),
    59360323: ("13b", .35 * (OOF["HP6"] + OOF["ctl"]) / 2 + .65 * (OOF["LP"] + OOF["B"] + OOF["L"]) / 3),
    59417659: ("W6-ViTL14", w6(OOF)),
}
recorded = {59049841: ("ConvNeXt-T", .8111), 59052630: ("HP6+ConvNeXt-T", .8267), 59152033: ("S-next-7", .8367),
            59203031: ("S-next-9d", .8466)}
rows = [dict(ref=r, name=n, oof=wf1(p), source="recomputed") for r, (n, p) in recomputed.items()]
rows += [dict(ref=r, name=n, oof=v, source="recorded") for r, (n, v) in recorded.items()]
lb = pd.DataFrame(rows).set_index("ref").join(subs[["fileName", "date", "publicScore"]]).sort_values("date")
lb["gap"] = lb.publicScore - lb.oof
print(lb.to_string(formatters={"oof": "{:.4f}".format, "publicScore": "{:.4f}".format, "gap": "{:+.4f}".format}))
r, rho = pearsonr(lb.oof, lb.publicScore)[0], spearmanr(lb.oof, lb.publicScore)[0]
top = lb[lb.oof >= .849]
print(f"\nall {len(lb)} submissions: Pearson r = {r:.3f}, Spearman = {rho:.2f}; public - OOF gap mean {lb.gap.mean():+.4f} "
      f"(min {lb.gap.min():+.4f}, max {lb.gap.max():+.4f})")
print(f"top {len(top)} candidates (OOF >= 0.849): OOF range {top.oof.min():.4f}-{top.oof.max():.4f}, "
      f"public range {top.publicScore.min():.4f}-{top.publicScore.max():.4f}, Spearman = {spearmanr(top.oof, top.publicScore)[0]:.2f}")

# Rough noise of the public score (size of the public split unknown: show 30% and 50% of the 14,736 images).
err = 1 - (s_next_12(OOF).argmax(1) == y).mean()
a, b = (f(OOF) for f in FINALS.values())
for frac in (.3, .5):
    n = 14736 * frac
    print(f"public split {frac:.0%}: SE of one score ~ {np.sqrt(err * (1 - err) / n):.4f}; "
          f"SE of the difference of the two finals (329 differing test labels) ~ {np.sqrt(329 * frac) / n:.4f}")

# %%
fig, ax = plt.subplots(figsize=(COL, 2.9))
lo, hi = .80, .875
ax.plot([lo, hi], [lo, hi], color=GREY, lw=1, ls="--"); ax.text(.858, .853, "public = OOF", color=INK2, fontsize=6.5, rotation=33)
ax.plot([lo, hi], [lo + lb.gap.mean(), hi + lb.gap.mean()], color=BLUE, lw=1, alpha=.5)
for src, marker in (("recomputed", "o"), ("recorded", "s")):
    d = lb[lb.source == src]
    ax.scatter(d.oof, d.publicScore, s=28, marker=marker, color=BLUE if src == "recomputed" else "white",
               edgecolor=BLUE, linewidth=1.4, zorder=3, label=f"strict OOF {src}")
for _, row in lb.iterrows():
    if row["name"] in ("HP6", "ConvNeXt-T", "HP6+ConvNeXt-T", "S-next-7", "S-next-9d"):
        ax.annotate(row["name"], (row.oof, row.publicScore), xytext=(5, -3), textcoords="offset points", fontsize=6.5, color=INK2)
ax.annotate("5 final candidates", (top.oof.mean(), top.publicScore.max()), xytext=(-62, 4), textcoords="offset points",
            fontsize=6.5, color=INK2)
ax.set(xlim=(lo, .86), ylim=(.815, .875), xlabel="strict OOF weighted F1 (2,104 images)", ylabel="public leaderboard")
ax.set_title(f"Offline vs public: r = {r:.2f}, public = OOF {lb.gap.mean():+.3f} on average", loc="left")
ax.legend(loc="lower right")
save(fig, "fig_oof_vs_public")

# %% [markdown]
# **Reading.** The strict OOF score orders the big steps correctly and is consistently ~0.015 *below* the public
# score: the final fits use all 2,979 images (each fold model sees ~1,580) and are seed-bagged. Inside the cluster
# of final candidates the differences (≤ 0.004) are smaller than the noise of either measurement, so neither ranking
# is meaningful there.

# %% [markdown]
# ## 2. Development path (all 50 team submissions)

# %%
fig, ax = plt.subplots(figsize=(WIDE, 2.5))
s = subs.sort_values("date")
best = s.publicScore.cummax()
ax.scatter(s.date, s.publicScore, s=12, color=GREY, zorder=2, label="submission")
ax.step(s.date, best, where="post", color=BLUE, label="best so far")
# (submission ref, label, label position as (date, score), horizontal alignment)
milestones = [(58854342, "features + HGB", ("2026-11-25 08:00", .575), "left"),
              (58857907, "CNN from scratch", ("2026-11-25 08:00", .645), "left"),
              (58903302, "EfficientNetV2-S", ("2026-11-26 00:00", .70), "left"),
              (58908394, "DINOv2 ViT-B, 2 blocks", ("2026-11-26 08:00", .76), "left"),
              (58984202, "HP6 (6 blocks)", ("2026-11-27 00:00", .885), "center"),
              (59111202, "+ DINOv3 ConvNeXt-T", ("2026-11-28 18:00", .905), "center"),
              (59125866, "channel-order fix", ("2026-11-29 18:00", .79), "center"),
              (59152033, "5-seed bag", ("2026-11-30 12:00", .815), "center"),
              (59203031, "+ ConvNeXt-B, -L", ("2026-12-01 00:00", .885), "center"),
              (59211509, "log-polar view", ("2026-12-02 06:00", .79), "left"),
              (59236761, "S-next-12", ("2026-12-02 18:00", .905), "center"),
              (59417659, "W6-ViTL14", ("2026-12-05 12:00", .905), "center")]
for ref, label, (when, score), ha in milestones:
    row = subs.loc[ref]
    ax.annotate(label, (row.date, row.publicScore), xytext=(pd.Timestamp(when), score), textcoords="data", fontsize=6.3,
                color=INK2, ha=ha, va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=.6, shrinkA=1, shrinkB=2))
ax.set(ylim=(.54, .92), ylabel="public weighted F1"); ax.legend(loc="lower right")
ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%d %b"))
ax.set_title("Public leaderboard over the challenge (team submissions)", loc="left")
save(fig, "fig_development_path")

# %% [markdown]
# ## 3. How much does the slot weight matter? Weight sweep and nested selection
#
# Both finals give the ViT slot weight w = 0.35 and the ConvNeXt slot 1 − w. Below, w is swept on the strict OOF.
# *Nested* selection picks w on 3 folds and scores it on the 4th, which is what an honest estimate of "tuning w"
# looks like.

# %%
W = np.round(np.arange(0, 1.0001, .05), 2)
sweep = pd.DataFrame({k: [wf1(f(OOF, w)) for w in W] for k, f in FINALS.items()}, index=W)
print(sweep.loc[[0, .2, .3, .35, .4, .5, 1.0]].to_string(float_format="{:.4f}".format))
for k, f in FINALS.items():
    picks, pred = [], np.zeros_like(y)
    for k_out in (1, 2, 3, 4):
        tr, te = fold != k_out, fold == k_out
        w_best = W[np.argmax([wf1(f(OOF, w), tr) for w in W])]; picks.append(w_best)
        pred[te] = f(OOF, w_best)[te].argmax(1)
    print(f"{k}: best w on all OOF {sweep[k].idxmax():.2f} ({sweep[k].max():.4f}); nested picks {picks} -> "
          f"nested OOF {f1_score(y, pred, average='weighted'):.4f} vs fixed 0.35 {wf1(f(OOF)):.4f}")

fig, ax = plt.subplots(figsize=(COL, 2.3))
for (k, col), c in zip(sweep.items(), (BLUE, ORANGE)):
    ax.plot(W, col, color=c, label=k)
ax.axvline(.35, color=GREY, lw=1, ls="--"); ax.text(.37, sweep.values.max() + .001, "w = 0.35 (used)", fontsize=6.5, color=INK2)
ax.set(xlabel="weight of the ViT slot (1 − w on the ConvNeXt slot)", ylabel="strict OOF weighted F1")
ax.set_title("Ensemble weight sweep", loc="left"); ax.legend(loc="lower left")
save(fig, "fig_weight_sweep")

# %% [markdown]
# **Reading.** The ConvNeXt slot dominates. For S-next-12 the OOF curve is flat between w = 0 and 0.35 (0.8543 vs
# 0.8521): on the strict OOF, HP6 adds nothing measurable to the four ConvNeXt bags (see also Section 8). For W6,
# whose ViT slot also contains the stronger ViT-L, the ViT slot helps (0.8485 at w = 0 vs 0.8535 at 0.35).
# w = 0.35 was fixed by nested selection when the ConvNeXt slot held only ConvNeXt-T, and was then deliberately
# kept fixed. Re-tuning w on these folds would not be honest: nested selection of w scores *lower* than the
# fixed value (0.8494 vs 0.8521 and 0.8517 vs 0.8535), because the optimum moves from fold to fold.

# %% [markdown]
# ## 4. Leave-one-member-out
#
# Remove one member bag from its slot (the slot keeps its weight; if it becomes empty the other slot takes
# everything) and measure the change in strict OOF weighted F1.

# %%
SLOTS = {"S-next-12": (["HP6"], ["LP", "B", "L", "LPL"]), "W6-ViTL14": (["HP6", "ViT-L"], ["LP", "B", "L"])}
def slot_ensemble(vit, conv, w=.35):
    if not vit: return np.mean([OOF[m] for m in conv], 0)
    if not conv: return np.mean([OOF[m] for m in vit], 0)
    return w * np.mean([OOF[m] for m in vit], 0) + (1 - w) * np.mean([OOF[m] for m in conv], 0)
loo = []
for name, (vit, conv) in SLOTS.items():
    full = wf1(slot_ensemble(vit, conv))
    for m in vit + conv:
        p = slot_ensemble([v for v in vit if v != m], [c for c in conv if c != m])
        loo.append(dict(ensemble=name, removed=m, oof=wf1(p), delta=wf1(p) - full))
loo = pd.DataFrame(loo)
print(loo.to_string(index=False, formatters={"oof": "{:.4f}".format, "delta": "{:+.4f}".format}))

fig, axes = plt.subplots(1, 2, figsize=(WIDE, 1.9), sharex=True)
for ax, (name, d) in zip(axes, loo.groupby("ensemble", sort=False)):
    d = d.sort_values("delta")
    ax.barh(d.removed, d.delta, color=BLUE, height=.55)
    for i, v in enumerate(d.delta):
        ax.text(v + (.0003 if v > 0 else -.0003), i, f"{v:+.4f}", va="center", ha="left" if v > 0 else "right", fontsize=6.5, color=INK)
    ax.set_xlim(-.0105, .0045); ax.set_xticks([-.008, -.004, 0, .004])
    ax.axvline(0, color=INK2, lw=.8); ax.set_title(f"{name}: drop one member", loc="left"); ax.grid(axis="y", visible=False)
axes[0].set_xlabel("Δ strict OOF weighted F1"); axes[1].set_xlabel("Δ strict OOF weighted F1")
save(fig, "fig_leave_one_out")

# %% [markdown]
# ## 5. Seed bagging
#
# For every member with three seeds, the mean OOF weighted F1 of all bags of k seeds (k = 1, 2, 3); and the two
# finals built from a single seed (42) of every member versus the full seed bags.

# %%
bag_rows = []
for m in ("LP", "L", "LPL", "ViT-L"):
    seeds = list(PER_SEED[m])
    for k in (1, 2, 3):
        scores = [wf1(np.mean([PER_SEED[m][s] for s in c], 0)) for c in itertools.combinations(seeds, k)]
        bag_rows.append(dict(member=m, k=k, mean=np.mean(scores), min=np.min(scores), max=np.max(scores)))
bags = pd.DataFrame(bag_rows)
print(bags.pivot(index="member", columns="k", values="mean").to_string(float_format="{:.4f}".format))
single = {m: v[42] for m, v in PER_SEED.items()}
for k, f in FINALS.items():
    print(f"{k}: seed-42-only members {wf1(f(single)):.4f}  vs  full seed bags {wf1(f(OOF)):.4f}")

fig, ax = plt.subplots(figsize=(COL, 2.2))
for m, c in zip(("LP", "L", "LPL"), (BLUE, ORANGE, AQUA)):
    d = bags[bags.member == m]
    ax.plot(d.k, d["mean"], color=c, marker="o", ms=5)
    ax.text(3.08, d["mean"].iloc[-1], m, color=INK, fontsize=7, va="center")
ax.set(xticks=[1, 2, 3], xlim=(.9, 3.35), xlabel="seeds in the bag", ylabel="strict OOF weighted F1")
ax.set_title("Seed bagging (mean over all bags of k seeds)", loc="left")
save(fig, "fig_seed_bagging")

# %% [markdown]
# ## 6. Where do the models differ? Per-class F1 and error overlap

# %%
show = {"HP6": OOF["HP6"], "ViT-L": OOF["ViT-L"], "LP": OOF["LP"], "B": OOF["B"], "L": OOF["L"], "LPL": OOF["LPL"],
        "S-next-12": s_next_12(OOF), "W6-ViTL14": w6(OOF)}
pc = pd.DataFrame({k: f1_score(y, p.argmax(1), average=None) for k, p in show.items()}, index=CLASSES).T
pc["weighted"] = [wf1(p) for p in show.values()]
print(pc.to_string(float_format="{:.3f}".format))

fig, ax = plt.subplots(figsize=(WIDE, 2.4))
im = ax.imshow(pc.values, cmap="Blues", vmin=.4, vmax=1, aspect="auto")
for i in range(pc.shape[0]):
    for j in range(pc.shape[1]):
        v = pc.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > .8 else INK)
short = ["0\nSpaghetti", "1\nGemelli", "2\nGnocchi", "3\nRavioli", "4\nPenne", "5\nF. sbarra", "6\nF. stretti",
         "7\nRiccioli", "8\nLinguine", "9\nLasagna", "weighted"]
ax.set_xticks(range(pc.shape[1]), short, fontsize=6.5)
ax.set_yticks(range(pc.shape[0]), pc.index); ax.grid(False); ax.axhline(5.5, color="white", lw=2)
ax.set_title("Per-class F1 on the strict OOF (members above the line, final ensembles below)", loc="left")
save(fig, "fig_per_class_f1")

# Error overlap: Jaccard index of the error sets of two members (1 = they fail on exactly the same images).
names = ["HP6", "ViT-L", "LP", "B", "L", "LPL"]
errs = {k: OOF[k].argmax(1) != y for k in names}
jac = pd.DataFrame([[(errs[a] & errs[b]).sum() / (errs[a] | errs[b]).sum() for b in names] for a in names], index=names, columns=names)
print("\nJaccard overlap of OOF error sets:"); print(jac.to_string(float_format="{:.2f}".format))
fig, ax = plt.subplots(figsize=(COL, 2.6))
ax.imshow(np.where(np.eye(len(names), dtype=bool), np.nan, jac.values), cmap="Blues", vmin=.3, vmax=.9)
for i in range(len(names)):
    for j in range(len(names)):
        if i != j: v = jac.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > .7 else INK)
ax.set_xticks(range(len(names)), names); ax.set_yticks(range(len(names)), names); ax.grid(False)
ax.set_title("Error overlap between members (Jaccard)", loc="left")
save(fig, "fig_error_overlap")
all_wrong = np.all([errs[k] for k in names], 0)
print(f"images misclassified by all six members: {all_wrong.sum()} "
      f"(of {(s_next_12(OOF).argmax(1) != y).sum()} S-next-12 errors); their labels: {np.bincount(y[all_wrong], minlength=10).tolist()}")

# %%
cm = confusion_matrix(y, s_next_12(OOF).argmax(1), normalize="true")
fig, ax = plt.subplots(figsize=(COL, 3.0))
ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
for i in range(10):
    for j in range(10):
        if cm[i, j] >= .03: ax.text(j, i, f"{cm[i, j]:.2f}"[1:] if cm[i, j] < 1 else "1", ha="center", va="center",
                                    fontsize=6, color="white" if cm[i, j] > .6 else INK)
ax.set_xticks(range(10)); ax.set_yticks(range(10), CLASSES, fontsize=6.3); ax.grid(False)
ax.set(xlabel="predicted class", title="S-next-12, strict OOF confusion (row-normalised)")
save(fig, "fig_confusion_snext12")
top_conf = sorted(((cm[i, j], CLASSES[i], CLASSES[j]) for i in range(10) for j in range(10) if i != j), reverse=True)[:6]
print("largest confusions (share of the true class):", [(t, p, round(v, 3)) for v, t, p in top_conf])

# %% [markdown]
# ## 7. Calibration
#
# Expected calibration error (ECE, 15 equal-width confidence bins) of each member and of the ensembles. The
# report uses this only descriptively: no member or ensemble was calibrated after training.

# %%
def ece(p, bins=15):
    conf, hit = p.max(1), (p.argmax(1) == y)
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    return sum(abs(conf[idx == b].mean() - hit[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())
cal = pd.Series({k: ece(p) for k, p in show.items()}, name="ECE")
print(cal.to_string(float_format="{:.4f}".format))

fig, ax = plt.subplots(figsize=(COL, 2.5))
edges = np.linspace(0, 1, 11)
for k, c in (("HP6", ORANGE), ("L", AQUA), ("S-next-12", BLUE)):
    p = show[k]; conf, hit = p.max(1), p.argmax(1) == y; idx = np.clip(np.digitize(conf, edges) - 1, 0, 9)
    xs = [conf[idx == b].mean() for b in range(10) if (idx == b).sum() >= 10]
    ys = [hit[idx == b].mean() for b in range(10) if (idx == b).sum() >= 10]
    ax.plot(xs, ys, marker="o", ms=4, color=c, label=f"{k} (ECE {cal[k]:.3f})")
ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
ax.set(xlim=(.2, 1), ylim=(.2, 1), xlabel="confidence (max probability)", ylabel="accuracy")
ax.set_title("Reliability on the strict OOF", loc="left"); ax.legend(loc="upper left")
save(fig, "fig_calibration")

# %% [markdown]
# ## 8. Paired bootstrap over safety groups
#
# Same procedure as notebook 07 (2,000 resamples of safety groups), extended to the main design steps.

# %%
groups = np.unique(group); members_of = {g: np.flatnonzero(group == g) for g in groups}
rng = np.random.default_rng(0)
resamples = [np.concatenate([members_of[g] for g in rng.choice(groups, len(groups))]) for _ in range(2000)]
def boot(p, q):
    pa, qa = p.argmax(1), q.argmax(1)
    d = np.array([f1_score(y[i], pa[i], average="weighted") - f1_score(y[i], qa[i], average="weighted") for i in resamples])
    return wf1(p) - wf1(q), *np.percentile(d, [2.5, 97.5]), (d > 0).mean()
tenc = .35 * OOF["HP6"] + .65 * (OOF["LP"] + OOF["B"] + OOF["L"]) / 3
thirteen_b = .35 * (OOF["HP6"] + OOF["ctl"]) / 2 + .65 * (OOF["LP"] + OOF["B"] + OOF["L"]) / 3
comparisons = [("ConvNeXt bag (LP,B,L,LPL) vs HP6", (OOF["LP"] + OOF["B"] + OOF["L"] + OOF["LPL"]) / 4, OOF["HP6"]),
               ("S-next-12 vs ConvNeXt bag alone", s_next_12(OOF), (OOF["LP"] + OOF["B"] + OOF["L"] + OOF["LPL"]) / 4),
               ("S-next-12 vs HP6", s_next_12(OOF), OOF["HP6"]),
               ("S-next-12 vs 10c (add LPL)", s_next_12(OOF), tenc),
               ("W6-ViTL14 vs 13b (ViT-B bag -> ViT-L)", w6(OOF), thirteen_b),
               ("W6-ViTL14 vs S-next-12", w6(OOF), s_next_12(OOF))]
bt = pd.DataFrame([dict(comparison=n, **dict(zip(("delta", "lo", "hi", "P"), boot(p, q)))) for n, p, q in comparisons])
print(bt.to_string(index=False, float_format="{:+.4f}".format))

fig, ax = plt.subplots(figsize=(COL, 2.2))
yy = np.arange(len(bt))[::-1]
ax.errorbar(bt.delta, yy, xerr=[bt.delta - bt.lo, bt.hi - bt.delta], fmt="o", color=BLUE, ms=4, capsize=2, lw=1.4)
ax.axvline(0, color=INK2, lw=.8)
ax.set_yticks(yy, bt.comparison, fontsize=6.5); ax.grid(axis="y", visible=False)
for v, yv, pr in zip(bt.hi, yy, bt.P): ax.text(v + .002, yv, f"P={pr:.2f}", va="center", fontsize=6, color=INK2)
ax.set(xlabel="Δ strict OOF weighted F1 (95% group-bootstrap CI)")
save(fig, "fig_bootstrap")

# %% [markdown]
# ## 9. Test set: images with permuted colour channels
#
# Notebook 00 flags 4,522 test images as channel-permuted (they are corrected inside each member). If the
# correction left them harder, the members would agree less and be less confident on them than on the other images.

# %%
ids = pd.read_csv(DATA / "sample_submission.csv").id
order = pd.read_csv(ENS / "test" / "test_rgb_order.csv").set_index("id").loc[ids, "order"].to_numpy()
flag = order != "RGB"
def test_probs(name): return pd.read_csv(ENS / "test" / f"{name}.csv").set_index("id").loc[ids, PC].to_numpy(np.float64)
T = {"HP6": test_probs("hp6"), "LP": np.mean([test_probs(f"final_lp_s{s}") for s in (42, 43, 44)], 0),
     "B": np.mean([test_probs(f"final_cnb_s{s}") for s in (42, 43)], 0),
     "L": np.mean([test_probs(f"final_cnl_s{s}") for s in (42, 43, 44)], 0),
     "LPL": np.mean([test_probs(f"final_lpl_s{s}") for s in (42, 43, 44)], 0)}
tid = pd.read_csv(ENS / "test" / "vitl" / "test_ids.csv").id
T["ViT-L"] = np.mean([pd.DataFrame(np.load(ENS / "test" / "vitl" / f"vitl_s{s}" / f"test_fold{k}.npy").astype(np.float64), index=tid).loc[ids].to_numpy()
                      for s in (42, 43, 44) for k in (1, 2, 3, 4)], 0)
pa, pb = s_next_12(T).argmax(1), w6(T).argmax(1)
conv = ((T["LP"] + T["B"] + T["L"] + T["LPL"]) / 4).argmax(1)
rows = []
for nm, m in (("RGB (as given)", ~flag), ("permuted, corrected", flag)):
    rows.append({"images": nm, "n": int(m.sum()), "HP6 vs ConvNeXt bag agree": (T["HP6"].argmax(1) == conv)[m].mean(),
                 "S-next-12 vs W6 agree": (pa == pb)[m].mean(), "mean max-prob S-next-12": s_next_12(T)[m].max(1).mean()})
print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))
print("-> the corrected images are not harder for the models: agreement and confidence are as high as on the other images")
train_prior = np.bincount(pd.read_csv(INPUTS / "final_train.csv").label, minlength=10) / 2979
dist = pd.DataFrame({"train (clean)": train_prior, "test pred. RGB": np.bincount(pa[~flag], minlength=10) / (~flag).sum(),
                     "test pred. permuted": np.bincount(pa[flag], minlength=10) / flag.sum()}, index=CLASSES)
print("\nclass shares, training labels vs S-next-12 test predictions:"); print(dist.to_string(float_format="{:.3f}".format))

# %% [markdown]
# ## 10. Data figure for the pre-processing section
#
# One example per removed category of the training archive and one channel-permuted test image before and after
# the correction (same selection rule as notebook 00, fixed seed).

# %%
ledger = pd.read_csv(INPUTS / "membership_ledger.csv")
lab = pd.read_csv(DATA / "train.csv").set_index("id").label
def read(folder, i):
    with Image.open(folder / f"{i}.png") as im: return np.asarray(im.convert("RGB"))
rng = np.random.default_rng(0)
panels = []
for cat, title in (("clean", "clean, kept"), ("grey_only", "grey copy, removed"), ("detected_overlay", "overlay, removed"), ("blank", "blank, removed")):
    i = rng.choice(ledger[ledger.disposition == cat].id.to_numpy()); panels.append((read(DATA / "train", i), f"{title}\n(label {lab[i]})"))
j = ids[np.flatnonzero(flag)[0]]; img = read(DATA / "test", j); o = order[np.flatnonzero(flag)[0]]
panels += [(img, f"test image\n(channels {o})"), (img[..., [o.index(c) for c in "RGB"]], "after correction\n(RGB)")]
fig, axes = plt.subplots(1, len(panels), figsize=(WIDE, 1.55))
for ax, (im, t) in zip(axes, panels):
    ax.imshow(im); ax.set_title(t, fontsize=6.5); ax.axis("off")
plt.subplots_adjust(wspace=.08)
save(fig, "fig_data_examples")
print("figures written:", sorted(p.name for p in FIG.glob("*.pdf")))
