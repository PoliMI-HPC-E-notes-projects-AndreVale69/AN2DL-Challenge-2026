import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
M = "/home/andre/AN2DL-X58/outputs/runs/x58/wave6_morphology_recovery_20261127/metrics/"
modes = pd.read_csv("train_modes.csv")
P = [f"p{i}" for i in range(10)]

def load(f):
    d = pd.read_csv(M + f).merge(modes, on="id")
    d["pred"] = d[P].values.argmax(1); return d

print(open(M + "baseline_refit_identity.csv").readline()[:200])
# HP6 OOF errors by mode (within-class standardised)
h = load("hp6_strict_oof.csv")
print("\nHP6 strict OOF n", len(h), "wF1", round(f1_score(h.label, h.pred, average="weighted"), 4))
for m, g in h.groupby("mode"):
    print(m, len(g), "acc %.3f" % (g.pred == g.label).mean(), "wF1 %.3f" % f1_score(g.label, g.pred, average="weighted"))
# class-conditional: error rate by mode within classes (CMH-ish: pooled difference)
t = h.assign(err=h.pred != h.label).pivot_table(index="label", columns="mode", values="err", aggfunc="mean").round(2)
print(t)

# blur experiments: X58 baseline refit
for cond in ["identity", "blur_0.7", "blur_1.0", "blur_1.5"]:
    try:
        d = load(f"baseline_refit_{cond}.csv")
    except FileNotFoundError:
        continue
    out = [cond, len(d)]
    for m in "ABC":
        g = d[d["mode"] == m]
        out.append(f"{m}:{(g.pred == g.label).mean():.3f}")
    frac = np.bincount(d.pred, minlength=10) / len(d)
    out.append("predmix " + " ".join(f"{x*100:.0f}" for x in frac))
    print(*out)
idn = load("baseline_refit_identity.csv").set_index("id")
for cond in ["blur_0.7", "blur_1.0"]:
    b = load(f"baseline_refit_{cond}.csv").set_index("id").loc[idn.index]
    flips = pd.crosstab(idn.pred, b.pred)
    dP = (b[P].values - idn[P].values).mean(0)
    print(f"\n{cond}: mean change in class probability (x100):", " ".join(f"{i}:{x*100:+.1f}" for i, x in enumerate(dP)))
    for m in "ABC":
        s = idn["mode"] == m
        dPm = (b[P].values[s] - idn[P].values[s]).mean(0)
        print(f"  mode {m} n={s.sum()}  acc {(idn.pred[s]==idn.label[s]).mean():.3f}->{(b.pred[s]==b.label[s]).mean():.3f}", " ".join(f"{i}:{x*100:+.1f}" for i, x in enumerate(dPm)))
