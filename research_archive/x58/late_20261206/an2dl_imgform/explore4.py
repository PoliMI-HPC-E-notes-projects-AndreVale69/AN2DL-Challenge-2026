import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
tr = pd.read_csv("train_noise_joined.csv"); te = pd.read_csv("test_noise.csv")
tr = tr[(~tr.grey) & (tr.overlay_decision == "clean") & (~tr.blank)]
for d in (tr, te):
    for c in "RGB":
        d[f"a1{c}"] = d[[f"acf{c}_01", f"acf{c}_10"]].mean(axis=1)
        d[f"a2{c}"] = d[[f"acf{c}_02", f"acf{c}_20"]].mean(axis=1)
    d["acf1"] = d[["a1R", "a1G", "a1B"]].mean(axis=1); d["acf2"] = d[["a2R", "a2G", "a2B"]].mean(axis=1)
    # channel-order-free spread of per-channel acf1 (permutation invariant)
    d["a1spread"] = d[["a1R", "a1G", "a1B"]].max(axis=1) - d[["a1R", "a1G", "a1B"]].min(axis=1)
    d["grey"] = d.sky > 50
te = te[~te.grey]
bins = np.arange(0.0, 0.92, 0.03)
ht, _ = np.histogram(tr.acf1, bins); hs, _ = np.histogram(te.acf1, bins)
print(f"acf1 bin   train%  test%   (clean train n={len(tr)}, non-grey test n={len(te)})")
for b, x, y in zip(bins, ht / len(tr) * 100, hs / len(te) * 100):
    print(f"{b:5.2f}  {x:6.1f} {y:6.1f}  {'#'*int(x)}|{'*'*int(y)}")
print("\n2D (acf1 x acf2) medians train vs test per acf1 bin")
for lo in (0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7):
    a = tr[(tr.acf1 >= lo) & (tr.acf1 < lo + .05)]; b = te[(te.acf1 >= lo) & (te.acf1 < lo + .05)]
    print(f"{lo:.2f}: train n={len(a):4d} acf2={a.acf2.median():+.3f} spread={a.a1spread.median():.3f} | test n={len(b):5d} acf2={b.acf2.median():+.3f} spread={b.a1spread.median():.3f}")
te.to_csv("test_noise_feat.csv", index=False); tr.to_csv("train_clean_feat.csv", index=False)
