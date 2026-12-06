import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency
d = pd.read_csv("train_noise_joined.csv")
def mode(a): return np.where(a < 0.235, "A", np.where(a < 0.415, "B", "C"))
d["mode"] = mode(d.acf1)
clean = d[(~d.grey) & (d.overlay_decision == "clean") & (~d.blank)].copy()
ct = pd.crosstab(clean.label, clean["mode"], margins=True)
print(ct); print((pd.crosstab(clean.label, clean["mode"], normalize="index") * 100).round(1))
print("chi2 p", chi2_contingency(pd.crosstab(clean.label, clean["mode"]))[1])
print("\nmode medians:")
cols = ["acf1", "acf2", "acf3", "fine_mid", "noise_R", "noise_G", "noise_B", "sky", "r50", "r90", "area", "flux"]
print(clean.groupby("mode")[cols].median().round(3).T)
print("\nper-channel acf1 by mode")
for c in "RGB":
    clean[f"a1{c}"] = clean[[f"acf{c}_01", f"acf{c}_10"]].mean(axis=1)
print(clean.groupby("mode")[["a1R", "a1G", "a1B"]].median().round(3))
print("\nmode by fold (clean):"); print(pd.crosstab(clean.fold, clean["mode"]))
print("\nmode for grey / overlay:")
print(pd.crosstab(np.where(d.grey, "grey", np.where(d.overlay_decision != "clean", "overlay", "clean")), d["mode"]))
# within class: is r50 different by mode?  (resampling factor vs apparent size)
print("\nr50 median by class x mode"); print(clean.pivot_table(index="label", columns="mode", values="r50", aggfunc="median").round(1))
clean[["id", "mode"]].to_csv("clean_modes.csv", index=False)
d[["id", "mode"]].to_csv("train_modes.csv", index=False)
