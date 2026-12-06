"""S3-like blend under test-like blur, matched images (v1 fold-4 HP Stage-B model x strict fold-4 X58 seed43).
Blend = 0.5 HP + 0.5 X58 (S3 gives the two X58 seeds 50% together). Approximation: one X58 seed, HP Stage-B
fold-4 checkpoint (not HP6). Reports wF1 on the intersection and the projected effect at a 24% blurred share.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, tarfile, glob
from sklearn.metrics import f1_score
tarfile.open("stageB_hp.tgz").extractall("stageB")
ids = pd.read_csv("stageB/stageB_ids.csv")
hp = {c: pd.DataFrame(np.load(f"stageB/stageB_probs/hp__{c}.npy"), index=ids.id) for c in ("identity", "blur_0.7", "blur_1.0")}
P = [f"p{i}" for i in range(10)]
dec = pd.read_csv("x58_texture/x58_seed43_strict_oof_conditions.csv")
fx = pd.concat([pd.read_csv(f) for f in glob.glob("x58_fix/x58_fix_folds*.csv")])
x = {c: g.set_index("id")[P] for c, g in pd.concat([dec, fx]).groupby("cond")}
lab = dec[dec.cond == "identity"].set_index("id").label
common = sorted(set(ids.id) & set(x["identity"].index)); y = lab.loc[common].to_numpy()
print("matched images", len(common))
def wf(p): return f1_score(y, p.argmax(1), average="weighted")
H = {c: hp[c].loc[common].to_numpy() for c in hp}
X = {c: x[c].loc[common].to_numpy() for c in x}
rows = [("clean", "identity", "identity"), ("blur0.7 raw", "blur_0.7", "blur"),
        ("blur0.7 X58 knorm", "blur_0.7", "s0.7_knorm"), ("blur0.7 X58 krenoise", "blur_0.7", "s0.7_krenoise"),
        ("blur1.0 raw", "blur_1.0", "s1.0"), ("blur1.0 X58 knorm", "blur_1.0", "s1.0_knorm"), ("blur1.0 X58 krenoise", "blur_1.0", "s1.0_krenoise"),
        ("clean X58 knorm (false-positive cost)", "identity", "s0.0_knorm"), ("clean X58 krenoise", "identity", "s0.0_krenoise")]
for name, hc, xc in rows:
    if xc not in X: continue
    print(f"{name:40s} HP {wf(H[hc]):.4f}  X58 {wf(X[xc]):.4f}  blend {wf(0.5*H[hc]+0.5*X[xc]):.4f}  HP-only-vs-blend gap {wf(0.5*H[hc]+0.5*X[xc])-wf(H[hc]):+.4f}")
