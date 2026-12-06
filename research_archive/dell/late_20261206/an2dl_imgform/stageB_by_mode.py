import numpy as np, pandas as pd
from sklearn.metrics import f1_score
R = "outputs/runs/dell/photometric_shift/results/stageB_probs/"; R0 = "outputs/runs/dell/photometric_shift/results/"
ids = pd.read_csv(R0 + "stageB_ids.csv").merge(pd.read_csv("/home/andre/an2dl_imgform/train_modes.csv"), on="id", how="left")
y = ids.label.to_numpy(); md = ids["mode"].to_numpy()
print("fold-4 clean n", len(ids), pd.Series(md).value_counts().to_dict())
for mdl in ("hp", "dell", "x58"):
    base = np.load(R + f"{mdl}__identity.npy"); pb = base.argmax(1)
    print(f"\n== {mdl}  identity wF1 {f1_score(y, pb, average='weighted'):.4f}")
    for cond in ("blur_0.7", "blur_1.0", "noise_8", "gamma_0.5", "gamma_2.0", "perm_RBG"):
        p = np.load(R + f"{mdl}__{cond}.npy"); pc = p.argmax(1)
        s = [f"{cond:10s} wF1 {f1_score(y, pc, average='weighted'):.4f}"]
        for m in "BC":
            k = md == m
            s.append(f"{m}: acc {np.mean(pb[k]==y[k]):.3f}->{np.mean(pc[k]==y[k]):.3f} (d {np.mean(pc[k]==y[k])-np.mean(pb[k]==y[k]):+.3f})")
        dP = (p - base).mean(0) * 100
        s.append("dP " + " ".join(f"{i}:{x:+.1f}" for i, x in enumerate(dP)))
        print("  ".join(s))
