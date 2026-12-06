"""HP (CUDA FP32) vs Dell (XPU bf16) ctl s42, fold 1: backend reproducibility check (2026-12-04).
HP probabilities were transferred rounded to 1e-4 (md5 of the rounded file 5986c475...)."""
import os
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
K = os.path.expanduser("~/an2dl_overnight_20261203/k21dell")
PC = [f"p{i}" for i in range(10)]
h = pd.read_csv(f"{K}/hp_out/f1c.csv"); h["id"] = ["train_%05d" % i for i in h.id]
d = pd.read_csv(f"{K}/out/ctl_s42/fold1.csv")
h[PC] = h[PC] / 1e4; h[PC] = h[PC].div(h[PC].sum(1), axis=0)
m = d[["id", "label", "fold", "group"]].merge(h, on="id"); assert len(m) == len(d)
os.makedirs(f"{K}/hp_out/out/ctl_s42", exist_ok=True); m.to_csv(f"{K}/hp_out/out/ctl_s42/fold1.csv", index=False)
a = m.set_index("id").loc[d.id, PC].to_numpy(); b = d[PC].to_numpy(); y = d.label.to_numpy()
print("n", len(d), "| argmax agree %.3f" % (a.argmax(1) == b.argmax(1)).mean(),
      "| wF1 HP %.4f Dell %.4f" % (f1_score(y, a.argmax(1), average="weighted"), f1_score(y, b.argmax(1), average="weighted")),
      "| mean|dp| %.4f" % np.abs(a - b).mean())
