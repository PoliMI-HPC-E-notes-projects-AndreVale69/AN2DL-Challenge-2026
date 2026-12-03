"""Astra #7 exp. 2 pilot: HP6 (production seed-42 wave5 fold checkpoints) with D4 views = equal mean of the archived 4 C4 views and
4 rotations of the reflected image (X58 x58_hp6_d4_20261202). Single seed: pilot only (Astra: continue only if deployed-blend d >= .003).
Candidate: HP6_d4 replaces HP6 in deployed 10c. Fold-stratified group bootstrap 2,000."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC
D = Path(sys.argv[1])
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy(); fold = T0.loc[ids, "fold"].to_numpy(); grp = T0.loc[ids, "group"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); m = lambda a, s: load(a, s).loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([m(a, s) for s in ss], 0)
fl = pd.concat([pd.read_csv(D / f"fold{f}/flip_c4.csv") for f in (1, 2, 3, 4)]).set_index("id").loc[ids, PC].to_numpy()
hd = (h + fl) / 2; lp, b, l = g("lp", (42, 43, 44)), g("cnb", (42, 43)), g("cnl", (42, 43, 44))
rng = np.random.default_rng(0); by = [(np.unique(grp[fold == f]), {k: np.flatnonzero((fold == f) & (grp == k)) for k in np.unique(grp[fold == f])}) for f in (1, 2, 3, 4)]
boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]
print("standalone HP6 C4", round(wf1(y, h), 4), "flip-C4", round(wf1(y, fl), 4), "D4", round(wf1(y, hd), 4), "argmax changed", int((h.argmax(1) != hd.argmax(1)).sum()))
B = lambda v: .35 * v + .65 * (lp + b + l) / 3; R, Q = B(h), B(hd)
d = wf1(y, Q) - wf1(y, R); P = np.mean([wf1(y[i], Q[i]) > wf1(y[i], R[i]) for i in boots])
print(f"10c with HP6-D4: {wf1(y, R):.4f}->{wf1(y, Q):.4f} d {d:+.4f} P {P:.2f} changed {(R.argmax(1) != Q.argmax(1)).sum()} | folds",
      " ".join(f"{wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], R[fold == f]):+.4f}" for f in (1, 2, 3, 4)), "| pilot", "CONTINUE" if d >= .003 else "STOP")
