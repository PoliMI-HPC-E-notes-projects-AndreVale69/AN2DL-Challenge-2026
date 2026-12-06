"""Nested stacking: learn how to combine the 5 member families per class (fit on 3 folds, score on the 4th)."""
import json, numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
import weight_edit as w
y, fold = w.y, w.fold; R = w.blend()
q = {g: np.mean([softmax(l, 1) for l in ls], 0) for g, ls in w.LOG.items()}
X = np.concatenate([np.log(np.clip(v, 1e-7, 1)) for v in q.values()], 1)  # 50 features
res = {}
for C in (0.003, 0.01, 0.03, 0.1, 0.3):
    for mix in (0.0, 0.5):
        Q = np.zeros_like(R)
        for f in (1, 2, 3, 4):
            tr, te = fold != f, fold == f
            m = LogisticRegression(C=C, max_iter=3000).fit(X[tr], y[tr])
            Q[te] = (1 - mix) * m.predict_proba(X[te]) + mix * R[te]
        o = w.compare(Q, R); res[f"C{C}_mix{mix}"] = {k: o[k] for k in ("cand", "d", "P", "folds", "fixed", "broken")}
        print(f"stack C={C:<6} mix_with_13b={mix}  {o['ref']:.5f} -> {o['cand']:.5f} d {o['d']:+.5f} P {o['P']:.2f} folds {o['folds']} fixed {o['fixed']} broken {o['broken']}", flush=True)
json.dump(res, open(w.H / "results_stack.json", "w"), indent=1)
