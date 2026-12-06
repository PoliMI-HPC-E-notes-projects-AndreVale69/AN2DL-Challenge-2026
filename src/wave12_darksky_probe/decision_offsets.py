"""Nested decision-rule test on the S-next-7 OOF blend (Astra 6.2 idea 4, 2026-11-30). CPU only.

Blend = 0.35 HP6 + 0.65 mean(D2_full seeds 42-46), strict OOF folds 1-4. For each held-out fold, a rule is
chosen on the other three folds only and applied to the held-out fold; pooled nested wF1 is compared with
plain argmax. Rules:
  A  boundary offset: multiply p7 by exp(delta) only when the top-2 classes are {0,7} or {6,7};
     delta in {-0.3..+0.3}.
  B  per-class log-prior bias b (10 values) by coordinate ascent on the 3 training folds (grid -0.5..0.5),
     the general version (more freedom, higher overfit risk).
Fold 0 sealed, test never read.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

H = Path(__file__).resolve().parent
W = H.parents[0] / "wave11_foundation_optimization_20261128"
PC = [f"p{i}" for i in range(10)]
BASE = [W / "phase2/jobs/D2_full", W / "next_refinement_20261129/jobs/full224_seed43", W / "next_refinement_20261129/jobs/full224_seed44",
        H / "confirm/D2_full_base_s45", H / "confirm/D2_full_base_s46"]
hp6 = pd.read_csv(H.parents[0] / "wave12_adaptation_integration_20261128/oof/HP6.csv").set_index("id")
oof = lambda d: pd.concat([pd.read_csv(d / f"fold{f}/clean_d4.csv") for f in (1, 2, 3, 4)]).set_index("id").loc[hp6.index]
ref = oof(BASE[0]); y = ref.label.to_numpy(); fo = ref.fold.to_numpy()
p = .65 * np.mean([oof(d)[PC].to_numpy() for d in BASE], 0) + .35 * hp6[PC].to_numpy()
wf = lambda q, m: f1_score(y[m], q[m], average="weighted")


def rule_a(p, d):
    q = p.argmax(1); top2 = np.argsort(-p, 1)[:, :2]; s = np.sort(top2, 1)
    m = ((s[:, 0] == 0) & (s[:, 1] == 7)) | ((s[:, 0] == 6) & (s[:, 1] == 7))
    r = p.copy(); r[m, 7] *= np.exp(d); q[m] = r[m].argmax(1); return q


def fit_b(p, m):
    b = np.zeros(10); lp = np.log(p + 1e-9)
    for _ in range(3):
        for c in range(10):
            best = (wf((lp + b).argmax(1), m), b[c])
            for v in np.linspace(-.5, .5, 11):
                bb = b.copy(); bb[c] = v; sc = wf((lp + bb).argmax(1), m)
                if sc > best[0] + 1e-9: best = (sc, v)
            b[c] = best[1]
    return b


grid = np.round(np.linspace(-.3, .3, 13), 3)
qa, qb, chosen = np.zeros(len(y), int), np.zeros(len(y), int), {}
for f in (1, 2, 3, 4):
    tr, te = fo != f, fo == f
    d = max(grid, key=lambda d: (wf(rule_a(p, d), tr), -abs(d)))
    qa[te] = rule_a(p, d)[te]
    b = fit_b(p, tr); qb[te] = (np.log(p + 1e-9) + b).argmax(1)[te]
    chosen[f] = dict(delta=float(d), bias=b.round(2).tolist())
allm = np.ones(len(y), bool); q0 = p.argmax(1)
res = dict(argmax=wf(q0, allm), A_boundary=wf(qa, allm), B_bias=wf(qb, allm),
           per_fold={k: [round(wf(q, fo == f) - wf(q0, fo == f), 4) for f in (1, 2, 3, 4)] for k, q in (("A", qa), ("B", qb))},
           changed=dict(A=int((qa != q0).sum()), B=int((qb != q0).sum())), chosen=chosen)
json.dump(res, open(H / "decision_offsets.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
