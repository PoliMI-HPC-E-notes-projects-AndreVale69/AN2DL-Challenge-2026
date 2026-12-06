"""Weight-edit experiment (2026-12-04): can we edit the final-layer weights of our deployed
models where they are wrong, and gain weighted F1 honestly?

Exact equivalence used: for a softmax classifier with logits z = W h + b, changing
  b -> b/T + delta,  W -> W/T
gives probabilities softmax(log p / T + delta). So per-model temperature T and per-class
bias edits delta can be learned and applied from stored probabilities alone, and the same
edit can be applied to the deployed final-fit test probabilities (no weights needed).

Protocol: strict folds 1-4 (fold 0 sealed). Nested: for each held-out fold f the edit is
fitted ONLY on the OOF predictions of the other three folds, then applied to fold f.
Reference = deployed S-next-13b structure:
  .35 * (HP6 + mean ctl s42-44)/2 + .65 * (mean LP s42-44 + mean CNB s42-43 + mean CNL s42-44)/3
Paired group bootstrap (2000 resamples within folds, by safety group) for P(cand > ref).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.metrics import f1_score

H = Path(__file__).resolve().parent
I = H / "inputs"; K = I / "score/kaggle"
HP6 = Path.home() / "AN2DL-HP-foundation/outputs/runs/hp/wave5/train/six_block"
PC = [f"p{i}" for i in range(10)]
EPS = 1e-7


def load_dir(d):
    return pd.concat([pd.read_csv(Path(d) / f"fold{f}.csv") for f in (1, 2, 3, 4)]).set_index("id")


hp6 = pd.concat([pd.read_csv(HP6 / f"fold{f}/probabilities.csv") for f in (1, 2, 3, 4)]).set_index("id")
ids = hp6.index; meta = hp6[["label", "fold", "group"]]
y = meta.label.to_numpy(); fold = meta.fold.to_numpy(); grp = meta.group.to_numpy()
SRC = {"hp6": [hp6], "ctl": [load_dir(K / f"dl_k21/out/ctl_s{s}") for s in (42, 43, 44)],
       "lp": [load_dir(K / f"out/lp_s{s}") for s in (42, 43, 44)],
       "cnb": [load_dir(K / f"out/cnb_s{s}") for s in (42, 43)],
       "cnl": [load_dir(K / f"out/cnl_s{s}") for s in (42, 43, 44)]}
M = {}
for g, ts in SRC.items():
    for t in ts:
        t = t.loc[ids]; assert (t[["label", "fold", "group"]].to_numpy() == meta.to_numpy()).all(), g
    M[g] = [np.clip(t.loc[ids, PC].to_numpy(np.float64), EPS, 1) for t in ts]
LOG = {g: [np.log(p / p.sum(1, keepdims=True)) for p in ps] for g, ps in M.items()}
N = len(y); assert N == 2104 and set(fold) == {1, 2, 3, 4}


def blend(edit=None, idx=slice(None)):
    """edit[g] = (T, delta) applied to every seed of group g (exact head edit)."""
    q = {}
    for g, ls in LOG.items():
        T, d = (edit or {}).get(g, (1.0, np.zeros(10)))
        q[g] = np.mean([softmax(l[idx] / T + d, 1) for l in ls], 0)
    return .35 * (q["hp6"] + q["ctl"]) / 2 + .65 * (q["lp"] + q["cnb"] + q["cnl"]) / 3


def wf1(yy, P): return f1_score(yy, P.argmax(1), average="weighted")


# ---------- edit fitters (use only the rows in `tr`) ----------
def fit_nll(l, yy, temp=True, l2=1e-3):
    """Per-model temperature + class bias by (convex in bias) NLL on training folds."""
    def f(x):
        T = np.exp(x[0]) if temp else 1.0; d = x[1:] - x[1:].mean()
        z = l / T + d; lp = log_softmax(z, 1)
        return -lp[np.arange(len(yy)), yy].mean() + l2 * (d ** 2).sum()
    x = minimize(f, np.zeros(11), method="L-BFGS-B").x
    return (float(np.exp(x[0])) if temp else 1.0), x[1:] - x[1:].mean()


def fit_wf1_bias(logP, yy, grid=np.arange(-1.0, 1.0001, 0.05), sweeps=3):
    """Coordinate ascent on weighted F1 for a class-bias vector added to log probabilities."""
    d = np.zeros(10); best = wf1(yy, logP)
    for _ in range(sweeps):
        changed = False
        for c in range(10):
            for v in grid:
                e = d.copy(); e[c] = v; s = wf1(yy, logP + e)
                if s > best + 1e-9 or (abs(s - best) <= 1e-9 and abs(v) < abs(d[c]) - 1e-9):
                    best, d, changed = s, e, True
        if not changed: break
    return d


def edit_nll(tr, temp):
    return {g: fit_nll(np.concatenate([l[tr] for l in ls]), np.tile(y[tr], len(ls)), temp) for g, ls in LOG.items()}


def shared_bias(tr):
    d = fit_wf1_bias(np.log(blend(idx=tr)), y[tr])
    return {g: (1.0, d) for g in LOG}, None


VARIANTS = {
    "E1_bias_nll": lambda tr: (edit_nll(tr, False), None),             # per-model bias recalibration
    "E2_temp_bias_nll": lambda tr: (edit_nll(tr, True), None),         # per-model T + bias
    "E3_shared_bias_wf1": lambda tr: shared_bias(tr),                  # same class-bias edit in every model head
    "E4_blend_decision_bias_wf1": lambda tr: (None, fit_wf1_bias(np.log(blend(idx=tr)), y[tr])),
    "E5_T+bias_then_decision_bias": lambda tr: ((e := edit_nll(tr, True)), fit_wf1_bias(np.log(blend(e, tr)), y[tr])),
}


def nested(fitter):
    P = np.zeros((N, 10)); fitted = {}
    for f in (1, 2, 3, 4):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        e, post = fitter(tr)
        q = blend(e, te)
        if post is not None: q = softmax(np.log(q) + post, 1)
        P[te] = q; fitted[f] = dict(edit={g: (round(T, 3), np.round(d, 3).tolist()) for g, (T, d) in (e or {}).items()},
                                     post=None if post is None else np.round(post, 3).tolist())
    return P, fitted


rng = np.random.default_rng(0)
by = []
for f in (1, 2, 3, 4):
    gs = np.unique(grp[fold == f]); by.append((gs, {k: np.flatnonzero((fold == f) & (grp == k)) for k in gs}))
BOOTS = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]


def compare(Q, R):
    pq, pr = Q.argmax(1), R.argmax(1)
    return dict(ref=wf1(y, R), cand=wf1(y, Q), d=wf1(y, Q) - wf1(y, R),
                P=float(np.mean([wf1(y[i], Q[i]) > wf1(y[i], R[i]) for i in BOOTS])),
                folds=[round(wf1(y[fold == f], Q[fold == f]) - wf1(y[fold == f], R[fold == f]), 4) for f in (1, 2, 3, 4)],
                fixed=int(((pr != y) & (pq == y)).sum()), broken=int(((pr == y) & (pq != y)).sum()),
                recall_ref=np.round([(pr[y == c] == c).mean() for c in range(10)], 3).tolist(),
                recall_cand=np.round([(pq[y == c] == c).mean() for c in range(10)], 3).tolist())


if __name__ == "__main__":
    R = blend()
    out = {"reference_wF1": wf1(y, R), "per_fold_ref": [round(wf1(y[fold == f], R[fold == f]), 4) for f in (1, 2, 3, 4)],
           "class_support": np.bincount(y, minlength=10).tolist()}
    print("reference (13b structure) OOF wF1 %.5f" % out["reference_wF1"])
    for name in (sys.argv[1:] or VARIANTS):
        Q, fitted = nested(VARIANTS[name])
        o = compare(Q, R); o["fitted"] = fitted; out[name] = o
        print(f"{name:30s} {o['ref']:.5f} -> {o['cand']:.5f}  d {o['d']:+.5f}  P {o['P']:.2f}  folds {o['folds']}  fixed {o['fixed']} broken {o['broken']}", flush=True)
    json.dump(out, open(H / "results_nested.json", "w"), indent=1)
