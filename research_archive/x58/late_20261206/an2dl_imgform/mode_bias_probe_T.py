"""Does the label-blind acquisition mode carry label information beyond HP6?

Cross-fitted over the 4 strict folds: on 3 folds fit class-bias vectors added to HP6 log-probs,
apply to the held fold. Arms (same optimiser, same L2):
  global  : one 10-d bias (control: absorbs any global prior mismatch)
  mode    : one 10-d bias per acquisition mode (A/B/C)
  modecont: bias = b0 + b1*acf1_z + b2*fine_mid_z (continuous texture descriptors)
Paired family bootstrap of wF1 differences vs HP6 and vs global.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score, log_loss
M = "/home/andre/AN2DL-X58/outputs/runs/x58/wave6_morphology_recovery_20261127/metrics/"
P = [f"p{i}" for i in range(10)]
h = pd.read_csv(M + "hp6_strict_oof.csv")
tf = pd.read_csv("train_noise_joined.csv")[["id", "acf1", "fine_mid"]]
md = pd.read_csv("train_modes.csv")
d = h.merge(tf, on="id").merge(md, on="id"); assert len(d) == len(h) == 2104
L = np.log(np.clip(d[P].to_numpy(), 1e-8, 1)); y = d.label.to_numpy()
oh = pd.get_dummies(d["mode"]).reindex(columns=list("ABC"), fill_value=0).to_numpy(float)
z = d[["acf1", "fine_mid"]].to_numpy(); z = (z - z.mean(0)) / z.std(0)


def design(kind):
    if kind == "global": return np.ones((len(d), 1))
    if kind == "mode": return oh
    if kind == "modecont": return np.c_[np.ones(len(d)), z]


def fit_apply(X, tr, te, lam=1e-2):
    Xt = torch.tensor(X, dtype=torch.float64); Lt = torch.tensor(L); yt = torch.tensor(y)
    W = torch.zeros(X.shape[1], 10, dtype=torch.float64, requires_grad=True); lt = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, lt], max_iter=200, line_search_fn="strong_wolfe")
    tri = torch.tensor(tr)
    def clo():
        opt.zero_grad(); lo = torch.nn.functional.cross_entropy(Lt[tri] * torch.exp(-lt) + Xt[tri] @ W, yt[tri]) + lam * (W ** 2).sum(); lo.backward(); return lo
    opt.step(clo)
    return (Lt * torch.exp(-lt) + Xt @ W).detach().numpy()[te], W.detach().numpy()


out = {"hp6": L.copy()}
for kind in ("global", "mode", "modecont"):
    Z = np.zeros_like(L)
    for f in (1, 2, 3, 4):
        tr = np.where(d.fold != f)[0]; te = np.where(d.fold == f)[0]
        Z[te], W = fit_apply(design(kind), tr, te)
    out[kind] = Z
    if kind == "mode": print("last-fold mode biases (rows A,B,C):\n", np.round(W - W.mean(0), 2))


def sm(Z): e = np.exp(Z - Z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
pred = {k: v.argmax(1) for k, v in out.items()}
for k, v in out.items():
    pf = [f1_score(y[d.fold == f], pred[k][d.fold == f], average="weighted") for f in (1, 2, 3, 4)]
    print(f"{k:9s} wF1 {f1_score(y, pred[k], average='weighted'):.4f} macro {f1_score(y, pred[k], average='macro'):.4f} NLL {log_loss(y, sm(v), labels=range(10)):.4f} folds {np.round(pf, 4)}")
# paired family bootstrap
rng = np.random.default_rng(7); g = d.safety_guard.to_numpy(); fo = d.fold.to_numpy()
fam = {f: np.unique(g[fo == f]) for f in (1, 2, 3, 4)}; idx_of = pd.Series(np.arange(len(d))).groupby(g).apply(np.array).to_dict()
diffs = {("mode", "hp6"): [], ("mode", "global"): [], ("modecont", "global"): []}
for _ in range(2000):
    ix = np.concatenate([np.concatenate([idx_of[x] for x in rng.choice(fam[f], len(fam[f]))]) for f in (1, 2, 3, 4)])
    for a, b in diffs:
        diffs[a, b].append(f1_score(y[ix], pred[a][ix], average="weighted") - f1_score(y[ix], pred[b][ix], average="weighted"))
for (a, b), v in diffs.items():
    print(f"{a} - {b}: {np.mean(v):+.4f}  95% [{np.quantile(v, .025):+.4f}, {np.quantile(v, .975):+.4f}]")
for k in ("global", "mode"):
    print(k, "rescued", int(((pred[k] == y) & (pred['hp6'] != y)).sum()), "harmed", int(((pred[k] != y) & (pred['hp6'] == y)).sum()))
