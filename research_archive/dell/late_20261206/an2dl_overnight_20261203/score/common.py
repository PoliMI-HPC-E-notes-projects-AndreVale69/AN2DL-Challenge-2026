"""Overnight 2026-12-03 scoring helpers. Strict OOF folds 1-4 only (fold 0 sealed).
Reference = deployed S-next-10c blend: .35*HP6 s42 + .65*mean(LP-T s42-44, CNB s42-43, CNL s42-44)."""
import os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

O = Path(__file__).resolve().parent
KO = Path(os.environ.get("OVN_KO", O / "kaggle/out"))
HP6_DIR = Path(os.environ.get("OVN_HP6", Path.home() / "hp_port/outputs/runs/hp/wave5/train/six_block"))
PC = [f"p{i}" for i in range(10)]


def load_dir(d):
    fs = [Path(d) / f"fold{f}.csv" for f in (1, 2, 3, 4)]
    if not all(p.exists() for p in fs): return None
    t = pd.concat([pd.read_csv(p) for p in fs]).set_index("id"); assert t.index.is_unique; return t


def load(arm, seed): return load_dir(KO / f"{arm}_s{seed}")


def hp6():
    t = pd.concat([pd.read_csv(HP6_DIR / f"fold{f}/probabilities.csv") for f in (1, 2, 3, 4)]).set_index("id"); assert t.index.is_unique; return t


def wf1(y, P): return f1_score(y, P.argmax(1), average="weighted")


class Ref:
    def __init__(self):
        T0 = load("lp", 42); self.ids = T0.index; self.meta = T0.loc[self.ids, ["label", "fold", "group"]]
        self.y = self.meta.label.to_numpy(); self.fold = self.meta.fold.to_numpy(); self.grp = self.meta.group.to_numpy()
        H = hp6().loc[self.ids]
        for a, ss in (("lp", (42, 43, 44)), ("cnb", (42, 43)), ("cnl", (42, 43, 44))):
            for s in ss:
                t = load(a, s).loc[self.ids]; assert (t[["label", "fold", "group"]].to_numpy() == self.meta.to_numpy()).all(), (a, s)
        assert (H[["label", "fold", "group"]].to_numpy() == self.meta.to_numpy()).all(), "hp6 meta"
        g = lambda a, ss: np.mean([self.arr(load(a, s)) for s in ss], 0)
        self.h = self.arr(H); self.lps = {s: self.arr(load("lp", s)) for s in (42, 43, 44)}
        self.b = g("cnb", (42, 43)); self.l = g("cnl", (42, 43, 44))
        self.R = self.blend()
        rng = np.random.default_rng(0)
        by = [(np.unique(self.grp[self.fold == f]), {k: np.flatnonzero((self.fold == f) & (self.grp == k)) for k in np.unique(self.grp[self.fold == f])}) for f in (1, 2, 3, 4)]
        self.boots = [np.concatenate([mem[k] for gs, mem in by for k in rng.choice(gs, len(gs))]) for _ in range(2000)]

    def arr(self, t): return t.loc[self.ids, PC].to_numpy()

    def blend(self, h=None, lps=None):
        h = self.h if h is None else h; lps = self.lps if lps is None else lps
        lp = np.mean([lps[s] for s in sorted(lps)], 0)
        return .35 * h + .65 * (lp + self.b + self.l) / 3

    def compare(self, Q, R=None, extra_masks=None):
        R = self.R if R is None else R; y = self.y
        pq, pr = Q.argmax(1), R.argmax(1)
        d = wf1(y, Q) - wf1(y, R)
        P = float(np.mean([wf1(y[i], Q[i]) > wf1(y[i], R[i]) for i in self.boots]))
        folds = [wf1(y[self.fold == f], Q[self.fold == f]) - wf1(y[self.fold == f], R[self.fold == f]) for f in sorted(set(self.fold.tolist()))]
        pr_q = precision_recall_fscore_support(y, pq, labels=[0, 6, 7], zero_division=0); pr_r = precision_recall_fscore_support(y, pr, labels=[0, 6, 7], zero_division=0)
        cls = {c: dict(P=(round(pr_r[0][i], 3), round(pr_q[0][i], 3)), R=(round(pr_r[1][i], 3), round(pr_q[1][i], 3))) for i, c in enumerate((0, 6, 7))}
        fixed = int(((pr != y) & (pq == y)).sum()); broken = int(((pr == y) & (pq != y)).sum())
        out = dict(ref=wf1(y, R), cand=wf1(y, Q), d=d, P=P, folds=folds, cls=cls, fixed=fixed, broken=broken)
        for nm, m in (extra_masks or {}).items():
            out[nm] = dict(n=int(m.sum()), err_ref=int((pr[m] != y[m]).sum()), err_cand=int((pq[m] != y[m]).sum()))
        return out


def fmt(o):
    s = f"{o['ref']:.5f} -> {o['cand']:.5f} d {o['d']:+.5f} P {o['P']:.2f} | folds " + " ".join(f"{x:+.4f}" for x in o["folds"])
    s += f" | fixed {o['fixed']} broken {o['broken']} | cls(P ref/cand, R ref/cand) {o['cls']}"
    for k, v in o.items():
        if isinstance(v, dict) and "err_ref" in v: s += f" | {k}: n {v['n']} err {v['err_ref']}->{v['err_cand']}"
    return s
