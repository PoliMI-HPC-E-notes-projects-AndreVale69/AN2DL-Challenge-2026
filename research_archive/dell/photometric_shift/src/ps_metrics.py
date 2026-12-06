"""Shared metrics: official weighted F1, macro F1, accuracy, per-class P/R/F1, consistency,
probability shift, calibration and paired group bootstrap of differences."""
import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support, accuracy_score, confusion_matrix

def metrics(y, p, ref=None):
    q = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, q, labels=np.arange(10), zero_division=0)
    r = dict(weighted_f1=float(f1_score(y, q, average='weighted', labels=np.arange(10), zero_division=0)),
             macro_f1=float(f1_score(y, q, average='macro', labels=np.arange(10), zero_division=0)),
             accuracy=float(accuracy_score(y, q)), nll=float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()),
             mean_conf=float(p.max(1).mean()), per_class_f1=f1.tolist(), per_class_precision=pr.tolist(), per_class_recall=rc.tolist(),
             confusion=confusion_matrix(y, q, labels=np.arange(10)).tolist())
    if ref is not None:
        q0 = ref.argmax(1)
        r.update(consistency=float((q == q0).mean()), mean_tv=float(0.5 * np.abs(p - ref).sum(1).mean()),
                 right_to_wrong=int(((q0 == y) & (q != y)).sum()), wrong_to_right=int(((q0 != y) & (q == y)).sum()))
    return r

def wf1(y, q): return f1_score(y, q, average='weighted', labels=np.arange(10), zero_division=0)
def mf1(y, q): return f1_score(y, q, average='macro', labels=np.arange(10), zero_division=0)

def paired_bootstrap(y, qa, qb, groups, fn=wf1, reps=2000, seed=0):
    """Delta fn(b) - fn(a), resampling duplicate groups (cluster bootstrap)."""
    rng = np.random.default_rng(seed); g = np.asarray(groups); ug, inv = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(ug))]
    d0 = fn(y, qb) - fn(y, qa); v = []
    for _ in range(reps):
        ii = np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])
        v.append(fn(y[ii], qb[ii]) - fn(y[ii], qa[ii]))
    return dict(delta=float(d0), ci95=np.percentile(v, [2.5, 97.5]).tolist(), p_le_0=float(np.mean(np.array(v) <= 0)))
