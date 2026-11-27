"""Wave 10 shared utilities: paths, strict-manifest alignment, metrics, paired source-family bootstrap.

Development-only. No test data, no fold-0 rows. All probability matrices are aligned to the
canonical HP strict manifest (2,104 rows, folds 1-4, SHA-256 2bca20c6...).
"""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

W = Path(__file__).resolve().parents[1]
ROOT = W.parents[3]
RUNS = ROOT / 'outputs/runs'
HP5 = RUNS / 'hp/received_wave5_final_20261126'
DELL9 = RUNS / 'dell/wave9_overnight_robustness_20261126'
X58W5 = RUNS / 'x58/received_wave5_overnight_robustness_20261127'
HP6SUB = RUNS / 'hp/received_independent_submission_v3_hp6_20261127'
X58SUB = RUNS / 'x58/received_independent_submission_v1_20261125'
MANIFEST = HP5 / 'strict_development.csv'
MANIFEST_SHA = '2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8'
PC = [f'p{i}' for i in range(10)]
PERMS = ['RBG', 'GRB', 'GBR', 'BRG', 'BGR']
FOLDS = [1, 2, 3, 4]
FOCUS = [0, 6, 7]


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(x, indent=1, default=_js))
    tmp.replace(p)


def _js(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, Path): return str(o)
    raise TypeError(type(o))


def manifest():
    assert sha(MANIFEST) == MANIFEST_SHA, 'strict manifest hash mismatch'
    m = pd.read_csv(MANIFEST)
    assert len(m) == 2104 and m.id.is_unique and set(m.fold) == set(FOLDS)
    return m


def load_probs(path, m=None, group_col=None):
    """Load an OOF probability CSV, verify id/label/fold (and family) against the manifest, return (n,10) array in manifest order."""
    m = manifest() if m is None else m
    d = pd.read_csv(path)
    assert d.id.is_unique, f'duplicate ids {path}'
    assert set(d.id) == set(m.id), f'id set mismatch {path}: {len(set(d.id) ^ set(m.id))}'
    d = d.set_index('id').loc[m.id]
    assert np.array_equal(d.label.to_numpy(), m.label.to_numpy()), f'label mismatch {path}'
    assert np.array_equal(d.fold.to_numpy(), m.fold.to_numpy()), f'fold mismatch {path}'
    if group_col is not None:
        assert np.array_equal(d[group_col].to_numpy(), m.group.to_numpy()), f'family mismatch {path}'
    p = d[PC].to_numpy(np.float64)
    assert np.isfinite(p).all() and (p >= 0).all(), f'bad probabilities {path}'
    s = p.sum(1)
    assert np.abs(s - 1).max() < 1e-4, f'unnormalised {path}: {np.abs(s-1).max()}'
    return p / s[:, None]


def confusion(y, q, w=None):
    return np.bincount(y * 10 + q, weights=w, minlength=100).reshape(10, 10)


def f1_from_cm(c):
    tp = np.diag(c); sup = c.sum(1); pred = c.sum(0)
    prec = np.divide(tp, pred, out=np.zeros_like(tp, dtype=float), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros_like(tp, dtype=float), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp, dtype=float), where=(prec + rec) > 0)
    return prec, rec, f1, sup


def weighted_f1_cm(c):
    _, _, f1, sup = f1_from_cm(c)
    return float((f1 * sup).sum() / sup.sum())


def ece15(p, y, bins=15):
    conf = p.max(1); ok = p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any(): e += s.mean() * abs(ok[s].mean() - conf[s].mean())
    return float(e)


def metrics(p, y, folds=None):
    q = p.argmax(1); c = confusion(y, q)
    prec, rec, f1, sup = f1_from_cm(c)
    out = dict(
        weighted_f1=weighted_f1_cm(c), macro_f1=float(f1.mean()), accuracy=float((q == y).mean()),
        nll=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()),
        brier=float(((p - np.eye(10)[y]) ** 2).sum(1).mean()), ece15=ece15(p, y),
        per_class={str(k): dict(precision=float(prec[k]), recall=float(rec[k]), f1=float(f1[k]), support=int(sup[k])) for k in range(10)},
        targeted_confusions={'0_7': int(c[0, 7] + c[7, 0]), '6_7': int(c[6, 7] + c[7, 6]), 'total': int(c[0, 7] + c[7, 0] + c[6, 7] + c[7, 6])},
        confusion=c.astype(int).tolist(), n=int(len(y)))
    if folds is not None:
        out['fold_weighted_f1'] = {str(f): weighted_f1_cm(confusion(y[folds == f], q[folds == f])) for f in np.unique(folds)}
    return out


class FamilyBootstrap:
    """Paired cluster bootstrap over source families ('group'); identical resamples for all comparisons."""

    def __init__(self, groups, reps=2000, seed=20261127):
        u, inv = np.unique(groups, return_inverse=True)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(u), size=(reps, len(u)))
        cnt = np.zeros((reps, len(u)), np.int32)
        for r in range(reps): cnt[r] = np.bincount(draws[r], minlength=len(u))
        self.w = cnt[:, inv].astype(np.float64)  # (reps, n) row weights
        self.reps = reps; self.seed = seed; self.n_groups = len(u)

    def wf1(self, y, q):
        idx = y * 10 + q
        out = np.empty(self.reps)
        for r in range(self.reps):
            out[r] = weighted_f1_cm(np.bincount(idx, weights=self.w[r], minlength=100).reshape(10, 10))
        return out

    def paired_delta(self, y, qa, qb):
        d = self.wf1(y, qa) - self.wf1(y, qb)
        return dict(ci95=np.quantile(d, [.025, .975]).tolist(), p_le_0=float((d <= 0).mean()))


def ens(parts):
    """Fixed-weight probability average. parts: list of (weight, prob array)."""
    tot = sum(w for w, _ in parts)
    assert abs(tot - 1) < 1e-9
    p = sum(w * a for w, a in parts)
    return p / p.sum(1, keepdims=True)
