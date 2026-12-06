"""Wave 7 outer scorer (X58), rule fixed in PREREG_WAVE7.md: r_c = p13b(c) * s_c over the 13b top-3, argmax.
Usage: w7_score.py HYP SEEDS RESROOT   e.g. w7_score.py h1 42 ~/an2dl_w7/res   (several seeds -> s averaged = bag)
Reports weighted F1 vs 13b, fold deltas, 2,000-draw fold-stratified family bootstrap (Ref.boots), fixed/broken,
recovery = fixed/268, damage = broken/1800, successful-override = fixed/changed, rank-2/3 fixes, per-class P/R/F1,
0<->7 / 6<->7, and 186/144 recovery (diagnostic only)."""
import os, sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score, precision_recall_fscore_support
inputs = Path.home() / "an2dl_reports/architecture_screen_20261205/inputs"; os.environ["OVN_KO"] = str(inputs / "members")
sys.path.insert(0, str(Path.home() / "AN2DL-X58/outputs/runs/x58/overnight_20261203")); from common import Ref, load_dir
hyp, seeds, root = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], Path(sys.argv[3]).expanduser()
ref = Ref(); y = ref.y; n = len(y); row = np.arange(n)
rd = lambda s: ref.arr(load_dir(inputs / "out" / f"ctl_s{s}"))
base = ref.blend(h=(np.mean([rd(s) for s in (42, 43, 44)], 0) + ref.h) / 2); orig = base.argmax(1)
assert np.isclose(f1_score(y, orig, average="weighted"), .8519587465)
top = np.argsort(-base, 1)[:, :3]; wrong = orig != y; rec = wrong & (top == y[:, None]).any(1)
mem = {"hp6": ref.h, "ctl": np.mean([rd(s) for s in (42, 43, 44)], 0), "lp": np.mean(list(ref.lps.values()), 0), "b": ref.b, "l": ref.l}
allwrong = np.all([m.argmax(1) != y for m in mem.values()], 0)
S = []
for s in seeds:
    t = pd.concat([pd.read_csv(root / f"{hyp}_s{s}/outer_fold{f}.csv") for f in (1, 2, 3, 4)]).set_index("id").loc[ref.ids]
    assert (t[["c0", "c1", "c2"]].to_numpy() == top).all() and np.allclose(t[["p0", "p1", "p2"]].to_numpy(), base[row[:, None], top], atol=1e-5)
    S.append(t[["s0", "s1", "s2"]].to_numpy())
S = np.mean(S, 0); r = base[row[:, None], top] * S; pred = top[row, r.argmax(1)]


def wf(lab, p):
    c = np.bincount(lab * 10 + p, minlength=100).reshape(10, 10); k = c.sum(1)
    return (2 * k * np.diag(c) / np.maximum(k + c.sum(0), 1)).sum() / len(lab)


d = lambda i: wf(y[i], pred[i]) - wf(y[i], orig[i]); boot = np.array([d(i) for i in ref.boots])
fixed, broken, changed = (pred == y) & wrong, (pred != y) & ~wrong, pred != orig
conf = lambda p, a, b: int(((y == a) & (p == b)).sum() + ((y == b) & (p == a)).sum())
fd = [d(ref.fold == f) for f in (1, 2, 3, 4)]
print(f"=== {hyp} seeds {seeds} | n {n}")
print(f"wF1 {wf(y, orig):.5f} -> {wf(y, pred):.5f}  d {d(row):+.5f}  P {np.mean(boot > 0):.3f}  95% [{np.quantile(boot, .025):+.5f},{np.quantile(boot, .975):+.5f}]"
      f"  folds {' '.join(f'{x:+.4f}' for x in fd)}  ({sum(x > 0 for x in fd)}/4 positive)")
print(f"changed {changed.sum()} fixed {fixed.sum()} broken {broken.sum()} | recovery {fixed.sum()}/{rec.sum()} = {fixed.sum() / rec.sum():.3f}"
      f"  damage {broken.sum()}/{(~wrong).sum()} = {broken.sum() / (~wrong).sum():.4f}  successful-override {fixed.sum() / max(1, changed.sum()):.3f}")
print(f"fixes from rank2 {int((fixed & (top[:, 1] == y)).sum())} rank3 {int((fixed & (top[:, 2] == y)).sum())} | 0<->7 {conf(orig, 0, 7)}->{conf(pred, 0, 7)}"
      f"  6<->7 {conf(orig, 6, 7)}->{conf(pred, 6, 7)} | macroF1 {f1_score(y, orig, average='macro'):.4f}->{f1_score(y, pred, average='macro'):.4f}"
      f" | all-five-wrong(186) right {int((pred == y)[allwrong].sum())}")
P0, R0, F0, _ = precision_recall_fscore_support(y, orig, labels=range(10), zero_division=0); P1, R1, F1_, _ = precision_recall_fscore_support(y, pred, labels=range(10), zero_division=0)
print("per-class P/R/F1 (13b -> new):", "  ".join(f"{c}:{P0[c]:.3f}/{R0[c]:.3f}/{F0[c]:.3f}->{P1[c]:.3f}/{R1[c]:.3f}/{F1_[c]:.3f}" for c in range(10)))
adv = d(row) > 0 and sum(x > 0 for x in fd) >= 3
print("SEED-42 ADVANCE RULE (d>0, >=3/4 folds):", "PASS" if adv else "FAIL")
