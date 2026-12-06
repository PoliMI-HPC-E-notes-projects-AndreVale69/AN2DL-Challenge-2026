"""Score blur_probe.py output: does synthetic blur (matched to test) change HP6 accuracy and class mix on labelled dev images?"""
import numpy as np
from pathlib import Path
from scipy.special import softmax
from sklearn.metrics import f1_score
O = Path(__file__).resolve().parent
Z = [np.load(O/f"fold{f}.npz") for f in (1, 2, 3, 4) if (O/f"fold{f}.npz").exists()]
print("folds available:", len(Z))
y = np.concatenate([z["label"] for z in Z])
conds = [k for k in Z[0].files if k.startswith("s") and k != "s0_recomputed"]
P = {c: np.concatenate([softmax(z[c], -1).mean(1) for z in Z]) for c in conds}
base = P["s0"].argmax(1)
print(f"n={len(y)}")
print(f'{"condition":10s} {"wF1":>6s} {"acc":>6s}   predicted class mix minus unblurred (pts) 0..9            TV   flips  right->wrong wrong->right')
for c in conds:
    p = P[c].argmax(1); mix = 100 * (np.bincount(p, minlength=10) - np.bincount(base, minlength=10)) / len(y)
    print(f'{c:10s} {f1_score(y, p, average="weighted"):.4f} {(p == y).mean():.4f}   ' + ' '.join(f'{x:+5.1f}' for x in mix) +
          f'  {0.5*np.abs(mix).sum():4.1f}  {(p != base).mean():.3f}  {((base == y) & (p != y)).sum():4d}  {((base != y) & (p == y)).sum():4d}')
print("per-class recall: " + " ".join(f"c{k}" for k in range(10)))
for c in conds:
    p = P[c].argmax(1); print(f'{c:10s} ' + ' '.join(f'{(p[y == k] == k).mean():.2f}' for k in range(10)))
for c in conds[1:]:
    p = P[c].argmax(1); m = (base == y) & (p != y)
    flows = {}
    for a, b in zip(y[m], p[m]): flows[(a, b)] = flows.get((a, b), 0) + 1
    print(c, 'top right->wrong flows (true->pred):', sorted(flows.items(), key=lambda t: -t[1])[:8])
