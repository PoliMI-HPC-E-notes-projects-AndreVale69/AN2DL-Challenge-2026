"""Nested (leave-one-fold-out) HP6 weight for the 6-seed T4 bags, base (ConvNeXt-T) vs cnb (ConvNeXt-B).

For each outer fold k in 1-4 the HP6 weight w is chosen on the pooled OOF rows of the other three folds
(grid 0.20..0.60 step 0.05, ties -> closest to 0.35), then applied to fold k. Same rule for both arms. Note
(Astra 6.2): the other-fold OOF predictions come from models whose training included fold k, so this is
the cheap nested estimate, not a fully nested refit. Also reports the per-seed nested delta.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, HP6, PC

SEEDS = [42, 43, 44, 45, 46, 47]; GRID = np.round(np.arange(.20, .601, .05), 2)


def nested(h, A, y, fo):
    pred = np.zeros(len(y), int); ws = []
    for k in (1, 2, 3, 4):
        tr = fo != k
        sc = [wf1(y[tr], w * h[tr] + (1 - w) * A[tr]) for w in GRID]
        best = max(sc); cand = [w for w, s in zip(GRID, sc) if s >= best - 1e-12]
        w = min(cand, key=lambda w: abs(w - .35)); ws.append(float(w))
        pred[~tr] = (w * h[~tr] + (1 - w) * A[~tr]).argmax(1)
    from sklearn.metrics import f1_score
    return f1_score(y, pred, average="weighted"), ws


def main():
    hd = pd.read_csv(HP6).set_index("id")
    B = {s: load("base", s) for s in SEEDS}; C = {s: load("cnb", s) for s in SEEDS}
    ids = B[42].index; y = B[42].loc[ids, "label"].to_numpy(); fo = B[42].loc[ids, "fold"].to_numpy()
    h = hd.loc[ids, PC].to_numpy()
    get = lambda D, ss: np.mean([D[s].loc[ids, PC].to_numpy() for s in ss], 0)
    for name, ss in [("bag6", SEEDS), *[(f"s{s}", [s]) for s in SEEDS]]:
        fb, wb = nested(h, get(B, ss), y, fo); fc, wc = nested(h, get(C, ss), y, fo)
        fb35 = wf1(y, .35 * h + .65 * get(B, ss))
        print(f"{name:5s} base nested {fb:.4f} w={wb} | cnb nested {fc:.4f} w={wc} | Δ {fc - fb:+.4f} | Δ vs base@.35 {fc - fb35:+.4f}")


if __name__ == "__main__":
    main()
