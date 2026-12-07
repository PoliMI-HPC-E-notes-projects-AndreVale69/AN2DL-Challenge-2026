"""Equal-model-count diversity scorer for candidate D2 members X (T4 OOF, strict folds 1-4, HP6 fixed at 0.35).

For each X with seeds S_X (paired T4 ConvNeXt-T 'base' seeds 42-47 and ConvNeXt-B 'cnb' seeds 42-47 available):
  pair    : per seed s, (T_s + X_s)/2 vs (T_s + T_s')/2, s' = next base seed (cyclic)   -- X vs another Tiny
  pairB   : per seed s, (T_s + X_s)/2 vs (T_s + B_s)/2                                   -- X vs ConvNeXt-B
  core    : Astra protocol: core 3T+2B, sixth slot X_s vs held-out B (mean over choices)
  astra25 : 0.75*(0.35 HP6 + 0.65 T_s) + 0.25 X_s  vs  0.35 HP6 + 0.65 T_s (unequal count, reference only)
Metric weighted F1 on all 2,104 OOF rows; NLL secondary. Report only; no weight search.
"""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, wf1, nll, HP6, PC

S = [42, 43, 44, 45, 46, 47]


def main():
    base = {s: load("base", s) for s in S}; ids = base[42].index; y = base[42].loc[ids, "label"].to_numpy()
    h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); bl = lambda D: .35 * h + .65 * D
    T = {s: base[s].loc[ids, PC].to_numpy() for s in S}; B = {s: load("cnb", s).loc[ids, PC].to_numpy() for s in S}
    print("| arm | seeds | X standalone wF1 (mean) | pair vs T+T' | pairB vs T+B | core 3T+2B+X vs +B | astra25 | ΔNLL pair |\n|---|---|---|---|---|---|---|---|")
    for arm in sys.argv[1:] or ["cnb", "vits", "swint", "clipb32"]:
        X = {s: load(arm, s) for s in S}; X = {s: v.loc[ids, PC].to_numpy() for s, v in X.items() if v is not None}
        if not X: continue
        ss = sorted(X); nxt = lambda s: S[(S.index(s) + 1) % len(S)]
        pair = [wf1(y, bl((T[s] + X[s]) / 2)) - wf1(y, bl((T[s] + T[nxt(s)]) / 2)) for s in ss]
        pairB = [wf1(y, bl((T[s] + X[s]) / 2)) - wf1(y, bl((T[s] + B[s]) / 2)) for s in ss]
        dn = [nll(y, bl((T[s] + X[s]) / 2)) - nll(y, bl((T[s] + T[nxt(s)]) / 2)) for s in ss]
        core = []
        for s in ss:
            for tt in itertools.combinations([t for t in S if t != s], 3):
                rest = [b for b in S if b not in tt and (arm != "cnb" or b != s)]
                if len(rest) < 3: continue
                for bb in itertools.combinations(rest, 2):
                    hold = [b for b in rest if b not in bb][0]
                    c = sum(T[t] for t in tt) + sum(B[b] for b in bb)
                    core.append(wf1(y, bl((c + X[s]) / 6)) - wf1(y, bl((c + B[hold]) / 6)))
        a25 = [wf1(y, .75 * bl(T[s]) + .25 * X[s]) - wf1(y, bl(T[s])) for s in ss]
        f = lambda v: f"{np.mean(v):+.4f} ({sum(x > 0 for x in v)}/{len(v)})"
        print(f"| {arm} | {','.join(map(str, ss))} | {np.mean([wf1(y, X[s]) for s in ss]):.4f} | {f(pair)} | {f(pairB)} | {(f"{np.mean(core):+.4f} ({np.mean(np.array(core) > 0):.0%})" if core else "n/a")} | {f(a25)} | {np.mean(dn):+.4f} |")


if __name__ == "__main__":
    main()
