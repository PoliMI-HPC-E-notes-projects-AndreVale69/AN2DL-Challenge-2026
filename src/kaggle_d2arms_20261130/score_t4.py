"""Paired multi-seed scorer for the T4 (Colab/Kaggle) D2_full arms vs the T4 base at the same seed.

Strict OOF folds 1-4 only. Blend = w*HP6 + (1-w)*arm with HP6 = wave5 six_block OOF (the reference used by
hp_wave12_asinh). Same predeclared gate as Dell score_multi.py: >=3 paired seeds, bag delta (0.35/0.65) >= +0.003,
every per-seed delta > 0, safety-group bootstrap P(bag delta > 0) >= 0.9. NLL is reported as a secondary signal.
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

K = Path(__file__).resolve().parent; ROOT = K.parents[3]
HP6 = ROOT / "outputs/runs/hp/wave5/oof/six_block/probabilities.csv"
PC = [f"p{i}" for i in range(10)]
SRC = [K / "kaggle_out/out", K / "colab_out/out"]  # prefer Kaggle runs so arms pair with the Kaggle base


def load(arm, seed):
    for s in SRC:
        fs = [s / f"{arm}_s{seed}/fold{f}.csv" for f in (1, 2, 3, 4)]
        if all(f.exists() for f in fs):
            return pd.concat([pd.read_csv(f) for f in fs]).set_index("id")
    return None


def wf1(y, P): return f1_score(y, P.argmax(1), average="weighted")
def nll(y, P): return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)).mean())


def main():
    h = pd.read_csv(HP6).set_index("id")
    out, lines = {}, ["| arm | seeds | per-seed Δ blend(.35/.65) | per-seed Δ standalone | bag Δ blend | bag Δ 50/50 | bag Δ standalone | per-seed ΔNLL blend | bag ΔNLL | boot P>0 | c0 Δ | gate |", "|" + "---|" * 12]
    base_rows = []
    for arm in ("asinh", "wd01", "ep24", "cns", "cnb", "cnl", "cdv", "lp", "asym", "lpb"):
        seeds = [s for s in range(40, 50) if load(arm, s) is not None and load("base", s) is not None]
        if not seeds: continue
        B = {s: load("base", s) for s in seeds}; A = {s: load(arm, s) for s in seeds}
        ids = B[seeds[0]].index; y = B[seeds[0]].loc[ids, "label"].to_numpy(); g = B[seeds[0]].loc[ids, "group"].to_numpy()
        H = h.loc[ids, PC].to_numpy()
        bl = lambda P, w=.35: w * H + (1 - w) * P
        d_seed, d_sa, d_nll = [], [], []
        for s in seeds:
            pa, pb = A[s].loc[ids, PC].to_numpy(), B[s].loc[ids, PC].to_numpy()
            d_seed.append(wf1(y, bl(pa)) - wf1(y, bl(pb))); d_sa.append(wf1(y, pa) - wf1(y, pb)); d_nll.append(nll(y, bl(pa)) - nll(y, bl(pb)))
        BA = np.mean([A[s].loc[ids, PC].to_numpy() for s in seeds], 0); BB = np.mean([B[s].loc[ids, PC].to_numpy() for s in seeds], 0)
        bag = wf1(y, bl(BA)) - wf1(y, bl(BB)); bag50 = wf1(y, bl(BA, .5)) - wf1(y, bl(BB, .5)); bagsa = wf1(y, BA) - wf1(y, BB)
        bagnll = nll(y, bl(BA)) - nll(y, bl(BB))
        c0 = f1_score(y, bl(BA).argmax(1), labels=[0], average=None)[0] - f1_score(y, bl(BB).argmax(1), labels=[0], average=None)[0]
        rs = np.random.default_rng(20261130); ug = np.unique(g); gi = {k: np.flatnonzero(g == k) for k in ug}
        pa_, pb_ = bl(BA).argmax(1), bl(BB).argmax(1); ds = []
        for _ in range(1000):
            ix = np.concatenate([gi[k] for k in rs.choice(ug, len(ug))])
            ds.append(f1_score(y[ix], pa_[ix], average="weighted") - f1_score(y[ix], pb_[ix], average="weighted"))
        P = float(np.mean(np.array(ds) > 0))
        gate = "PASS" if len(seeds) >= 3 and bag >= .003 and all(d > 0 for d in d_seed) and P >= .9 else ("FAIL" if len(seeds) >= 3 else "pending")
        out[arm] = dict(seeds=seeds, per_seed=d_seed, per_seed_standalone=d_sa, per_seed_nll=d_nll, bag=bag, bag50=bag50, bag_standalone=bagsa, bag_nll=bagnll, boot_p=P, c0=c0, gate=gate)
        f = lambda v: " ".join(f"{x:+.4f}" for x in v)
        lines.append(f"| {arm} | {','.join(map(str, seeds))} | {f(d_seed)} | {f(d_sa)} | {bag:+.4f} | {bag50:+.4f} | {bagsa:+.4f} | {f(d_nll)} | {bagnll:+.4f} | {P:.2f} | {c0:+.3f} | {gate} |")
    for s in range(40, 50):
        b = load("base", s)
        if b is not None:
            ids = b.index; y = b.label.to_numpy(); H = h.loc[ids, PC].to_numpy(); pb = b[PC].to_numpy()
            base_rows.append(f"s{s} standalone {wf1(y, pb):.4f} blend {wf1(y, .35 * H + .65 * pb):.4f}")
    txt = "\n".join(lines) + "\n\nT4 base: " + "; ".join(base_rows)
    (K / "T4_MULTI.md").write_text(txt + "\n"); json.dump(out, open(K / "t4_results.json", "w"), indent=1); print(txt)


if __name__ == "__main__":
    main()
