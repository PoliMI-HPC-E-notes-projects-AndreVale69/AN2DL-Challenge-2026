"""Blend-level paired corruption replay of the deployed S-next-10c on strict folds 1-4 (n = 2,104).
Members: HP6 s42 (HP replay), LP s42-44, ConvNeXt-B s42-43, ConvNeXt-L s42-44 (Kaggle replays, regenerated fold models).
Blend (deployed): .35 HP6 + .65 (mean LP + mean B + mean L)/3. Policies: none (ordinary TTA everywhere), deployed (HP6 soft,
CNN soft_conf_tta), hard (argmax-order undo). Reports wF1 delta vs clean (same policy) with a fold-stratified paired group
bootstrap, correct->wrong flips by true class, and which member groups changed their argmax on the broken images."""
import glob, os, sys
import numpy as np
from sklearn.metrics import f1_score
R = "/home/andre/an2dl_regen/replay"
MEMBERS = {"HP6": [f"{R}/out_hp6/s42_fold{{f}}.npz"], "LP": [f"{R}/dl_rpl_lp/out/lp_s{s}_fold{{f}}.npz" for s in (42, 43, 44)],
           "B": [f"{R}/dl_rpl_cnb/out/cnb_s{s}_fold{{f}}.npz" for s in (42, 43)], "L": [f"{R}/dl_rpl_cnl/out/cnl_s{s}_fold{{f}}.npz" for s in (42, 43, 44)]}
POL = {"none": 0, "deployed": 1, "hard": 2}
ref = [np.load(MEMBERS["HP6"][0].format(f=f)) for f in (1, 2, 3, 4)]
ids = np.concatenate([z["ids"] for z in ref]); y = np.concatenate([z["label"] for z in ref])
g = np.concatenate([z["group"] for z in ref]); fo = np.concatenate([z["fold"] for z in ref]); pos = {i: j for j, i in enumerate(ids)}
V = list(ref[0]["variants"])


def member(paths):
    out = []
    for p in paths:
        A = np.zeros((6, 3, len(ids), 10))
        for f in (1, 2, 3, 4):
            q = p.format(f=f)
            if not os.path.exists(q): return None
            z = np.load(q); ix = [pos[i] for i in z["ids"]]; A[:, :, ix] = z["prob"]
        out.append(A)
    return np.mean(out, 0)


M = {k: member(v) for k, v in MEMBERS.items()}
print("available:", {k: v is not None for k, v in M.items()})
w = lambda p, ix=slice(None): f1_score(y[ix], p[ix], average="weighted")
rng = np.random.default_rng(0); ug = {f: np.unique(g[fo == f]) for f in np.unique(fo)}; gi = {x: np.flatnonzero(g == x) for x in np.unique(g)}
draws = [np.concatenate([gi[x] for f in ug for x in rng.choice(ug[f], len(ug[f]))]) for _ in range(1000)]
for k, A in M.items():
    if A is None: continue
    print(f"-- member {k} (seed bag) standalone wF1 delta vs clean/none:", " ".join(f"{v}:{' '.join(f'{w(A[vi, pi].argmax(-1)) - w(A[0, 0].argmax(-1)):+.4f}' for pi in range(3))}" for vi, v in enumerate(V)))
if all(A is not None for A in M.values()):
    blend = .35 * M["HP6"] + .65 * (M["LP"] + M["B"] + M["L"]) / 3
    b0 = w(blend[0, 1].argmax(-1)); print(f"\n== BLEND 10c  clean/deployed wF1 {b0:.5f} (reference OOF 0.8498566 with original members)")
    for pn, pi in POL.items():
        base = blend[0, pi].argmax(-1)
        for vi, v in enumerate(V):
            pr = blend[vi, pi].argmax(-1); d = w(pr) - w(base)
            bs = np.array([w(pr, ix) - w(base, ix) for ix in draws])
            br = (base == y) & (pr != y); fx = (base != y) & (pr == y)
            line = f"{pn:8s} {v:6s} wF1 {w(pr):.4f} d {d:+.4f} [{np.quantile(bs, .05):+.4f},{np.quantile(bs, .95):+.4f}] broken {br.sum():3d} fixed {fx.sum():3d}"
            if pn == "deployed" and v != "clean":
                cls = np.bincount(y[br], minlength=10); line += " | broken by class " + " ".join(f"{c}:{n}" for c, n in enumerate(cls) if n)
                ch = {k: int(((A[0, pi].argmax(-1) == y) & (A[vi, pi].argmax(-1) != y) & br).sum()) for k, A in M.items()}
                line += " | member wrong-turned on broken " + str(ch)
            print(line)
