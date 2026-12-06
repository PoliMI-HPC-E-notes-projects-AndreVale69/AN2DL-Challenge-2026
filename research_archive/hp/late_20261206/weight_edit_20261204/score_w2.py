"""Score the HP6 weight-space edits (w2_weightspace.py) standalone and inside the S-next-13b blend.
Paired comparisons on the same images; nested alpha selection (fit on 3 folds, apply to the 4th)."""
import json
import numpy as np
from scipy.special import softmax
import weight_edit as w

Z = [np.load(w.H / f"wspace/fold{f}.npz") for f in (1, 2, 3, 4)]
names = list(Z[0]["names"]); assert all(list(z["names"]) == names for z in Z)
ids = np.concatenate([z["ids"] for z in Z]); pos = {k: i for i, k in enumerate(w.ids)}; order = np.array([pos[k] for k in ids])
P = {}
for j, nm in enumerate(names):
    p = np.zeros((w.N, 10)); p[order] = np.concatenate([softmax(z["logits"][j], -1).mean(1) for z in Z]); P[nm] = p
y, fold = w.y, w.fold


def blend_with(h):
    from scipy.special import softmax as sm
    q = {g: np.mean([sm(l, 1) for l in ls], 0) for g, ls in w.LOG.items()}
    return .35 * (h + q["ctl"]) / 2 + .65 * (q["lp"] + q["cnb"] + q["cnl"]) / 3


out = {"standalone": {nm: round(w.wf1(y, p), 4) for nm, p in P.items()},
       "standalone_ens_s43_s44_prob": round(w.wf1(y, (P["s43"] + P["s44"]) / 2), 4)}
print("standalone wF1:", json.dumps(out["standalone"], indent=0))
print("prob-ensemble s43+s44 (2x inference):", out["standalone_ens_s43_s44_prob"])
pairs = [("soup", "s43"), ("soup", "s44")] + [(f"wise_{b}_a{a}", b) for b in ("s43", "s44", "soup") for a in (0.5, 0.7, 0.85)]
out["blend"] = {}
for c, r in pairs:
    o = w.compare(blend_with(P[c]), blend_with(P[r])); out["blend"][f"{c} vs {r}"] = {k: o[k] for k in ("ref", "cand", "d", "P", "folds", "fixed", "broken")}
    print(f"blend {c:18s} vs {r:5s} {o['ref']:.5f} -> {o['cand']:.5f} d {o['d']:+.5f} P {o['P']:.2f} folds {o['folds']}")
o = w.compare(blend_with(P["soup"]), blend_with((P["s43"] + P["s44"]) / 2)); out["blend"]["soup vs prob-ens"] = {k: o[k] for k in ("ref", "cand", "d", "P", "folds")}
print(f"blend soup vs prob-ensemble(s43,s44) d {o['d']:+.5f} P {o['P']:.2f} folds {o['folds']}")
# nested WiSE alpha choice per base (alpha in {0.5, 0.7, 0.85, 1.0}), chosen on the other three folds
for b in ("s43", "s44", "soup"):
    cands = {1.0: P[b], **{a: P[f"wise_{b}_a{a}"] for a in (0.5, 0.7, 0.85)}}
    Q = np.zeros((w.N, 10)); pick = {}
    for f in (1, 2, 3, 4):
        tr, te = fold != f, fold == f
        a = max(cands, key=lambda a: (w.wf1(y[tr], blend_with(cands[a])[tr]), a)); pick[f] = a
        Q[te] = blend_with(cands[a])[te]
    o = w.compare(Q, blend_with(P[b])); out["blend"][f"nested_wise_{b}"] = {**{k: o[k] for k in ("ref", "cand", "d", "P", "folds")}, "alpha": pick}
    print(f"nested WiSE {b:5s} alphas {pick} d {o['d']:+.5f} P {o['P']:.2f} folds {o['folds']}")
json.dump(out, open(w.H / "results_w2.json", "w"), indent=1)
