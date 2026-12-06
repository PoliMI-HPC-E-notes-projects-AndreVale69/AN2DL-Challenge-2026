"""Score night variants against D2_full on strict OOF folds 1-4 (predeclared gate, same as HP Wave 12).
Primary: 50/50 arithmetic blend with HP6, wF1 delta >= +0.003, group-bootstrap P(delta>0) >= 0.9, >=3/4 folds >=0.
Secondary: class-0 F1 delta >= +0.03 with blend wF1 drop <= 0.005. Guard: blend macro-F1 drop <= 0.005.
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

H = Path(__file__).resolve().parent
W = Path(os.environ.get("BASE", H.parents[0] / "wave11_foundation_optimization_20261128/phase2/jobs/D2_full"))
JOBS, TAG = os.environ.get("JOBS", "jobs"), os.environ.get("TAG", "variants")
PC = [f"p{i}" for i in range(10)]
hp6 = pd.read_csv(H.parents[0] / "wave12_adaptation_integration_20261128/oof/HP6.csv").set_index("id")


def oof(d):
    fr = pd.concat([pd.read_csv(d / f"fold{f}/clean_d4.csv") for f in (1, 2, 3, 4)]).set_index("id")
    return fr.loc[hp6.index]


def stats(y, p, fo):
    q = p.argmax(1); c = f1_score(y, q, average=None, labels=range(10), zero_division=0)
    return dict(wF1=f1_score(y, q, average="weighted"), macro=c.mean(), c0=c[0], c6=c[6], c7=c[7],
                folds=[f1_score(y[fo == f], q[fo == f], average="weighted") for f in (1, 2, 3, 4)])


base = oof(W); y = base.label.to_numpy(); fo = base.fold.to_numpy(); grp = base.group.to_numpy()
H6 = hp6[PC].to_numpy(); B = base[PC].to_numpy()
rows, out = [], {}
for d in sorted((H / JOBS).glob("D2_full_*")):
    if not all((d / f"fold{f}/completion.json").exists() for f in (1, 2, 3, 4)):
        continue
    V = oof(d)[PC].to_numpy()
    s_b, s_v = stats(y, .5 * B + .5 * H6, fo), stats(y, .5 * V + .5 * H6, fo)
    a_b, a_v = stats(y, B, fo), stats(y, V, fo)
    qb, qv = (.5 * B + .5 * H6).argmax(1), (.5 * V + .5 * H6).argmax(1)
    ug = np.unique(grp); rng = np.random.default_rng(0); idx = {g: np.flatnonzero(grp == g) for g in ug}; ds = []
    for _ in range(2000):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        ds.append(f1_score(y[ii], qv[ii], average="weighted") - f1_score(y[ii], qb[ii], average="weighted"))
    dlt = s_v["wF1"] - s_b["wF1"]; pf = np.subtract(s_v["folds"], s_b["folds"])
    prim = dlt >= .003 and np.mean(np.array(ds) > 0) >= .9 and (pf >= 0).sum() >= 3
    sec = (s_v["c0"] - s_b["c0"]) >= .03 and dlt >= -.005
    guard = (s_v["macro"] - s_b["macro"]) >= -.005
    out[d.name] = dict(standalone=a_v, standalone_base=a_b, blend=s_v, blend_base=s_b, delta=dlt, per_fold=pf.tolist(),
                       boot_p=float(np.mean(np.array(ds) > 0)), primary=bool(prim), secondary=bool(sec), guard=bool(guard),
                       verdict="PASS" if (prim or sec) and guard else "FAIL")
    rows.append(f"| {d.name} | {a_v['wF1']:.4f} ({a_v['wF1']-a_b['wF1']:+.4f}) | {s_v['wF1']:.4f} ({dlt:+.4f}) | "
                f"{np.mean(np.array(ds) > 0):.2f} | {' '.join(f'{x:+.3f}' for x in pf)} | {s_v['c0']-s_b['c0']:+.3f} | {out[d.name]['verdict']} |")
json.dump(out, open(H / f"{TAG}_results.json", "w"), indent=1, default=float)
txt = ("| variant | standalone wF1 (Δ) | +HP6 blend wF1 (Δ) | boot P>0 | per-fold Δ | class-0 F1 Δ | verdict |\n"
       "|---|---|---|---|---|---|---|\n" + "\n".join(rows) +
       f"\n\nBaseline D2_full standalone {stats(y, B, fo)['wF1']:.4f}, D2_full+HP6 {stats(y, .5*B+.5*H6, fo)['wF1']:.4f}\n")
open(H / f"{TAG.upper()}.md", "w").write(txt); print(txt)
