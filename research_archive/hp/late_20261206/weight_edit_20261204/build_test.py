"""Test-side builder: rebuild deployed S-next-13b exactly from member test probabilities, then apply
head edits (per-model temperature T and class bias delta, exact final-layer edits) fitted on strict
OOF folds 1-4 and write a candidate submission.
  build_test.py E2  -> per-model T+bias by NLL, fitted on all four folds (nested estimate in results_nested.json)
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import softmax
import weight_edit as w

I = w.I; F = I / "dell_final"; PC = w.PC
REF = I / "k21_submit/S-next-13_k21ctl42-43-44_tpu_b/probabilities.csv"
ids = pd.read_csv(REF).id


def probs(p):
    t = pd.read_csv(p).set_index("id").loc[ids, PC].to_numpy(np.float64)
    assert t.shape == (14736, 10) and np.isfinite(t).all() and np.allclose(t.sum(1), 1, atol=1e-3), p
    return t


T = I / "score/kaggle/dl_k21/out"; tid = pd.read_csv(T / "test_ids.csv").id
TEST = {"hp6": [probs(F / "final_s_next7_20261130/hp6_rgb_probabilities.csv")],
        # ctl test = mean of its four fold models per seed (as deployed in 13b); edit is applied per fold model
        "ctl": [pd.DataFrame(np.load(T / f"ctl_s{s}/test_fold{f}.npy").astype(np.float64), index=tid).loc[ids].to_numpy() for s in (42, 43, 44) for f in (1, 2, 3, 4)],
        "lp": [probs(F / f"final_lp_20261201/d2_s{s}_probabilities.csv") for s in (42, 43, 44)],
        "cnb": [probs(F / f"final_cnb_20261130/d2_s{s}_probabilities.csv") for s in (42, 43)],
        "cnl": [probs(F / f"final_cnl_20261130/d2_s{s}_probabilities.csv") for s in (42, 43, 44)]}
TLOG = {g: [np.log(np.clip(p, w.EPS, 1) / np.clip(p, w.EPS, 1).sum(1, keepdims=True)) for p in ps] for g, ps in TEST.items()}


def tblend(edit=None):
    q = {}
    for g, ls in TLOG.items():
        Tg, d = (edit or {}).get(g, (1.0, np.zeros(10)))
        q[g] = np.mean([softmax(l / Tg + d, 1) for l in ls], 0)
    return .35 * (q["hp6"] + q["ctl"]) / 2 + .65 * (q["lp"] + q["cnb"] + q["cnl"]) / 3


ref = pd.read_csv(REF).set_index("id").loc[ids, PC].to_numpy()
R = tblend(); err = np.abs(R - ref).max(); print("13b rebuild max abs err", err); assert err < 1e-4


def write(tag, P, info):
    out = w.H / "submissions" / tag; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(P, columns=PC).assign(id=ids)[["id", *PC]].to_csv(out / "probabilities.csv", index=False)
    pd.DataFrame({"id": ids, "label": P.argmax(1)}).to_csv(out / "submission.csv", index=False)
    info.update(changed_vs_13b=int((P.argmax(1) != R.argmax(1)).sum()), class_counts=np.bincount(P.argmax(1), minlength=10).tolist(),
                class_counts_13b=np.bincount(R.argmax(1), minlength=10).tolist())
    json.dump(info, open(out / "provenance.json", "w"), indent=1); print(tag, json.dumps(info)); return out


if __name__ == "__main__":
    v = sys.argv[1]
    allr = np.arange(w.N)
    if v == "E2":
        e = w.edit_nll(allr, True)
        nested = json.load(open(w.H / "results_nested.json"))["E2_temp_bias_nll"]
        write("S-next-14_E2_headedit", tblend(e), dict(edit={g: (round(t, 3), np.round(d, 3).tolist()) for g, (t, d) in e.items()},
              oof_nested=dict(d=nested["d"], P=nested["P"], folds=nested["folds"])))
