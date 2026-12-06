"""Corruption replay of the tone-robust LP arms: standalone and in the 10c blend (LP slot replaced), deployed policy."""
import numpy as np
RR = "/home/andre/an2dl_regen/replay"
exec(open(f"{RR}/score_blend.py").read().split("M = {k")[0])
from sklearn.metrics import f1_score
w = lambda p: f1_score(y, p, average="weighted")
M = {k: member(v) for k, v in MEMBERS.items()}
for a in ("lpaug", "lpcons"):
    M[a] = member([f"{RR}/dl_rpl_lptone/out/{a}_s{s}_fold{{f}}.npz" for s in (42, 43, 44)])
for k in ("LP", "lpaug", "lpcons"):
    A = M[k]; bl = .35 * M["HP6"] + .65 * (A + M["B"] + M["L"]) / 3
    print(f"{k:7s} standalone clean {w(A[0,1].argmax(-1)):.4f} " + " ".join(f"{v}:{w(A[i,1].argmax(-1)) - w(A[0,1].argmax(-1)):+.4f}" for i, v in enumerate(V) if i))
    print(f"{'':7s} blend      clean {w(bl[0,1].argmax(-1)):.4f} " + " ".join(f"{v}:{w(bl[i,1].argmax(-1)) - w(bl[0,1].argmax(-1)):+.4f}" for i, v in enumerate(V) if i)
          + f" | mixT abs {w(bl[5,1].argmax(-1)):.4f}")
