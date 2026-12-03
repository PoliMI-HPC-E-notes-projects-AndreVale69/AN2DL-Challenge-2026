import sys, re
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, HP6, PC
src = open("kernel17/run.py").read(); a = src.index("    from scipy import ndimage as ndi"); b = src.index("    MF = {}")
exec("\n".join(l[4:] for l in src[a:b].splitlines()))
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([load(a, s).loc[ids, PC].to_numpy() for s in ss], 0)
P = .35 * h + .65 * (g("lp", range(42, 50)) + g("cnb", range(42, 48)) + g("lpl", range(42, 46))) / 3; e = P.argmax(1) != y
F = pd.DataFrame([morph(np.asarray(Image.open(f"/home/andre/AN2DL-HP-foundation/data/train/{i}.png").convert("RGB"))) for i in ids])
for c, (k, side) in {0: ("bright", "top"), 6: ("r50", "bottom"), 7: ("blue", "bottom")}.items():
    s = y == c; v = F[k].to_numpy()[s]; ee = e[s]; lo, hi = np.quantile(v, [.25, .75])
    adv = v >= hi if side == "top" else v <= lo; opp = v <= lo if side == "top" else v >= hi
    print(c, k, side, "adverse errors", f"{ee[adv].sum()}/{adv.sum()}", "opposite", f"{ee[opp].sum()}/{opp.sum()}", "median wrong/right", round(np.median(v[ee]), 3), round(np.median(v[~ee]), 3))
