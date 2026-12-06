import sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_t4 import load, HP6, PC
T0 = load("base", 42); ids = T0.index; y = T0.loc[ids, "label"].to_numpy()
h = pd.read_csv(HP6).set_index("id").loc[ids, PC].to_numpy(); g = lambda a, ss: np.mean([load(a, s).loc[ids, PC].to_numpy() for s in ss], 0)
P = .35 * h + .65 * (g("lp", range(42, 50)) + g("cnb", range(42, 48)) + g("cnl", range(42, 50))) / 3; p = P.argmax(1); c = P.max(1)
R = Path("/home/andre/AN2DL-HP-foundation/data/train"); out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
def sheet(sel, name, n=24):
    sel = sel[np.argsort(-c[sel])][:n]; W = 160; im = Image.new("RGB", (6 * W, 4 * (W + 14)), "white"); d = ImageDraw.Draw(im)
    for k, i in enumerate(sel):
        a = Image.open(R / f"{ids[i]}.png").convert("RGB").resize((W, W)); x, yy = (k % 6) * W, (k // 6) * (W + 14)
        im.paste(a, (x, yy + 14)); d.text((x + 2, yy), f"{ids[i][-5:]} t{y[i]} p{p[i]} {c[i]:.2f}", fill="black")
    im.save(out / name)
sheet(np.flatnonzero((y == 0) & (p == 7)), "t0_p7.png"); sheet(np.flatnonzero((y == 7) & (p == 0)), "t7_p0.png")
sheet(np.flatnonzero((y == 6) & (p == 7)), "t6_p7.png"); sheet(np.flatnonzero((y == 7) & (p == 6)), "t7_p6.png")
sheet(np.flatnonzero((y == 0) & (p == 0)), "t0_ok.png")
