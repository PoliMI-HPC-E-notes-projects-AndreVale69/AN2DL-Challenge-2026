"""r50 for all strict development images (image-only, no labels used in the estimate)."""
import sys, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
from lpr_grid import morph_r50
IMG = sys.argv[1]; d = pd.read_csv(sys.argv[2])
def f(i):
    with Image.open(f"{IMG}/{i}.png") as im: return morph_r50(np.asarray(im.convert("RGB")))
with Pool(10) as p: d["r50"] = p.map(f, d.id, chunksize=16)
d[["id", "label", "fold", "group", "r50"]].to_csv("r50_strict.csv", index=False)
print(d.r50.describe()); print("zero", (d.r50 <= 0).sum())
for fo in (1, 2, 3, 4): print("fold", fo, "R_ref(train median)", d.r50[(d.fold != fo) & (d.r50 > 0)].median())
print(d.groupby("label").r50.median())
