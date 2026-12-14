"""Reproduce the Section 11 examples using the delivered LP/LPL sampling grid.

Requires NumPy, SciPy, Pillow and Matplotlib. The M74 photograph is the credited
public illustration already included in figures/morphology, not challenge data.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
r = 1.5 * (128 / 1.5) ** (np.arange(224) / 223)
t = 2 * np.pi * np.arange(224) / 224
lp_y = 127.5 + r[:, None] * np.sin(t)[None]
lp_x = 127.5 + r[:, None] * np.cos(t)[None]

def logpolar(img):
    a = img.astype(np.float32)
    return np.stack([map_coordinates(a[..., c], [lp_y, lp_x], order=1, mode="nearest")
                     for c in range(3)], -1).clip(0, 255).round().astype(np.uint8)

y, x = np.indices((256, 256), dtype=float) - 127.5
radius = np.hypot(x, y)
angle = np.arctan2(y, x)
ring = np.abs(radius - 55) <= 2.5
ray = (np.abs(y - x) <= 3) & (x > 0) & (radius >= 4) & (radius <= 125)
# One logarithmic spiral, angle proportional to log radius; mask finite extent.
phase = (angle - 2.0 * np.log(np.maximum(radius, 1.5) / 7) + np.pi) % (2*np.pi) - np.pi
spiral = (np.abs(phase) * radius <= 3.2) & (radius >= 7) & (radius <= 125)

def synthetic(mask):
    a = np.zeros((256, 256, 3), dtype=np.uint8)
    a[:] = (17, 26, 40)
    a[mask] = (242, 182, 91)
    return a

plt.rcParams.update({"font.size": 10, "axes.labelsize": 9, "axes.titlesize": 11,
                     "font.family": "DejaVu Sans"})
def cart(ax, a):
    ax.imshow(a)
    ax.set_xticks([]); ax.set_yticks([])
    ax.plot(127.5, 127.5, '+', color='#71d9ce', ms=6, mew=1)
    ax.add_patch(plt.Circle((127.5,127.5), 128, fill=False, color='white', ls=':', lw=.7, alpha=.65))
def polar(ax, a):
    ax.imshow(a, extent=(0, 360, 224, 0), aspect='auto', interpolation='nearest')
    ax.set_xticks([0,90,180,270,360])
    ax.set_xticklabels(['0°','90°','180°','270°','360°'])
    ax.set_yticks([0,223]); ax.set_yticklabels(['1.5','128'])
    ax.set_xlabel('Angle (clockwise)')
fig, axes = plt.subplots(2, 3, figsize=(8.5, 5.2), layout='constrained')
for j,(name,mask) in enumerate([('Ring at fixed radius',ring),('Ray at fixed angle',ray),('Logarithmic spiral',spiral)]):
    a = synthetic(mask)
    cart(axes[0,j], a); axes[0,j].set_title(name)
    polar(axes[1,j],logpolar(a))
    if j==0:
        axes[0,j].set_ylabel('Cartesian input')
        axes[1,j].set_ylabel('Radius (px, log-spaced)')
fig.savefig(HERE/'fig_logpolar_shapes.png',dpi=180,facecolor='white')
plt.close(fig)

m74 = np.array(Image.open(HERE/'morphology'/'m74.jpg').convert('RGB').resize((256,256), Image.Resampling.BICUBIC))
rot = np.rot90(m74, -1)
lp = logpolar(m74)
lp_rot = logpolar(rot)
delta = np.abs(lp_rot.astype(int)-np.roll(lp,56,axis=1).astype(int))
assert delta.max() <= 1, delta.max()
fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),layout='constrained',gridspec_kw={'height_ratios':[1.35,1]})
for j,(title,a,p) in enumerate([('M74: original',m74,lp),('M74: 90° clockwise',rot,lp_rot)]):
    cart(axes[0,j],a); axes[0,j].set_title(title)
    polar(axes[1,j],p); axes[1,j].set_title('Log-polar' if j==0 else 'Log-polar: shifted by 56 columns')
    if j==0: axes[1,j].set_ylabel('Radius (px, log-spaced)')
fig.savefig(HERE/'fig_logpolar_m74.png',dpi=180,facecolor='white')
plt.close(fig)
print('Quarter-turn versus 56-column roll: maximum uint8 difference:',delta.max())
