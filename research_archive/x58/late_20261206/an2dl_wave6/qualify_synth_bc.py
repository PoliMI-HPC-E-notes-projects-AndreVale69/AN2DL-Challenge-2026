"""Wave 6 synthetic qualification for Task B (S1-S6) and Task C (T1-T5); gates exactly as PREREG.md."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(Path.home() / "an2dl_dms"))
from w6feats import conn_features, topo_features
from dms_targets import k11_logpolar_gray, dense_from_lp, summaries

Y, X = np.mgrid[0:256, 0:256] - 127.5
rng = np.random.default_rng(0)
def rot(x, y, a): c, s = np.cos(a), np.sin(a); return c * x + s * y, -s * x + c * y
def to_img(I, noise=2.0, bgoff=0.):
    I = 230 * I / I.max() + rng.normal(0, noise, I.shape) + 6 + bgoff
    return np.repeat(np.clip(I, 0, 255).astype(np.uint8)[..., None], 3, -1)
def spiral(p, hand=1, ang=0., m=2, gaps=None, pvar=None, cx=0., cy=0.):
    x, y = rot(X - cx, Y - cy, ang); r = np.hypot(x, y) + 1e-6; th = np.arctan2(y, x)
    if pvar is None: ph = np.log(r / 6) / np.tan(np.radians(p))
    else:  # pitch varies linearly in ln r from pvar[0] (r=6) to pvar[1] (r=90): integrate dtheta/dlnr = 1/tan(pitch)
        u = np.log(np.clip(r, 6, 90) / 6); U = np.log(90 / 6); grid = np.linspace(0, U, 400)
        pit = np.radians(pvar[0] + (pvar[1] - pvar[0]) * grid / U); cum = np.concatenate([[0], np.cumsum(np.diff(grid) / np.tan(pit[1:]))])
        ph = np.interp(u, grid, cum)
    arms = ((1 + np.cos(m * (th - hand * ph))) / 2) ** 4 * np.clip((r - 6) / 10, 0, 1)
    if gaps is not None: arms = arms * gaps(r, th)
    return np.exp(-r / 22) * (1 + 1.2 * arms) + 1.5 * np.exp(-(r / 4) ** 2)
def L_of(img, **k): return k11_logpolar_gray(img, **k)
def C(img, **k): return conn_features(L_of(img, **k))
def pit_err(f, p): return abs(f["conn_pitch1"] - p)
res = {}

# ---------- Task B ----------
S1 = {p: [] for p in (10, 15, 20, 30, 40)}; narm = []; sp_ex = []; rot_cv = []; flips = []; blur_e = []; noise_e = []; off_e = []; blur_r = []; noise_r = []; off_r = []
for p in S1:
    for m in (2, 3):
        for hand in (1, -1):
            I = spiral(p, hand, .3 * m + .5 * hand, m); img = to_img(I); f = C(img)
            S1[p].append(pit_err(f, p)); narm.append(f["conn_narms"] == m); sp_ex.append(f["conn_excess"])
            fb = C(to_img(ndi.gaussian_filter(I, .8))); fn = C(to_img(I, noise=4)); fo = C(img, cy=127.5 + 3, cx=127.5 - 2)
            blur_e.append(pit_err(fb, p)); noise_e.append(pit_err(fn, p)); off_e.append(pit_err(fo, p))
            blur_r.append(fb["conn_excess"] / f["conn_excess"]); noise_r.append(fn["conn_excess"] / f["conn_excess"]); off_r.append(fo["conn_excess"] / f["conn_excess"])
            fm = C(img[:, ::-1]); flips.append(fm["conn_hand"] == -f["conn_hand"] and f["conn_hand"] != 0)
            if m == 2 and hand == 1:
                ex = [C(to_img(spiral(p, hand, a, m)))["conn_excess"] for a in (0, .8, 1.7, 2.9)]; rot_cv.append(np.std(ex) / np.mean(ex))
sp_med = float(np.median(sp_ex))
res["S1_pitch_median_err"] = {p: round(float(np.median(v)), 2) for p, v in S1.items()}; res["S1_narm_rate"] = float(np.mean(narm))
res["S1_pass"] = all(np.median(v) <= 10 for v in S1.values()) and np.mean(narm) >= .6
neg = {}
for a in (0, .5, 1.3, 2.4):
    r = np.hypot(X, Y); xb, yb = rot(X, Y, a); xe, ye = rot(X, Y, a)
    fams = {"smooth_disc": np.exp(-r / 22) + 1.5 * np.exp(-(r / 4) ** 2), "inclined_q.5": np.exp(-np.hypot(xe, ye / .5) / 22) + 1.5 * np.exp(-(r / 4) ** 2),
            "edge_on_q.25": np.exp(-np.hypot(xe, ye / .25) / 22), "devauc_q.7": np.exp(-7.67 * (np.hypot(xe, ye / .7) / 30) ** .25),
            "bar_disc": np.exp(-r / 22) + 1.2 * np.exp(-(xb / 22) ** 2 - (yb / 5) ** 2), "ring_disc": np.exp(-r / 22) + .8 * np.exp(-((r - 40) / 4) ** 2)}
    for k, I in fams.items(): neg.setdefault(k, []).append(C(to_img(I))["conn_excess"])
res["S2_neg_max_ratio"] = {k: round(float(max(v) / sp_med), 3) for k, v in neg.items()}; res["S2_pass"] = all(max(v) <= .25 * sp_med for v in neg.values())
# S3: radial-band scramble in log-polar (16-row bands randomly rolled in theta)
cont_r, ex_r = [], []
for p in (10, 20, 30):
    for a in (0, 1.1, 2.2):
        img = to_img(spiral(p, 1, a)); L = L_of(img); Ls = L.copy()
        for b in range(0, 224, 16): Ls[b:b + 16] = np.roll(L[b:b + 16], rng.integers(224), axis=1)
        ci = summaries(dense_from_lp(L)[0])["cont_obl"]; cs = summaries(dense_from_lp(Ls)[0])["cont_obl"]
        cont_r.append(cs / ci); ex_r.append(conn_features(Ls)["conn_excess"] / conn_features(L)["conn_excess"])
res["S3_cont_ratio_median"] = round(float(np.median(cont_r)), 3); res["S3_excess_ratio_median"] = round(float(np.median(ex_r)), 3)
res["S3_pass"] = abs(np.median(cont_r) - 1) <= .25 and np.median(ex_r) <= .5
# S4 fragmented arms
fr = []
for p in (10, 20, 30):
    for a in (0, 1.4):
        g = rng.uniform(0, 2 * np.pi, 6)
        gaps = lambda r, th, g=g: np.prod([1 - np.exp(-((np.mod(th + np.log(r) - gg + np.pi, 2 * np.pi) - np.pi) / .35) ** 2) for gg in g], 0)
        fr.append(C(to_img(spiral(p, 1, a, gaps=gaps)))["conn_excess"] / C(to_img(spiral(p, 1, a)))["conn_excess"])
res["S4_frag_ratio_median"] = round(float(np.median(fr)), 3); res["S4_pass"] = np.median(fr) >= .5
# S5 variable pitch: compare pitch on inner vs outer half of the best path
vp = []
for a in (0, .7, 1.5, 2.3, 3.0):
    for hand in (1, -1): vp.append(C(to_img(spiral(None, hand, a, pvar=(15, 35))))["conn_pitch_trend"] > 0)
res["S5_outer_gt_inner_rate"] = float(np.mean(vp)); res["S5_pass"] = np.mean(vp) >= .8
res["S6"] = dict(blur_err=float(np.median(blur_e)), noise_err=float(np.median(noise_e)), offset_err=float(np.median(off_e)),
                 blur_ratio=float(np.median(blur_r)), noise_ratio=float(np.median(noise_r)), offset_ratio=float(np.median(off_r)),
                 rot_cv_median=float(np.median(rot_cv)), flip_rate=float(np.mean(flips)))
img = to_img(spiral(20, 1, .4)); img_c = img.copy(); img_c[..., 0] = np.clip(img_c[..., 0].astype(int) + 0, 0, 255)
perm_same = C(img) == C(img[..., [2, 0, 1]])
s6 = res["S6"]; res["S6_pass"] = bool(max(s6["blur_err"], s6["noise_err"], s6["offset_err"]) <= 10 and all(.7 <= s6[k] <= 1.3 for k in ("blur_ratio", "noise_ratio", "offset_ratio"))
                                       and s6["rot_cv_median"] <= .10 and s6["flip_rate"] >= .9 and perm_same)
res["B_SYNTH_PASS"] = bool(all(res[k] for k in ("S1_pass", "S2_pass", "S3_pass", "S4_pass", "S5_pass", "S6_pass")))

# ---------- Task C ----------
def sersic(cx, cy, re, amp=1., q=1., a=0.):
    x, y = rot(X - cx, Y - cy, a); return amp * np.exp(-7.67 * ((np.hypot(x, y / q) / re) ** .25 - 1)) / np.exp(7.67) * 1e3
def disc(cx=0, cy=0, h=22, amp=1.): r = np.hypot(X - cx, Y - cy); return amp * (np.exp(-r / h) + 1.5 * np.exp(-(r / 4) ** 2))
T = lambda I, **k: topo_features(to_img(I, **k))
single = [disc(), sersic(0, 0, 20), sersic(0, 0, 25, q=.6, a=.5), spiral(20, 1, .3), spiral(12, -1, 1.2, m=3), disc(h=15)]
res["T1_single_rate"] = float(np.mean([T(I)["topo_nnuc"] == 1 for I in single])); res["T1_pass"] = res["T1_single_rate"] >= .9
mg, seps, errs, br = [], [], [], []
for sep in (20, 28, 36, 44, 50):
    for ratio in (1, 2, 3):
        for a in (0, 1.2):
            dx, dy = sep / 2 * np.cos(a), sep / 2 * np.sin(a)
            I = disc(-dx, -dy, h=10) + disc(dx, dy, h=10, amp=1 / ratio); f = T(I); mg.append(f["topo_nnuc"] >= 2)
            # topo_sep is normalised by r_eq; recover px separation for the error check from the raw features
            seps.append(sep); br.append(f["topo_bridge"]); errs.append(abs(f["diag_seppx"] - sep) if f["topo_nnuc"] >= 2 else np.inf)
res["T2_detect_rate"] = float(np.mean(mg)); rho = spearmanr(seps, br).correlation; res["T2_bridge_vs_sep_spearman"] = float(rho)
res["T2_sep_err_median_px"] = float(np.median(errs))
res["T2_pass"] = res["T2_detect_rate"] >= .9 and rho <= -.8 and np.median(errs) <= 3
st = []
for rr_ in (40, 55, 70, 80):
    for a in (0, 2.0):
        I = disc() + 3 * np.exp(-((X - rr_ * np.cos(a)) ** 2 + (Y - rr_ * np.sin(a)) ** 2) / (2 * 1.2 ** 2)); f = T(I)
        st.append(f["topo_nnuc"] == 1 and f["topo_nstar"] >= 1)
res["T3_star_rate"] = float(np.mean(st)); res["T3_pass"] = res["T3_star_rate"] >= .8
tl = []
for a in (0, 1.5, 3.0, 4.5):
    base = disc(); x, y = rot(X, Y, a); r = np.hypot(x, y); th = np.arctan2(y, x)
    tail = .25 * np.exp(-((th - (r - 20) / 60) / .15) ** 2) * (r > 20) * (r < 105) * np.exp(-r / 80)
    tl.append(T(base + tail)["topo_aniso"] >= 2 * T(base)["topo_aniso"])
res["T4_tail_rate"] = float(np.mean(tl)); res["T4_pass"] = res["T4_tail_rate"] >= .8
stab = []
cases = single + [disc(-12, 0, h=10) + disc(12, 0, h=10, amp=.6), disc(-20, 5, h=10) + disc(20, -5, h=10)]
for I in cases:
    n0 = T(I)["topo_nnuc"]
    for v in (dict(noise=4.), dict(bgoff=5.)): stab.append(T(I, **v)["topo_nnuc"] == n0)
    stab.append(topo_features(to_img(ndi.gaussian_filter(I, .8)))["topo_nnuc"] == n0)
    stab.append(topo_features(to_img(ndi.shift(I, (3, 0), order=1)))["topo_nnuc"] == n0)
res["T5_stable_rate"] = float(np.mean(stab)); res["T5_pass"] = res["T5_stable_rate"] >= .9
res["C_SYNTH_PASS"] = bool(all(res[k] for k in ("T1_pass", "T2_pass", "T3_pass", "T4_pass", "T5_pass")))
print(json.dumps(res, indent=1, default=float)); json.dump(res, open(HERE / "qualify_synth_bc.json", "w"), indent=1, default=float)
