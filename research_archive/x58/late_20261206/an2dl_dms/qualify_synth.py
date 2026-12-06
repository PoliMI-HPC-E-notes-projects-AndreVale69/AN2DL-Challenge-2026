"""DMS stage A0, synthetic qualification (X58 CPU, 2026-12-05). Gates FIXED before running:
 T1 pitch recovery: 2-arm log spirals, pitch {10,15,20,30,40} deg x handedness +-1 x 4 rotations, disc+bulge+noise:
    median |est - true| <= 10 deg for every pitch value.
 T2 no-arm negatives (smooth exp disc, inclined disc q=.5, edge-on q=.25, Sersic n=4 elliptical q=.7, bar+disc, ring+disc),
    4 orientations each: arm evidence (ridge x continuation x oblique pitch, per galaxy support) <= 0.25 x the median of the
    spirals' arm evidence, for EVERY negative family (this is the smooth-rim failure Astra measured: coherence .99 on a disc).
 T3 robustness: Gaussian blur sigma .8 px, and centre offset (3, -2) px: median pitch error <= 10 deg (pooled over T1 set).
 T4 mirror: horizontal mirror flips the handedness sign in >= 90% of spirals and changes |pitch| by <= 5 deg (median).
"""
import json, sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, __import__("os").path.dirname(__file__))
from dms_targets import dense_from_lp, k11_logpolar_gray, summaries, pooled_pitch

Y, X = np.mgrid[0:256, 0:256] - 127.5
rng = np.random.default_rng(0)


def to_rgb(I, noise=2.0):
    I = 230 * I / I.max() + rng.normal(0, noise, I.shape) + 6
    return np.repeat(np.clip(I, 0, 255).astype(np.uint8)[..., None], 3, -1)


def rot(rx, ry, ang): c, s = np.cos(ang), np.sin(ang); return c * rx + s * ry, -s * rx + c * ry


def spiral(pitch_deg, hand=1, ang=0.0, m=2, h=22.0, amp=1.2):
    x, y = rot(X, Y, ang); r = np.hypot(x, y) + 1e-6; th = np.arctan2(y, x)
    phase = m * (th - hand * np.log(r / 6) / np.tan(np.radians(pitch_deg)))
    arms = ((1 + np.cos(phase)) / 2) ** 4 * np.clip((r - 6) / 10, 0, 1)
    return np.exp(-r / h) * (1 + amp * arms) + 1.5 * np.exp(-(r / 4) ** 2)


def ell(q, ang, h=22.0, n=1):
    x, y = rot(X, Y, ang); r = np.hypot(x, y / q)
    return np.exp(-r / h) if n == 1 else np.exp(-7.67 * (r / 30) ** 0.25)  # exponential disc or de Vaucouleurs (re 30 px)


def negatives(ang):
    r = np.hypot(X, Y)
    xb, yb = rot(X, Y, ang)
    return {"smooth_disc": np.exp(-r / 22) + 1.5 * np.exp(-(r / 4) ** 2),
            "inclined_q.5": ell(.5, ang) + 1.5 * np.exp(-(r / 4) ** 2),
            "edge_on_q.25": ell(.25, ang),
            "elliptical_n4": ell(.7, ang, n=4),
            "bar_disc": np.exp(-r / 22) + 1.2 * np.exp(-(xb / 22) ** 2 - (yb / 5) ** 2),
            "ring_disc": np.exp(-r / 22) + 0.8 * np.exp(-((r - 40) / 4) ** 2)}


def T(img, **k): return dense_from_lp(k11_logpolar_gray(img, **k))[0]
def perr(est, true): d = abs(abs(est) - true); return d
res = {}
# T1 + T3 + T4
e1, e_blur, e_off, flips, dmir = {p: [] for p in (10, 15, 20, 30, 40)}, [], [], [], []
spiral_evid = []
for p in (10, 15, 20, 30, 40):
    for hand in (1, -1):
        for ang in (0, .7, 1.9, 3.1):
            I = spiral(p, hand, ang); img = to_rgb(I); t = T(img); est = pooled_pitch(t, True)
            e1[p].append(perr(est, p)); spiral_evid.append(summaries(t)["arm_evid"])
            tb = T(to_rgb(ndi.gaussian_filter(I, .8))); e_blur.append(perr(pooled_pitch(tb, True), p))
            to = T(img, cy=127.5 + 3, cx=127.5 - 2); e_off.append(perr(pooled_pitch(to, True), p))
            tm = T(img[:, ::-1]); em = pooled_pitch(tm, True)
            flips.append(np.sign(em) == -np.sign(est) and est != 0); dmir.append(abs(abs(em) - abs(est)))
            res.setdefault("signed_examples", []).append((p, hand, round(float(est), 2)))
res["T1_median_err_deg"] = {p: round(float(np.median(v)), 2) for p, v in e1.items()}
res["T1_pass"] = all(np.median(v) <= 10 for v in e1.values())
res["T3_blur_median_err"] = round(float(np.median(e_blur)), 2); res["T3_offset_median_err"] = round(float(np.median(e_off)), 2)
res["T3_pass"] = np.median(e_blur) <= 10 and np.median(e_off) <= 10
res["T4_flip_rate"] = float(np.mean(flips)); res["T4_abs_pitch_change_median"] = round(float(np.median(dmir)), 2)
res["T4_pass"] = np.mean(flips) >= .9 and np.median(dmir) <= 5
# T2
sp_med = float(np.median(spiral_evid)); neg = {}
for ang in (0, .5, 1.3, 2.4):
    for k, I in negatives(ang).items(): neg.setdefault(k, []).append(summaries(T(to_rgb(I)))["arm_evid"])
res["T2_spiral_median_evidence"] = sp_med
res["T2_negative_max_ratio"] = {k: round(float(np.max(v) / sp_med), 3) for k, v in neg.items()}
res["T2_pass"] = all(np.max(v) <= .25 * sp_med for v in neg.values())
res["ALL_PASS"] = bool(res["T1_pass"] and res["T2_pass"] and res["T3_pass"] and res["T4_pass"])
res["signed_examples"] = res["signed_examples"][::8]
print(json.dumps(res, indent=1, default=float))
json.dump(res, open(__import__("os").path.join(__import__("os").path.dirname(__file__), "qualify_synth.json"), "w"), indent=1, default=float)
