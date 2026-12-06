"""Dense Morphology Supervision (DMS) targets, 2026-12-05 (Deep Research H1, Astra's qualification-first variant).

Targets are computed in the EXACT k11 log-polar coordinates the LP ConvNeXt-T sees (row i: r = 1.5*(128/1.5)**(i/223) px,
u = ln r; column j: theta = 2*pi*j/224). In (u, theta) a logarithmic spiral r = a*exp(b*theta) is a straight line
u = ln a + b*theta, so the local line angle alpha = atan2(du, dtheta) IS the pitch angle (sign = handedness).
Circles / smooth disc edges are horizontal (alpha = 0), bars / elongation along the major axis are vertical (alpha = 90 deg).
The log-polar map is conformal, so with physical spacings du = ln(128/1.5)/223 per row and dtheta = 2*pi/224 per column
the local geometry is isotropic.

Pipeline (label-free, per image; parameters FROZEN here before any qualification or real-data result):
  L  = mean(R,G,B) of the k11 log-polar view (channel-order invariant), float.
  S  = L / p99(L)                                       brightness normalisation by the galaxy's own peak level
  Rs = S - median_over_theta(S) per row                 removes the axisymmetric (smooth disc / bulge) component
  Ridge (bright, oriented): multiscale Hessian of Rs in physical (theta, u) units, sigma in {1.5, 2.5, 4} px,
       eigenvalues l1 <= l2; ridge = sigma^2-normalised max(0, -l1 - |l2|); along-ridge direction = eigvec of l2.
  Weight w = ridge * support, support = smoothed S above 1.5 x the outer-ring background (and r >= 4 px).
  Orientation target q = (cos 2a, sin 2a) (doubled angle: an arm and its reverse are the same orientation).
  Continuation c = |G_6 * (w q)| / (G_6 * w + eps)       local resultant length of the ridge orientation over ~6 px:
       high only when a ridge keeps one direction (an arm segment), low for blobs / noise / crossing structure.
Stored per image at 224x224: [w cos2a, w sin2a, w, ridge_n, c * min(1, w/W0), support] (float16). Training pools them
8x8 to the 28x28 stage-1 grid AFTER the same circular theta-shift / theta-flip as the image view; a flip negates the
w*sin2a channel (alpha -> -alpha), a shift rolls columns.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates

DU = np.log(128 / 1.5) / 223          # physical u-spacing per row
DT = 2 * np.pi / 224                  # physical theta-spacing per column
SIGMAS = (1.5, 2.5, 4.0)              # px
RHO_C = 6.0                           # continuation window (px)
W0 = 0.02                             # ridge weight scale for the continuation channel
R_IN = 4.0                            # ignore r < 4 px (interpolated core)
_r = 1.5 * (128 / 1.5) ** (np.arange(224) / 223)
_t = 2 * np.pi * np.arange(224) / 224
ROW_IN = int(np.searchsorted(_r, R_IN))
LPY = 127.5 + _r[:, None] * np.sin(_t)[None]; LPX = 127.5 + _r[:, None] * np.cos(_t)[None]


def k11_logpolar_gray(a, cy=127.5, cx=127.5):
    """k11 sampling (bilinear, nearest edge, uint8 rounding as k11) of the channel mean; optional centre (for tests)."""
    ys = cy + _r[:, None] * np.sin(_t)[None]; xs = cx + _r[:, None] * np.cos(_t)[None]
    a = a.astype(np.float32)
    ch = [map_coordinates(a[..., c], [ys, xs], order=1, mode="nearest").clip(0, 255).round() for c in range(3)]
    return np.mean(ch, 0)


def _gauss(x, s, order=(0, 0)):  # periodic in theta (axis 1), nearest in u (axis 0)
    return ndi.gaussian_filter(x, s, order=order, mode=("nearest", "wrap"))


def dense_from_lp(L):
    S = L / max(np.percentile(L, 99), 1.0)
    Rs = S - np.median(S, axis=1, keepdims=True)
    best = np.zeros_like(Rs); vu = np.zeros_like(Rs); vt = np.ones_like(Rs)
    for s in SIGMAS:
        # Hessian in physical units: axis0 = u (row), axis1 = theta (col); sigma^2 normalisation in px units
        Huu = _gauss(Rs, s, (2, 0)) / DU ** 2; Htt = _gauss(Rs, s, (0, 2)) / DT ** 2; Hut = _gauss(Rs, s, (1, 1)) / (DU * DT)
        scale = (s * DT) ** 2  # common physical normalisation (DT ~ DU)
        tr, det = Huu + Htt, Huu * Htt - Hut ** 2
        disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0)); l1, l2 = tr / 2 - disc, tr / 2 + disc
        rd = np.maximum(0, -l1 - np.abs(l2)) * scale
        # eigenvector of l2 (along-ridge): (Hut, l2 - Huu) in (theta, u) order -> components (vt, vu)
        # (H - l2 I) v = 0 with v = (v_u, v_t): Huu v_u + Hut v_t = l2 v_u  ->  v_u = Hut, v_t = l2 - Huu
        cand_u, cand_t = Hut, l2 - Huu
        bad = (np.abs(cand_u) + np.abs(cand_t)) < 1e-12
        cand_u = np.where(bad, 0.0, cand_u); cand_t = np.where(bad, 1.0, cand_t)
        m = rd > best; best = np.where(m, rd, best); vu = np.where(m, cand_u, vu); vt = np.where(m, cand_t, vt)
    alpha = np.arctan2(vu, vt)  # angle of the along-ridge direction from the theta axis (physical units)
    Sm = _gauss(S, 2.0); bg = np.median(Sm[-12:]); mad = np.median(np.abs(Sm[-12:] - bg)) + 1e-3
    support = (Sm > bg + max(0.015, 6 * mad)).astype(np.float32); support[:ROW_IN] = 0
    w = best * support
    c2, s2 = np.cos(2 * alpha), np.sin(2 * alpha)
    num = np.hypot(_gauss(w * c2, RHO_C), _gauss(w * s2, RHO_C)); den = _gauss(w, RHO_C) + 1e-6
    cont = (num / den) * np.minimum(1, _gauss(w, RHO_C) / W0)
    ridge_n = np.minimum(1, best / W0) * support
    return np.stack([w * c2, w * s2, w, ridge_n, cont * support, support]).astype(np.float32), alpha


def dense_targets(a):
    """a: HxWx3 uint8 (native 256x256). Returns (6,224,224) float32 target stack in k11 log-polar coordinates."""
    return dense_from_lp(k11_logpolar_gray(a))[0]


def summaries(T):
    """Per-image geometry summaries (for the conditional-information check). T: (6,224,224)."""
    wc, ws, w, rn, cont, sup = T
    tot = w.sum() + 1e-9; alpha = 0.5 * np.arctan2(ws, wc + 1e-12); p = np.degrees(np.abs(alpha))
    obl = (p >= 8) & (p <= 60)
    order = np.argsort(p.ravel()); cw = np.cumsum(w.ravel()[order]); med = p.ravel()[order][np.searchsorted(cw, cw[-1] / 2)] if cw[-1] > 0 else 0.
    hand = (ws * obl).sum() / ((w * obl).sum() + 1e-9)          # signed mean sin2a over oblique ridges
    band = [w[a_:b_].sum() / tot for a_, b_ in ((ROW_IN, 110), (110, 170), (170, 224))]
    return dict(pitch_med=med, obl_frac=(w * obl).sum() / tot, hand=abs(hand), ridge_energy=w.sum() / (sup.sum() + 1),
                cont_mean=(cont * w).sum() / tot, cont_obl=(cont * w * obl).sum() / ((w * obl).sum() + 1e-9),
                arm_evid=(w * cont * obl).sum() / (sup.sum() + 1), band_in=band[0], band_mid=band[1], band_out=band[2])


def pooled_pitch(T, mask_obl=False):
    """Ridge-weighted doubled-angle mean pitch (deg, signed) over the whole image (for synthetic tests)."""
    wc, ws, w = T[0], T[1], T[2]
    if mask_obl:
        p = np.degrees(np.abs(0.5 * np.arctan2(ws, wc + 1e-12))); m = (p >= 3) & (p <= 75); wc, ws = wc * m, ws * m
    return np.degrees(0.5 * np.arctan2(ws.sum(), wc.sum()))
