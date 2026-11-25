"""Preprocessing and interpretable morphology features for galaxy images (NumPy/SciPy only).

Definitions follow standard non-parametric galaxy morphology:
* Concentration C = 5 log10(r80 / r20)                      (Bershady et al. 2000; Conselice 2003)
* Asymmetry A = sum|I - I_180| / sum|I|                        (Conselice 2003, without noise correction)
* Smoothness/clumpiness S = sum(I - I_smooth)_+ / sum I        (Conselice 2003)
* Gini coefficient of pixel fluxes, M20 second-moment index    (Lotz, Primack & Madau 2004)
* Image moments: centroid, covariance -> axis ratio q = sqrt(l2/l1), eccentricity sqrt(1 - l2/l1)
* Azimuthal Fourier modes A_m of the light in annuli (bars: m = 2, lopsidedness: m = 1)
* Rotation-invariant radial power spectrum (texture) and orientation-normalised HOG.

All functions take a single RGB uint8 image and an optional boolean ``invalid`` mask
(e.g. the estimated alien overlay). Invalid pixels are excluded or replaced by the sky
level. Degenerate cases (empty segmentation, zero flux) return finite fallback values and
set ``seg_fail = 1`` instead of raising.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as nd

EPS = 1e-6


# ---------------------------------------------------------------------------
# Photometric preprocessing
# ---------------------------------------------------------------------------
def sky_and_noise(gray: np.ndarray, invalid: np.ndarray | None = None, ring: int = 16):
    """Robust sky level (median) and noise (1.4826 * MAD) from the image border ring."""
    border = np.zeros(gray.shape, bool)
    border[:ring], border[-ring:], border[:, :ring], border[:, -ring:] = True, True, True, True
    if invalid is not None:
        border &= ~invalid
    v = gray[border] if border.sum() > 100 else gray.ravel()
    sky = float(np.median(v))
    noise = float(1.4826 * np.median(np.abs(v - sky)))
    return sky, max(noise, 0.5)


def normalise(rgb: np.ndarray, invalid: np.ndarray | None = None, mode: str = "sky"):
    """Per-image photometric normalisation of an RGB image, returning float32 (H, W, 3).

    mode="none"  : raw values / 255
    mode="sky"   : (I - sky_c) / sky_c per channel. Removes additive sky and a multiplicative
                   gain (I' = a I + b => the ratio is unchanged if b << a * sky), so a
                   brightness-stretched copy maps close to its source.
    mode="noise" : (I - sky_c) / noise_c, flux in units of the background noise (SNR map).
    Invalid (overlay) pixels are set to 0 (= sky level) after normalisation.
    """
    x = rgb.astype(np.float32)
    if mode == "none":
        out = x / 255.0
    else:
        out = np.empty_like(x)
        for c in range(3):
            sky, noise = sky_and_noise(x[..., c], invalid)
            out[..., c] = (x[..., c] - sky) / (max(sky, 1.0) if mode == "sky" else noise)
    if invalid is not None:
        out[invalid] = 0.0
    return out


def asinh_stretch(x: np.ndarray, beta: float = 1.0):
    """Lupton-style arcsinh stretch: linear for faint flux (|x| << beta), logarithmic for bright."""
    return np.arcsinh(x / beta)


def harmonic_inpaint(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Classical harmonic inpainting: solve the discrete Laplace equation (4-neighbour stencil)
    inside ``mask`` with Dirichlet boundary values from the visible pixels, per channel.

    This is the smoothest interpolation of the boundary. It *invents* values inside the mask and
    cannot recover occluded structure (approximation, not recovery).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    img = np.asarray(img, dtype=np.float64)
    out = img.copy()
    if not mask.any():
        return out
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    n = len(ys)
    idx = -np.ones((H, W), int)
    idx[ys, xs] = np.arange(n)
    rows, cols, vals = [np.arange(n)], [np.arange(n)], [np.zeros(n)]
    rhs = np.zeros((n,) + img.shape[2:])
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ny, nx = ys + dy, xs + dx
        inside = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        vals[0][inside] += 1.0  # degree on the diagonal
        k = np.nonzero(inside)[0]
        unknown = mask[ny[k], nx[k]]
        rows.append(k[unknown]); cols.append(idx[ny[k[unknown]], nx[k[unknown]]]); vals.append(-np.ones(unknown.sum()))
        known = k[~unknown]
        np.add.at(rhs, known, img[ny[known], nx[known]])
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsc()
    out[ys, xs] = spsolve(A, rhs).reshape((n,) + img.shape[2:])
    return out


# ---------------------------------------------------------------------------
# Segmentation and geometric helpers
# ---------------------------------------------------------------------------
def segment_galaxy(img: np.ndarray, noise: float, k: float = 2.0, smooth: float = 1.5):
    """Segment the galaxy closest to the image centre.

    img: background-subtracted float image. The image is smoothed with a Gaussian
    (sigma = smooth px) and thresholded at k times the smoothed noise level. The connected
    component that contains the centre, or else the largest component within 40 px of it,
    is returned. Returns (mask, failed_flag).
    """
    sm = nd.gaussian_filter(img, smooth)
    # Noise of a Gaussian-smoothed white-noise field: sigma / (2 sqrt(pi) s).
    thr = k * noise / (2 * np.sqrt(np.pi) * smooth)
    lab, n = nd.label(sm > thr)
    H, W = img.shape
    if n == 0:
        return _central_disc(H, W, 6), True
    cl = lab[H // 2, W // 2]
    if cl == 0:
        sizes = nd.sum(np.ones_like(sm), lab, index=np.arange(1, n + 1))
        coms = np.array(nd.center_of_mass(np.ones_like(sm), lab, index=np.arange(1, n + 1)))
        dist = np.hypot(coms[:, 0] - H / 2, coms[:, 1] - W / 2)
        ok = (dist < 40) & (sizes >= 20)
        if not ok.any():
            return _central_disc(H, W, 6), True
        cl = 1 + np.argmax(np.where(ok, sizes, -1))
    mask = nd.binary_fill_holes(lab == cl)
    if mask.sum() < 10:
        return _central_disc(H, W, 6), True
    return mask, False


def _central_disc(H, W, r):
    yy, xx = np.mgrid[:H, :W]
    return (yy - H / 2) ** 2 + (xx - W / 2) ** 2 <= r * r


def moments(img: np.ndarray, mask: np.ndarray):
    """Flux-weighted centroid and eigen-decomposition of the second-moment matrix."""
    w = np.clip(img, 0, None) * mask
    tot = w.sum()
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    if tot <= EPS:
        return img.shape[0] / 2, img.shape[1] / 2, 1.0, 1.0, 0.0
    cy, cx = (w * yy).sum() / tot, (w * xx).sum() / tot
    syy = (w * (yy - cy) ** 2).sum() / tot
    sxx = (w * (xx - cx) ** 2).sum() / tot
    sxy = (w * (yy - cy) * (xx - cx)).sum() / tot
    ev, evec = np.linalg.eigh(np.array([[syy, sxy], [sxy, sxx]]))
    l2, l1 = max(ev[0], EPS), max(ev[1], EPS)
    theta = np.arctan2(evec[0, 1], evec[1, 1])  # major-axis angle w.r.t. the x axis (image rows down)
    return cy, cx, l1, l2, theta


def growth_radii(img, cy, cx, rmax, fractions=(0.2, 0.5, 0.8)):
    """Radii containing the given fractions of the flux within a circular aperture of radius rmax."""
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    r = np.hypot(yy - cy, xx - cx)
    sel = r <= rmax
    rr, ff = r[sel], np.clip(img[sel], 0, None)
    order = np.argsort(rr)
    cum = np.cumsum(ff[order])
    if cum[-1] <= EPS:
        return [1.0] * len(fractions)
    return [float(rr[order][np.searchsorted(cum, f * cum[-1])]) + 0.5 for f in fractions]


def gini(values):
    """Gini coefficient of non-negative pixel fluxes (0 = uniform, 1 = all flux in one pixel)."""
    v = np.sort(np.abs(values))
    n = len(v)
    if n < 2 or v.sum() <= EPS:
        return 0.0
    i = np.arange(1, n + 1)
    return float(((2 * i - n - 1) * v).sum() / (v.mean() * n * (n - 1)))


def m20(img, mask, cy, cx):
    """Normalised second moment of the brightest 20 % of the flux (Lotz et al. 2004)."""
    yy, xx = np.nonzero(mask)
    f = np.clip(img[yy, xx], 0, None)
    if f.sum() <= EPS:
        return 0.0
    mi = f * ((yy - cy) ** 2 + (xx - cx) ** 2)
    order = np.argsort(-f)
    cum = np.cumsum(f[order])
    top = order[: max(1, np.searchsorted(cum, 0.2 * cum[-1]) + 1)]
    return float(np.log10(max(mi[top].sum(), EPS) / max(mi.sum(), EPS)))


def recentre(img, cy, cx):
    """Shift image so that (cy, cx) moves to the geometric centre (bilinear, zero padding)."""
    H, W = img.shape
    return nd.shift(img, ((H - 1) / 2 - cy, (W - 1) / 2 - cx), order=1, mode="constant", cval=0.0)


def azimuthal_modes(img, cy, cx, r_in, r_out, m_max=4):
    """Normalised azimuthal Fourier amplitudes |a_m| / a_0 of the light in an annulus."""
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    r = np.hypot(yy - cy, xx - cx)
    phi = np.arctan2(yy - cy, xx - cx)
    sel = (r >= r_in) & (r < r_out)
    f = np.clip(img[sel], 0, None)
    a0 = f.sum()
    if a0 <= EPS or sel.sum() < 20:
        return [0.0] * m_max
    return [float(np.abs((f * np.exp(-1j * m * phi[sel])).sum()) / a0) for m in range(1, m_max + 1)]


def radial_power_spectrum(img, n_bins=8):
    """Rotation-invariant texture: fraction of Fourier power in log-spaced radial frequency rings."""
    P = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2
    H, W = img.shape
    yy, xx = np.mgrid[:H, :W]
    fr = np.hypot(yy - H / 2, xx - W / 2) / (H / 2)
    edges = np.geomspace(1 / (H / 2), 1.0, n_bins + 1)
    tot = P[(fr >= edges[0]) & (fr < 1)].sum() + EPS
    return [float(P[(fr >= a) & (fr < b)].sum() / tot) for a, b in zip(edges[:-1], edges[1:])]


def hog_descriptor(img, cells=4, bins=8):
    """HOG on a square crop: unsigned gradient-orientation histograms (magnitude-weighted)
    on a cells x cells grid, each L2-normalised. Apply to a crop already rotated so that the
    major axis is horizontal; the descriptor is then invariant to the galaxy position angle."""
    gy, gx = np.gradient(img)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    b = np.minimum((ang / np.pi * bins).astype(int), bins - 1)
    H, W = img.shape
    out = []
    for i in range(cells):
        for j in range(cells):
            sl = (slice(i * H // cells, (i + 1) * H // cells), slice(j * W // cells, (j + 1) * W // cells))
            h = np.bincount(b[sl].ravel(), weights=mag[sl].ravel(), minlength=bins)
            out.extend(h / (np.linalg.norm(h) + EPS))
    return out


def gradient_pitch(img, cy, cx, r_in, r_out):
    """Magnitude-weighted mean |sin(angle between intensity gradient and radial direction)| in an
    annulus. Zero for circularly symmetric light; larger for spiral arms, bars and tilted discs."""
    sm = nd.gaussian_filter(img, 1.0)
    gy, gx = np.gradient(sm)
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    r = np.hypot(yy - cy, xx - cx)
    sel = (r >= r_in) & (r < r_out)
    if sel.sum() < 20:
        return 0.0
    mag = np.hypot(gx, gy)[sel]
    ang = np.arctan2(gy[sel], gx[sel]) - np.arctan2((yy - cy)[sel], (xx - cx)[sel])
    return float((mag * np.abs(np.sin(ang))).sum() / (mag.sum() + EPS))


def second_peak(img, mask, r50, min_sep=5):
    """Brightness ratio and separation (in units of r50) of the second-brightest local maximum
    inside the dilated galaxy mask. Two comparable peaks suggest a merger or close pair (class 1);
    a single dominant peak gives a ratio near 0."""
    sm = nd.gaussian_filter(img, 2.0)
    region = nd.binary_dilation(mask, iterations=8)
    peaks = (sm == nd.maximum_filter(sm, size=2 * min_sep + 1)) & region & (sm > 0)
    yy, xx = np.nonzero(peaks)
    if len(yy) < 2:
        return 0.0, 0.0
    v = sm[yy, xx]
    o = np.argsort(-v)
    ratio = float(v[o[1]] / (v[o[0]] + EPS))
    sep = float(np.hypot(yy[o[1]] - yy[o[0]], xx[o[1]] - xx[o[0]]) / max(r50, 1.0))
    return ratio, sep


# ---------------------------------------------------------------------------
# Full feature vector
# ---------------------------------------------------------------------------
def extract_features(rgb: np.ndarray, invalid: np.ndarray | None = None, crop: int = 64):
    """Return a dict of interpretable features for one RGB uint8 image.

    Preprocessing: per-channel sky subtraction and division by the sky level
    (``normalise(mode="sky")``), so features are insensitive to the brightness gain of the
    grey corruption. Invalid (overlay) pixels are replaced by the sky level (0).
    """
    x = normalise(rgb, invalid, mode="sky")  # (H, W, 3), 0 = sky
    g = x.mean(-1)
    raw = rgb.astype(np.float32).mean(-1)
    sky_raw, noise_raw = sky_and_noise(raw, invalid)
    noise = noise_raw / max(sky_raw, 1.0)  # noise in normalised units
    mask, failed = segment_galaxy(g, noise)
    cy, cx, l1, l2, theta = moments(g, mask)
    a_ax, b_ax = np.sqrt(l1), np.sqrt(l2)
    rmax = float(min(1.5 * np.sqrt(mask.sum() / np.pi) + 4, 120))
    r20, r50, r80 = growth_radii(g, cy, cx, rmax)
    flux = float(np.clip(g[mask], 0, None).sum())

    # Asymmetry about the centroid (180° rotation of the recentred image).
    gc = recentre(g, cy, cx)
    mc = recentre(mask.astype(np.float32), cy, cx) > 0.5
    rot = gc[::-1, ::-1]
    denom = np.abs(gc[mc]).sum() + EPS
    asym = float(np.abs(gc - rot)[mc].sum() / denom)
    # Smoothness/clumpiness with a smoothing scale tied to the galaxy size.
    sm = nd.gaussian_filter(gc, max(0.3 * r50, 1.0))
    smooth = float(np.clip(gc - sm, 0, None)[mc].sum() / denom)

    # Colour of the segmented light (sky-normalised flux ratios of the R, G, B channels).
    fr, fg, fb = (float(np.clip(x[..., c][mask], 0, None).sum()) + EPS for c in range(3))
    inner = mask & (np.hypot(*np.mgrid[:256, :256] - np.array([cy, cx])[:, None, None]) < r50)
    fri, fbi = (float(np.clip(x[..., c][inner], 0, None).sum()) + EPS for c in (0, 2))

    # Orientation-normalised crop around the centroid (major axis horizontal) for HOG/texture.
    rot_img = nd.rotate(gc, np.degrees(theta), reshape=False, order=1)
    rot_mask = nd.rotate(mc.astype(np.float32), np.degrees(theta), reshape=False, order=0) > 0.5
    h0 = 128 - crop  # central (2*crop) x (2*crop) region, sampled every 2 px -> crop x crop
    sub = rot_img[h0:h0 + crop * 2:2, h0:h0 + crop * 2:2]
    sub = asinh_stretch(sub / (noise + EPS), beta=3.0)
    # Edge-on bulge cue. Collapse the segmented light onto the major axis and measure the fraction
    # within +-0.25 r50 of the centre: a central bulge (class 9) concentrates light there more than a
    # thin disc (class 8). (A minor-axis width ratio was tried first and was uninformative, AUC ~0.5.)
    seg_light = np.clip(rot_img, 0, None) * rot_mask
    major_profile = seg_light.sum(0)
    xs = np.arange(256) - 127.5
    central_frac = float(major_profile[np.abs(xs) < 0.25 * r50].sum() / (major_profile.sum() + EPS))
    # Second-moment thickness of the segmented light along the minor axis at the centre (3 columns).
    p_c = seg_light[:, 126:129].mean(1)
    w_c = float(np.sqrt((p_c * xs ** 2).sum() / (p_c.sum() + EPS)))

    feats = {
        "seg_fail": float(failed),
        "seg_area": float(mask.sum()),
        "log_flux": float(np.log10(flux + EPS)),
        "peak_snr": float(np.log10(max(nd.gaussian_filter(g, 1.5)[mask].max() / (noise + EPS), EPS))),
        "axis_ratio": float(b_ax / a_ax),
        "eccentricity": float(np.sqrt(1 - l2 / l1)),
        "r20": r20, "r50": r50, "r80": r80,
        "log_r50": float(np.log10(r50)),
        "concentration": float(5 * np.log10(r80 / max(r20, 0.5))),
        "asymmetry": asym,
        "smoothness": smooth,
        "gini": gini(g[mask]),
        "m20": m20(g, mask, cy, cx),
        "centroid_offset": float(np.hypot(cy - 127.5, cx - 127.5)),
        "peak2_ratio": 0.0, "peak2_sep": 0.0,  # filled below
        "colour_rb": float(np.log10(fr / fb)),
        "colour_gb": float(np.log10(fg / fb)),
        "colour_rb_inner_minus_all": float(np.log10(fri / fbi) - np.log10(fr / fb)),
        "pitch_inner": gradient_pitch(g, cy, cx, 0.5 * r50, r50),
        "pitch_outer": gradient_pitch(g, cy, cx, r50, 2.5 * r50),
        "central_light_frac": central_frac,
        "minor_width_centre": w_c,
    }
    feats["peak2_ratio"], feats["peak2_sep"] = second_peak(g, mask, r50)
    for name, (ri, ro) in {"in": (0.3 * r50, r50), "out": (r50, 2.5 * r50)}.items():
        for m, a in enumerate(azimuthal_modes(g, cy, cx, ri, ro), start=1):
            feats[f"fourier_m{m}_{name}"] = a
        # Axis ratio of the light in the annulus (bar/inner structure vs outer disc).
        ann = mask & (np.hypot(*np.mgrid[:256, :256] - np.array([cy, cx])[:, None, None]) < ro)
        _, _, a1, a2, th = moments(g, ann)
        feats[f"axis_ratio_{name}"] = float(np.sqrt(a2 / a1))
        feats[f"theta_{name}"] = th
    d = np.abs(feats.pop("theta_in") - feats.pop("theta_out")) % np.pi
    feats["pa_twist"] = float(min(d, np.pi - d))  # position-angle change inner vs outer light
    for i, v in enumerate(radial_power_spectrum(sub)):
        feats[f"psd_{i}"] = v
    for i, v in enumerate(hog_descriptor(sub)):
        feats[f"hog_{i:02d}"] = v
    return feats
