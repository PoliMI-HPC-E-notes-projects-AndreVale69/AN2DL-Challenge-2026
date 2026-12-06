"""Wave 6 feature extractors (2026-12-06). Definitions frozen in PREREG.md before any real-data result.
B conn_*  : explicit arm connectivity by dynamic-programming ridge tracing in the k11 log-polar frame.
C topo_*  : multi-threshold component tree on the native image (persistent peaks, saddles/bridges, disconnected parts, outer shape).
D res_*   : native-resolution residual R = x - U(D(x)).
Controls  : scal_* (HP Wave-12 scalar morphology, verbatim copy), sharp_* (noise/sharpness), topo features on annulus-shuffled image.
All features use the RGB channel mean (channel-permutation invariant).
"""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, str(Path.home() / "an2dl_dms"))
from dms_targets import dense_from_lp, k11_logpolar_gray, DU, DT, ROW_IN

# ---------------- B: connectivity -----------------
STAGE = 4; KMAX = 24; BIAS = 0.15; TURN = 0.02; NPATH = 3
DMIN = 2; BLOCK = 4; SUPP = 10  # v2 (2026-12-06 00:30, after v1 synthetic failure): |d|>=2 (pitch<=55 deg), block-scrambled null, wider suppression


def _stage_map(rn):
    rows = np.arange(ROW_IN, 224 - (224 - ROW_IN) % STAGE)
    return rn[rows].reshape(-1, STAGE, 224).mean(1)  # (S, 224)


def _dp(Wb):
    """Local (Smith-Waterman-like) DP: state (column j, shift d per stage). Returns best score, path list [(s, j, d)]."""
    # state (j, di): path at stage s sits in column j and moved D[di] columns since stage s-1.
    # recursion: sc_s[j, di] = max(0, Wb[s, j] - BIAS + max(0, max_{dd in -2..2} sc_{s-1}[j - D[di], di + dd] - TURN|dd|))
    S = Wb.shape[0]; D = np.concatenate([np.arange(-KMAX, -DMIN + 1), np.arange(DMIN, KMAX + 1)]); nd = len(D); J = np.arange(224)  # v2: oblique only
    src = (J[:, None] - D[None, :]) % 224; cols = np.arange(nd)[None, :]
    sc = np.repeat(np.maximum(0, Wb[0] - BIAS)[:, None], nd, 1); ptr = np.full((S, 224, nd), -1, np.int8); sc_all = [sc]
    for s in range(1, S):
        cand = np.full((5, 224, nd), -np.inf)
        for k, dd in enumerate(range(-2, 3)):
            A = np.full((224, nd), -np.inf); lo, hi = max(0, -dd), min(nd, nd - dd)
            A[:, lo:hi] = sc[:, lo + dd:hi + dd]
            cand[k] = A[src, cols] - TURN * abs(dd)
        mx = cand.max(0); arg = cand.argmax(0)
        sc = np.maximum(0, Wb[s][:, None] - BIAS + np.maximum(mx, 0))
        ptr[s] = np.where(mx > 0, arg, -1); sc_all.append(sc)
    bs = int(np.argmax([x.max() for x in sc_all])); s = bs; j, di = np.unravel_index(sc_all[s].argmax(), (224, nd)); path = []
    while True:
        path.append((s, int(j), int(D[di])))
        p = ptr[s, j, di] if s > 0 else -1
        if p < 0: break
        dd = int(p) - 2; j = (j - D[di]) % 224; di = di + dd; s -= 1
    return float(sc_all[bs].max()), path[::-1]


def conn_features(L, rng_seed=0):
    T, alpha = dense_from_lp(L); rn = T[3]
    Wb = _stage_map(rn); S = Wb.shape[0]
    rng = np.random.default_rng(rng_seed)
    def blockscr(W):
        out = W.copy()
        for b in range(0, S, BLOCK): out[b:b + BLOCK] = np.roll(W[b:b + BLOCK], rng.integers(224), axis=1)
        return out
    null = np.mean([_dp(blockscr(Wb))[0] for _ in range(3)])
    W = Wb.copy(); paths = []
    for _ in range(NPATH):
        sc, p = _dp(W); paths.append((sc, p))
        for s, j, d in p: W[s, [(j + o) % 224 for o in range(-SUPP, SUPP + 1)]] = 0
    def pitch(d): return float(np.degrees(np.arctan2(STAGE * DU, abs(d) * DT)))
    out = {}
    sc1, p1 = paths[0]
    out["conn_excess"] = (sc1 - null) / S; out["conn_excess2"] = (paths[1][0] - null) / S
    out["conn_span1"] = len(p1) / S; out["conn_span2"] = len(paths[1][1]) / S
    ds = np.array([d for _, _, d in p1]) if p1 else np.zeros(1)
    pp = np.array([pitch(d) for d in ds]); h = len(pp) // 2
    out["conn_pitch1"] = float(np.median(pp)); out["conn_pitch_trend"] = float(np.median(pp[h:]) - np.median(pp[:h])) if h > 0 else 0.
    sg = lambda dd: np.sign(np.sum(np.sign(dd)))
    ds2 = np.array([d for _, _, d in paths[1][1]]) if paths[1][1] else np.zeros(1)
    out["conn_hand"] = float(sg(ds)); out["conn_hand_agree"] = float(sg(ds) == sg(ds2) and sg(ds) != 0)
    out["conn_hand_consist"] = float(np.abs(np.mean(np.sign(ds[ds != 0])))) if (ds != 0).any() else 0.
    out["conn_wind"] = float(np.abs(ds.sum()) * DT)
    e1 = sc1 - null
    out["conn_narms"] = float(sum(1 for sc, p in paths if e1 > 0 and (sc - null) >= .5 * e1 and len(p) / S > .3))
    out["conn_massfrac"] = float(sum(sc for sc, _ in paths) / (np.maximum(Wb - BIAS, 0).sum() + 1e-6))
    return out


# ---------------- C: topology -----------------
NLEV = 16


def topo_features(a=None, Lnat=None):
    L = Lnat if Lnat is not None else a.astype(np.float64).mean(2)
    fr = np.concatenate([L[:12].ravel(), L[-12:].ravel(), L[:, :12].ravel(), L[:, -12:].ravel()])
    bg = np.median(fr); noise = 1.4826 * np.median(np.abs(fr - bg)) + 0.5
    Ls = ndi.gaussian_filter(L, 1.0) - bg
    yy, xx = np.indices(L.shape)
    # candidate peaks: 5x5 local maxima above 3 noise
    mx = (Ls == ndi.maximum_filter(Ls, 5)) & (Ls > 3 * noise)
    py, px = np.nonzero(mx); hv = Ls[py, px]; o = np.argsort(-hv); py, px, hv = py[o], px[o], hv[o]
    if len(hv) == 0: return {k: 0. for k in TOPO_KEYS}
    # prefer the brightest peak near the centre as main
    dc = np.hypot(py - 127.5, px - 127.5); mi = int(np.argmax(hv - 1e9 * (dc > 40))) if (dc <= 40).any() else 0
    top = hv[mi]; lo = 3 * noise
    lev = lo * (max(top, lo * 1.01) / lo) ** (np.arange(NLEV) / (NLEV - 1)) * 0.98
    labs = [ndi.label(Ls > t, structure=np.ones((3, 3)))[0] for t in lev]
    n = min(len(hv), 40); py, px, hv = py[:n], px[:n], hv[:n]
    sad = np.full(n, -1.0); sad_lev = np.zeros(n, int)
    for i in range(n):  # saddle: highest level at which peak i shares a component with a higher peak
        for k in range(NLEV - 1, -1, -1):
            if lev[k] > hv[i]: continue
            li = labs[k][py[i], px[i]]
            if li and any(labs[k][py[q], px[q]] == li for q in range(i)) if i > 0 else False:
                sad[i] = lev[k]; sad_lev[i] = k; break
    prom = np.where(sad < 0, hv, hv - sad)
    # star-like: compact (ring at 3 px much fainter than peak) and away from the main peak
    def ring(y, x, r):
        m = np.abs(np.hypot(yy - y, xx - x) - r) < .7; return Ls[m].mean()
    sharp = np.array([(hv[i] - ring(py[i], px[i], 3)) / (hv[i] + 1e-6) for i in range(n)])
    dmain = np.hypot(py - py[mi], px - px[mi])
    lab0 = labs[0]; mainlab = lab0[py[mi], px[mi]]; M = lab0 == mainlab
    tot = Ls[M].sum() + 1e-6
    r_eq = np.sqrt(M.sum() / np.pi)
    persist = prom >= np.maximum(5 * noise, .05 * top)
    star = (sharp > .55) & (dmain > 8)
    # v2: a nucleus must be blob-like (Hessian at sigma 2: l_max/l_min >= .3, both negative); arm knots are ridge-like
    H2 = [ndi.gaussian_filter(Ls, 2, order=o) for o in ((2, 0), (0, 2), (1, 1))]
    def blob(i):
        a_, b_, c_ = (h[py[i], px[i]] for h in H2); tr_, dt_ = a_ + b_, a_ * b_ - c_ ** 2; dd_ = np.sqrt(max(tr_ ** 2 / 4 - dt_, 0))
        l1_, l2_ = tr_ / 2 - dd_, tr_ / 2 + dd_; return l1_ < 0 and l2_ < 0 and l2_ / l1_ >= .3
    isblob = np.array([blob(i) for i in range(n)])
    nuc = persist & ~star & isblob & (dmain <= 2.5 * r_eq + 5); nuc[mi] = True
    ni = np.flatnonzero(nuc); ni = ni[np.argsort(-hv[ni])]
    out = dict(topo_nnuc=float(len(ni)), topo_nstar=float((persist & star).sum()))
    if len(ni) >= 2:
        a2 = [i for i in ni if i != mi][0]
        out.update(topo_sep=float(dmain[a2] / (r_eq + 1)), topo_ratio=float(hv[a2] / (top + 1e-6)), topo_bridge=float(max(sad[a2], 0) / (hv[a2] + 1e-6)), diag_seppx=float(dmain[a2]))
    else: out.update(topo_sep=0., topo_ratio=0., topo_bridge=0., diag_seppx=0.)
    comps = ndi.find_objects(lab0); nd = 0; dflux = 0.
    for k, sl in enumerate(comps, 1):
        if k == mainlab or sl is None: continue
        mk = lab0[sl] == k; ar = mk.sum()
        if ar < 20: continue
        pk = Ls[sl][mk].max(); cy = (yy[sl][mk]).mean(); cx = (xx[sl][mk]).mean()
        if np.hypot(cy - py[mi], cx - px[mi]) > 3 * r_eq + 20: continue
        if (pk - Ls[sl][mk].mean()) / (pk + 1e-6) > .7 and ar < 60: continue  # compact star-like
        nd += 1; dflux += Ls[sl][mk].sum()
    out.update(topo_ndisc=float(nd), topo_discfrac=float(dflux / (tot + dflux)))
    # outer shape of the faint (v2: 2 sigma on sigma-2 smoothing) main component, seen from the main peak
    Lf = ndi.gaussian_filter(L, 2.0) - bg; labf = ndi.label(Lf > 2 * noise / 2.0, structure=np.ones((3, 3)))[0]
    Mf = labf == labf[py[mi], px[mi]] if labf[py[mi], px[mi]] else M
    ang = np.arctan2(yy[Mf] - py[mi], xx[Mf] - px[mi]); rr = np.hypot(yy[Mf] - py[mi], xx[Mf] - px[mi])
    sec = ((ang + np.pi) / (2 * np.pi) * 16).astype(int) % 16
    rmax = np.array([rr[sec == s].max() if (sec == s).any() else 0 for s in range(16)])
    out["topo_aniso"] = float(rmax.max() / (np.median(rmax) + 1)); out["topo_lopsided"] = float(np.abs(np.sum(rmax * np.exp(1j * 2 * np.pi * np.arange(16) / 16))) / (rmax.sum() + 1))
    lev3 = labs[min(4, NLEV - 1)] == labs[min(4, NLEV - 1)][py[mi], px[mi]]
    out["topo_ext"] = float(r_eq / (np.sqrt(max(lev3.sum(), 1) / np.pi) + 1))
    out["topo_leaves"] = float((prom >= 2 * noise).sum()); out["topo_depth"] = float(np.mean(sad_lev[persist])) if persist.any() else 0.
    return out


TOPO_KEYS = ["topo_nnuc", "topo_nstar", "topo_sep", "topo_ratio", "topo_bridge", "topo_ndisc", "topo_discfrac", "topo_aniso", "topo_lopsided", "topo_ext", "topo_leaves", "topo_depth"]


def annulus_shuffle(L, seed=0):
    """Permute pixels within 2-px annuli about the brightest central pixel: keeps radial profile, destroys topology."""
    rng = np.random.default_rng(seed); Ls = ndi.gaussian_filter(L, 1.0)
    c = np.unravel_index(np.argmax(Ls[88:168, 88:168]), (80, 80)); cy, cx = c[0] + 88, c[1] + 88
    yy, xx = np.indices(L.shape); band = (np.hypot(yy - cy, xx - cx) / 2).astype(int); out = L.copy().ravel(); b = band.ravel()
    for k in np.unique(b):
        ix = np.flatnonzero(b == k); out[ix] = out[rng.permutation(ix)]
    return out.reshape(L.shape)


# ---------------- D: native residual -----------------
def resid_features(a):
    L = a.astype(np.float64).mean(2)
    Dn = L.reshape(128, 2, 128, 2).mean((1, 3)); U = ndi.zoom(Dn, 2, order=1, mode="nearest"); R = L - U
    fr = np.concatenate([L[:12].ravel(), L[-12:].ravel()]); bg = np.median(fr)
    Rb = np.concatenate([R[:12].ravel(), R[-12:].ravel()]); nfl = np.std(Rb) + 1e-3
    Ls = ndi.gaussian_filter(L, 2) - bg; sup = Ls > 6 * (np.std(fr) + .5)
    yy, xx = np.indices(L.shape); r = np.hypot(yy - 127.5, xx - 127.5)
    out = {}
    for nm, (a_, b_) in dict(in_=(0, 15), mid=(15, 40), out=(40, 90)).items():
        m = sup & (r >= a_) & (r < b_)
        out[f"res_e_{nm}"] = float(np.log((R[m] ** 2).mean() / nfl ** 2 + 1e-6)) if m.sum() > 10 else 0.
    Hxx = ndi.gaussian_filter(R, 1, order=(0, 2)); Hyy = ndi.gaussian_filter(R, 1, order=(2, 0)); Hxy = ndi.gaussian_filter(R, 1, order=(1, 1))
    tr, det = Hxx + Hyy, Hxx * Hyy - Hxy ** 2; disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0)); l1 = tr / 2 - disc; l2 = tr / 2 + disc
    ridge = np.maximum(0, -l1 - np.abs(l2))
    out["res_ridge"] = float(np.log(ridge[sup].mean() / nfl + 1e-6)) if sup.any() else 0.
    # tangential vs radial orientation of residual ridges (thin arms are mostly tangential-oblique)
    ang = .5 * np.arctan2(2 * Hxy, Hxx - Hyy); radial = np.arctan2(yy - 127.5, xx - 127.5); rel = np.abs(np.cos(2 * (ang - radial)))
    out["res_tang"] = float((ridge * rel)[sup].sum() / (ridge[sup].sum() + 1e-9)) if sup.any() else 0.
    out["res_frag"] = float(ndi.label((ridge > 3 * nfl) & sup)[1] / (sup.sum() / 1000 + 1))
    return out


def sharp_features(a):
    L = a.astype(np.float64).mean(2); fr = np.concatenate([L[:12].ravel(), L[-12:].ravel()])
    Dn = L.reshape(128, 2, 128, 2).mean((1, 3)); R = L - ndi.zoom(Dn, 2, order=1, mode="nearest")
    return dict(sharp_bgres=float(np.log(np.std(np.concatenate([R[:12].ravel(), R[-12:].ravel()])) + 1e-3)),
                sharp_lapvar=float(np.log(ndi.laplace(L).var() + 1e-3)), sharp_flux=float(np.log(np.clip(L - np.median(fr), 0, None).sum() + 1)))


# ---------------- control: HP Wave-12 scalar morphology (verbatim from ~/AN2DL-HP-foundation/src/hp_w12_morph_stack.py) -------------
def scalar_morph(a):
    a = a.astype(np.float64); L = a.mean(2)
    med = np.median(L); mad = 1.4826 * np.median(np.abs(L - med)) + 1e-6; z = (L - med) / mad
    m1 = ndi.binary_opening(z > 1.5, iterations=1); lab, n = ndi.label(m1)
    c = lab[118:138, 118:138]; ids = c[c > 0]
    if len(ids) == 0:
        return dict(scal_found=0)
    k = np.bincount(ids).argmax(); M = lab == k
    I = np.where(M, np.clip(L - med, 0, None), 0.); tot = I.sum() + 1e-9
    yy, xx = np.indices(L.shape); cy, cx = (I * yy).sum() / tot, (I * xx).sum() / tot
    r = np.hypot(yy - cy, xx - cx); order = np.argsort(r[M]); cum = np.cumsum(I[M][order]) / tot; rr = r[M][order]
    r20, r50, r80 = (rr[np.searchsorted(cum, q)] for q in (.2, .5, .8))
    dy, dx = yy - cy, xx - cx; mxx, myy, mxy = (I * dx * dx).sum() / tot, (I * dy * dy).sum() / tot, (I * dx * dy).sum() / tot
    lam = np.linalg.eigvalsh([[mxx, mxy], [mxy, myy]]); ell = 1 - np.sqrt(max(lam[0], 1e-9) / max(lam[1], 1e-9))
    sh = ndi.shift(np.clip(L - med, 0, None), (127.5 - cy, 127.5 - cx), order=1)
    Ms = ndi.shift(M.astype(float), (127.5 - cy, 127.5 - cx), order=0) > .5
    A = np.abs(sh - sh[::-1, ::-1])[Ms | Ms[::-1, ::-1]].sum() / (2 * sh[Ms].sum() + 1e-9)
    sm = ndi.gaussian_filter(sh, max(r50 / 4, 1)); S = np.clip(sh - sm, 0, None)[Ms].sum() / (sh[Ms].sum() + 1e-9)
    v = np.sort(I[M]); nn = len(v); gini = ((2 * np.arange(1, nn + 1) - nn - 1) * v).sum() / (nn * v.sum() + 1e-9)
    R_, G_, B_ = (np.clip(a[..., i] - np.median(a[..., i]), 0, None) for i in range(3))
    inner, outer = M & (r < r50), M & (r >= r50)
    col = lambda m: (B_[m].sum() - R_[m].sum()) / (B_[m].sum() + R_[m].sum() + 1e-9)
    faint = ((z > 1) & (z < 4) & (r < 2 * r80)).sum() / (M.sum() + 1e-9)
    neigh = len(set(np.unique(lab[(r < 3 * r80 + 5)])) - {0, k})
    return dict(scal_found=1, scal_area=np.log1p(M.sum()), scal_r50=np.log1p(r50), scal_conc=5 * np.log10((r80 + 1) / (r20 + 1)), scal_ell=ell, scal_A=A, scal_S=S,
                scal_gini=gini, scal_col_in=col(inner), scal_col_out=col(outer), scal_col_grad=col(outer) - col(inner), scal_faint=np.log1p(faint), scal_neigh=neigh,
                scal_snr=np.log1p(z[M].mean()))
