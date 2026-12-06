"""Wave 7 (2026-12-06): H1 learned exemplar comparator (PCNN adaptation) and H2 candidate-conditioned patch discriminator.
Protocol, models, gates and outer rule are frozen in PREREG_WAVE7.md, written before any result. No software temperature limits.
Usage:
  w7.py extract                      (Dell) frozen DINOv2 ViT-B/14 D4 patch tokens + CLS of the 2,104 strict dev images
  w7.py run {h1|h2} SEED [smoke]     nested inner qualification (12 splits, model + control); outer fold scores only if the
                                     seed-42 gate passed (W7_FORCE_OUTER=1 is set by the queue for seeds 43/44 only after that)
Env: W7_DIR (default ~/an2dl_w7)."""
import json, math, os, sys, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.nn import functional as F

W = Path(os.environ.get("W7_DIR", str(Path.home() / "an2dl_w7")))
PC = [f"p{i}" for i in range(10)]
WSHA = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def device():
    if hasattr(torch, "xpu") and torch.xpu.is_available(): return torch.device("xpu")
    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("cpu")


def xpu_sdpa_fix(dev):
    """Dell XPU: grad-free fused SDPA fails ('could not create a primitive'); grad-free calls use the math backend (as K21)."""
    if dev.type != "xpu": return
    from torch.nn.attention import sdpa_kernel, SDPBackend
    _s = F.scaled_dot_product_attention
    def _m(*a, **k):
        if torch.is_grad_enabled(): return _s(*a, **k)
        with sdpa_kernel(SDPBackend.MATH): return _s(*a, **k)
    torch.nn.functional.scaled_dot_product_attention = _m


def devcsv():
    d = pd.read_csv(W / "inputs/strict_development.csv")
    assert len(d) == 2104 and d.group.nunique() == 2097 and set(d.fold) == {1, 2, 3, 4}
    return d


# ------------------------------------------------------------------ extraction
def extract():
    from PIL import Image
    from numpy.lib.format import open_memmap
    dev = device(); d = devcsv()
    if dev.type == "xpu":  # grad-free fused SDPA fails on this XPU stack: math backend (as K21 on Dell)
        from torch.nn.attention import sdpa_kernel, SDPBackend
        _s = F.scaled_dot_product_attention
        def _m(*a, **k):
            with sdpa_kernel(SDPBackend.MATH): return _s(*a, **k)
        F.scaled_dot_product_attention = _m; torch.nn.functional.scaled_dot_product_attention = _m
    V = Path.home() / "hp6dell/vendor"; sys.path.insert(0, str(V / "dinov2")); from dinov2.hub import backbones
    assert sha(V / "dinov2_vitb14_pretrain.pth") == WSHA
    m = backbones.dinov2_vitb14(pretrained=False); m.load_state_dict(torch.load(V / "dinov2_vitb14_pretrain.pth", map_location="cpu", weights_only=True), strict=True)
    m.eval().to(dev); IMG = Path(os.environ.get("W7_IMG", str(Path.home() / "hp6dell/data/train")))
    MEAN = np.array([.485, .456, .406], np.float32); STD = np.array([.229, .224, .225], np.float32)
    def prep(i):
        with Image.open(IMG / f"{i}.png") as im: a = im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        return ((np.asarray(a, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
    n = len(d); (W / "cache").mkdir(exist_ok=True)
    T = open_memmap(W / "cache/tokens_d4.npy.tmp", mode="w+", dtype=np.float16, shape=(n, 8, 256, 768)); C = np.zeros((n, 8, 768), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for j in range(0, n, 32):
            x = torch.from_numpy(np.stack([prep(i) for i in d.id[j:j + 32]])).to(dev)
            for v in range(8):
                xv = torch.rot90(torch.flip(x, (3,)) if v >= 4 else x, v % 4, (2, 3))
                o = m.forward_features(xv)
                T[j:j + len(x), v] = o["x_norm_patchtokens"].float().cpu().numpy().astype(np.float16); C[j:j + len(x), v] = o["x_norm_clstoken"].float().cpu().numpy()
            if j % 320 == 0: print("EXTRACT", j, round(time.time() - t0), flush=True)
    T.flush(); del T; os.replace(W / "cache/tokens_d4.npy.tmp", W / "cache/tokens_d4.npy"); np.save(W / "cache/cls_d4.npy", C)
    d[["id"]].to_csv(W / "cache/ids.csv", index=False)
    man = dict(weights_sha=WSHA, device=str(dev), torch=torch.__version__, seconds=time.time() - t0, views="v: rot90^(v%4) after hflip if v>=4",
               tokens_sha=sha(W / "cache/tokens_d4.npy"), cls_sha=sha(W / "cache/cls_d4.npy"), ids_sha=sha(W / "cache/ids.csv"))
    json.dump(man, open(W / "cache/MANIFEST.json", "w"), indent=1); print(json.dumps(man))


# ------------------------------------------------------------------ models
class XBlock(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.n1, s.n2, s.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        s.att = nn.MultiheadAttention(d, h, batch_first=True); s.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(s, x, ctx):
        c = s.n2(ctx); x = x + s.att(s.n1(x), c, c, need_weights=False)[0]; return x + s.ff(s.n3(x))


def head(i): return nn.Sequential(nn.Linear(i, 256), nn.GELU(), nn.Dropout(.2), nn.Linear(256, 1))


class H1Main(nn.Module):
    def __init__(s):
        super().__init__(); s.proj = nn.Linear(768, 192); s.c1, s.c2 = XBlock(192, 4), XBlock(192, 4); s.head = head(768)

    def forward(s, q, e):
        q, e = s.proj(q), s.proj(e); qv, ev = s.c1(q, e).mean(1), s.c2(e, q).mean(1)
        return s.head(torch.cat([qv, ev, (qv - ev).abs(), qv * ev], -1)).squeeze(-1)


class H1Ctrl(nn.Module):
    def __init__(s):
        super().__init__(); s.proj = nn.Linear(768, 192); s.head = head(768)

    def forward(s, q, e):
        qv, ev = s.proj(q).mean(1), s.proj(e).mean(1)
        return s.head(torch.cat([qv, ev, (qv - ev).abs(), qv * ev], -1)).squeeze(-1)


class H2Main(nn.Module):
    def __init__(s):
        super().__init__(); s.proj = nn.Linear(768, 128); s.emb = nn.Embedding(10, 128); s.blk = XBlock(128, 2); s.head = head(128)

    def forward(s, x, a, b):
        x = s.proj(x); ha = s.blk(s.emb(a)[:, None], x)[:, 0]; hb = s.blk(s.emb(b)[:, None], x)[:, 0]
        return s.head(ha - hb).squeeze(-1)


class H2Ctrl(nn.Module):
    def __init__(s):
        super().__init__(); s.proj = nn.Linear(768, 128); s.emb = nn.Embedding(10, 128)
        s.f = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 128)); s.head = head(128)

    def forward(s, x, a, b):
        p = s.proj(x).mean(1); ha = s.f(torch.cat([p, s.emb(a)], -1)); hb = s.f(torch.cat([p, s.emb(b)], -1))
        return s.head(ha - hb).squeeze(-1)


CFG = {"h1": dict(main=H1Main, ctrl=H1Ctrl, lr=3e-4, epochs=15), "h2": dict(main=H2Main, ctrl=H2Ctrl, lr=2e-4, epochs=20)}


# ------------------------------------------------------------------ retrieval structures (gallery = current training set only)
def neigh(E, y, grp, Q, G, k=5):
    """For each query in Q: per class, indices (into the global arrays) of the k nearest gallery images of that class,
    excluding the query's own family; and the per-class max similarity."""
    S = E[Q] @ E[G].T; S[grp[Q][:, None] == grp[G][None, :]] = -np.inf
    top = np.full((len(Q), 10, k), -1); mx = np.full((len(Q), 10), -np.inf)
    for c in range(10):
        gi = np.flatnonzero(y[G] == c); sc = S[:, gi]; o = np.argsort(-sc, 1)[:, :k]
        top[:, c] = G[gi][o]; mx[:, c] = sc[np.arange(len(Q)), o[:, 0]]
    return top, mx


def hard2(mx, yq):
    m = mx.copy(); m[np.arange(len(yq)), yq] = -np.inf; return np.argsort(-m, 1)[:, :2]


# ------------------------------------------------------------------ training / scoring
class Data:
    def __init__(s, dev):
        s.T = np.load(W / "cache/tokens_d4.npy", mmap_mode="r"); s.dev = dev

    def tok(s, idx, views):
        return torch.from_numpy(np.ascontiguousarray(s.T[idx, views])).to(s.dev).float()


def train(hyp, arm, D, y, Gi, top, hd, seed, smoke):
    cfg = CFG[hyp]; torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = cfg[arm]().to(D.dev); opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=.01)
    E = 1 if smoke else cfg["epochs"]; per = 2 if hyp == "h1" else 1; steps = E * math.ceil(per * len(Gi) / 64); st = 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: .5 * (1 + math.cos(math.pi * min(t, steps) / steps)))
    for ep in range(E):
        net.train(); pos = {int(g): k for k, g in enumerate(Gi)}
        q = rng.permutation(len(Gi)) if not smoke else rng.permutation(len(Gi))[:256]
        yq = y[Gi[q]]; other = (yq + rng.integers(1, 10, len(q))) % 10
        negc = np.where(rng.random(len(q)) < .75, hd[q, rng.integers(0, 2, len(q))], other)
        if hyp == "h1":
            qi = np.concatenate([Gi[q], Gi[q]]); lab = np.concatenate([np.ones(len(q)), np.zeros(len(q))]).astype(np.float32)
            ei = np.concatenate([top[q, yq, rng.integers(0, 5, len(q))], top[q, negc, rng.integers(0, 5, len(q))]])
            o = rng.permutation(len(qi)); qi, ei, lab = qi[o], ei[o], lab[o]
        else:
            flip = rng.random(len(q)) < .5; a = np.where(flip, negc, yq); b = np.where(flip, yq, negc)
            qi, lab = Gi[q], (~flip).astype(np.float32)
        for j in range(0, len(qi), 64):
            s_ = slice(j, j + 64); n = len(qi[s_]); x = D.tok(qi[s_], rng.integers(0, 8, n)); t = torch.from_numpy(lab[s_]).to(D.dev)
            if hyp == "h1": lg = net(x, D.tok(ei[s_], rng.integers(0, 8, n)))
            else: lg = net(x, torch.from_numpy(a[s_]).to(D.dev), torch.from_numpy(b[s_]).to(D.dev))
            loss = F.binary_cross_entropy_with_logits(lg, t); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); st += 1
    net.eval(); return net


@torch.no_grad()
def score_h1(net, D, qidx, cand, top):
    """S[i, j] = mean_v sigmoid(net(q_i view v, nearest exemplar of class cand[i,j] view 0))."""
    out = np.zeros(cand.shape)
    for j in range(cand.shape[1]):
        ex = top[np.arange(len(qidx)), cand[:, j], 0]
        for s in range(0, len(qidx), 64):
            e = D.tok(ex[s:s + 64], np.zeros(len(ex[s:s + 64]), int)); acc = 0
            for v in range(8): acc = acc + torch.sigmoid(net(D.tok(qidx[s:s + 64], np.full(len(e), v)), e))
            out[s:s + 64, j] = (acc / 8).cpu().numpy()
    return out


@torch.no_grad()
def score_h2(net, D, qidx, cand):
    """s[i, j] = mean over other candidates j' of P(cand_j > cand_j'), symmetrised, mean over 8 views; also the pairwise matrix."""
    k = cand.shape[1]; P = np.full((len(qidx), k, k), .5)
    for s in range(0, len(qidx), 64):
        sl = slice(s, s + 64); n = len(qidx[sl]); acc = {}
        for v in range(8):
            x = D.tok(qidx[sl], np.full(n, v))
            for a in range(k):
                for b in range(k):
                    if a != b:
                        p = torch.sigmoid(net(x, torch.from_numpy(cand[sl, a]).to(D.dev), torch.from_numpy(cand[sl, b]).to(D.dev))) / 8
                        acc[a, b] = acc.get((a, b), 0) + p
        for a in range(k):
            for b in range(k):
                if a != b: P[sl, a, b] = ((acc[a, b] + 1 - acc[b, a]) / 2).cpu().numpy()
    s_ = np.stack([np.mean([P[:, a, b] for b in range(k) if b != a], 0) for a in range(k)], 1)
    return s_, P


def auroc(sc, lab):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(lab, sc))


def run(hyp, seed, smoke=False):
    dev = device(); xpu_sdpa_fix(dev); torch.set_num_threads(int(os.environ.get("W7_THREADS", "6"))); d = devcsv()
    assert (pd.read_csv(W / "cache/ids.csv").id.values == d.id.values).all()
    y, fold, grp = d.label.to_numpy(), d.fold.to_numpy(), d.group.to_numpy()
    Ecls = np.load(W / "cache/cls_d4.npy")[:, 0]; E = Ecls / np.linalg.norm(Ecls, axis=1, keepdims=True)
    D = Data(dev); out = W / f"out/{hyp}_s{seed}{'_smoke' if smoke else ''}"; out.mkdir(parents=True, exist_ok=True)
    qf = out / "inner.json"; inner = json.load(open(qf)) if qf.exists() else []
    done = {(r["outer"], r["inner"]) for r in inner}; T0 = time.time()
    for f in (1, 2, 3, 4):
        ot = [g for g in (1, 2, 3, 4) if g != f]
        for k in ot:
            if (f, k) in done: continue
            Gi = np.flatnonzero(np.isin(fold, [g for g in ot if g != k])); Vi = np.flatnonzero(fold == k)
            if smoke: Vi = Vi[:96]
            topG, mxG = neigh(E, y, grp, Gi, Gi); hdG = hard2(mxG, y[Gi])
            topV, mxV = neigh(E, y, grp, Vi, Gi); yv = y[Vi]; cand0 = np.column_stack([yv, hard2(mxV, yv)])
            # candidate order randomised per query (fixed rng) so that score ties can never favour the true class
            order = np.argsort(np.random.default_rng(1000 + 10 * f + k).random((len(Vi), 3)), 1)
            cand = np.take_along_axis(cand0, order, 1); pos = np.argmax(order == 0, 1); ri = np.arange(len(Vi))
            oth = np.array([[j for j in range(3) if j != p] for p in pos])
            cos = np.take_along_axis(mxV, cand, 1); idcos = cos.argmax(1) == pos
            # fair single-image baseline (gate reference): L2 logistic probe on the same frozen CLS, fitted on the inner gallery only
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            sc_ = StandardScaler().fit(Ecls[Gi]); lr_ = LogisticRegression(C=1.0, max_iter=3000).fit(sc_.transform(Ecls[Gi]), y[Gi])
            pl = lr_.predict_proba(sc_.transform(Ecls[Vi])); idlr = np.take_along_axis(pl, cand, 1).argmax(1) == pos
            r = dict(outer=f, inner=k, n=len(Vi), id_cos=float(idcos.mean()), id_lr=float(idlr.mean()))
            for arm in ("main", "ctrl"):
                t0 = time.time(); net = train(hyp, arm, D, y, Gi, topG, hdG, seed, smoke)
                if hyp == "h1":
                    S = score_h1(net, D, Vi, cand, topV); idc = S.argmax(1) == pos
                    r[f"auc_{arm}"] = auroc(S.ravel(), (np.arange(3)[None] == pos[:, None]).ravel().astype(int))
                else:
                    S, P = score_h2(net, D, Vi, cand); idc = S.argmax(1) == pos
                    r[f"pairacc_{arm}"] = float(np.mean(np.concatenate([P[ri, pos, oth[:, 0]], P[ri, pos, oth[:, 1]]]) > .5))
                r[f"id_{arm}"] = float(idc.mean()); r[f"id067_{arm}"] = [int(idc[np.isin(yv, [0, 6, 7])].sum()), int(np.isin(yv, [0, 6, 7]).sum())]
                r[f"id_by_class_{arm}"] = [float(idc[yv == c].mean()) for c in range(10)]; r[f"sec_{arm}"] = time.time() - t0
                del net
            r["id067_cos"] = [int(idcos[np.isin(yv, [0, 6, 7])].sum()), int(np.isin(yv, [0, 6, 7]).sum())]
            r["id067_lr"] = [int(idlr[np.isin(yv, [0, 6, 7])].sum()), int(np.isin(yv, [0, 6, 7]).sum())]
            inner.append(r); json.dump(inner, open(qf, "w"), indent=1)
            print("INNER", hyp, seed, f, k, {a: round(r[a], 4) for a in r if a.startswith(("id_", "auc", "pairacc")) and not a.startswith("id_by")}, round(time.time() - T0), flush=True)
    n = np.array([r["n"] for r in inner]); pool = lambda key: float(np.sum([r[key] * r["n"] for r in inner]) / n.sum())
    g067 = lambda key: sum(r[key][0] for r in inner) / max(1, sum(r[key][1] for r in inner))
    q = dict(hyp=hyp, seed=seed, splits=len(inner), id_main=pool("id_main"), id_ctrl=pool("id_ctrl"), id_lr=pool("id_lr"), id_cos=pool("id_cos"),
             wins_vs_lr=int(sum(r["id_main"] > r["id_lr"] for r in inner)), id067_main=g067("id067_main"), id067_lr=g067("id067_lr"), id067_cos=g067("id067_cos"))
    q["G1"] = q["id_main"] > q["id_lr"]; q["G2"] = q["wins_vs_lr"] >= 8; q["G3"] = q["id_main"] > q["id_ctrl"]; q["G4"] = q["id067_main"] >= q["id067_lr"]
    q["PASS"] = bool(q["G1"] and q["G2"] and q["G3"] and q["G4"]); json.dump(q, open(out / "qual.json", "w"), indent=1); print("QUAL", json.dumps(q), flush=True)
    # ---- outer: only after a seed-42 pass (decided by this script for seed 42; queue forwards it to seeds 43/44)
    if not (q["PASS"] if seed == 42 else os.environ.get("W7_FORCE_OUTER") == "1"):
        print("OUTER SKIPPED (gate)", flush=True); return
    b13 = pd.read_csv(W / "inputs/b13_oof.csv").set_index("id").loc[d.id, PC].to_numpy()
    for f in (1, 2, 3, 4):
        of = out / f"outer_fold{f}.csv"
        if of.exists(): continue
        Gi = np.flatnonzero(fold != f); Vi = np.flatnonzero(fold == f)
        topG, mxG = neigh(E, y, grp, Gi, Gi); hdG = hard2(mxG, y[Gi]); topV, _ = neigh(E, y, grp, Vi, Gi)
        cand = np.argsort(-b13[Vi], 1)[:, :3]; net = train(hyp, "main", D, y, Gi, topG, hdG, seed, smoke)
        S = score_h1(net, D, Vi, cand, topV) if hyp == "h1" else score_h2(net, D, Vi, cand)[0]
        o = pd.DataFrame({"id": d.id.values[Vi], "label": y[Vi], "fold": f})
        for j in range(3): o[f"c{j}"] = cand[:, j]; o[f"p{j}"] = b13[Vi, cand[:, j]]; o[f"s{j}"] = S[:, j]
        o["exemplar_ids"] = [";".join(d.id.values[topV[i, cand[i], 0]]) for i in range(len(Vi))] if hyp == "h1" else ""
        o.to_csv(of, index=False); torch.save(net.state_dict(), out / f"outer_fold{f}.pt"); print("OUTER", hyp, seed, f, round(time.time() - T0), flush=True)
    json.dump(dict(device=str(dev), torch=torch.__version__, seconds=time.time() - T0, w7_sha=sha(Path(__file__)), prereg_sha=sha(W / "PREREG_WAVE7.md")),
              open(out / "run.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "extract": extract()
    else: run(sys.argv[2], int(sys.argv[3]), len(sys.argv) > 4 and sys.argv[4] == "smoke")
