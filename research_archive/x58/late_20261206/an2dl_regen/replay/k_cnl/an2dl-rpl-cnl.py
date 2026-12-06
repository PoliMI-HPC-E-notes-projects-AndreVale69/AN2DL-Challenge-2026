"""Corruption replay (Astra 6.2 plan, 2026-12-05) of the deployed cnl member on strict development folds 1-4.
Fold models and OOF from kernel an2dl-regen-cnl. Each held-out image: 6 deterministic variants (clean, perm, gamma, blur .75,
mixture_A, test-like mixture), each scored under all 6 undone channel orders with the member's 8-view TTA; the full bank is saved
(float16) so any RGB-detector policy can be evaluated offline. Also: ident = ordinary TTA, soft = deployed selective soft_conf_tta
with the frozen six-order posterior, hard = argmax-order undo with conf TTA. Gate: clean/ident reproduces the regen OOF
(max abs < 5e-3). Test images never opened (audit hook). No training.
"""
RUNS = [("cnl", s) for s in (42, 43, 44)]
PERMUTATION_MODEL_JSON = '{\n  "classes": [\n    0,\n    1,\n    2,\n    3,\n    4,\n    5\n  ],\n  "coef": [\n    [\n      1.152204527663626,\n      1.3558750533271704,\n      -2.508269404577635,\n      -0.44267424382757864,\n      0.27433779774913086,\n      0.16930459731880612,\n      0.5171880099787373,\n      -0.2890281727494912,\n      -0.22875402233517877,\n      -0.20019190552384658,\n      0.38104378179923926,\n      -0.18050842702374037,\n      -0.6381566636746733,\n      -0.06723482496963391,\n      0.7049719829293416,\n      -0.8664851613077289,\n      -0.3179415900069253,\n      1.1840743093087456,\n      0.8132168296206339,\n      0.7174727176370312,\n      -1.5307268396527187,\n      3.8996047787828645,\n      -0.5952853648725812,\n      -3.3039147328911276,\n      -3.0333397247525236,\n      0.9574937607683187,\n      2.075593363378164\n    ],\n    [\n      1.1525745545201262,\n      -2.508059888626778,\n      1.3561247630590345,\n      -0.44366575272256104,\n      0.16901343680557046,\n      0.27376796955307137,\n      0.5176916921387966,\n      -0.2278634882416098,\n      -0.2886584204646457,\n      -0.20035575491994792,\n      -0.18062617622723048,\n      0.38061872940751923,\n      -0.6380156132086686,\n      0.7050895174049587,\n      -0.06736529839628873,\n      -0.8665600915173833,\n      1.1842982408319151,\n      -0.31796708133550294,\n      0.8128205911156462,\n      -1.5304606802560012,\n      0.7172082478196012,\n      3.8991255032515086,\n      -3.3040909600755533,\n      -0.5955518486212532,\n      0.9580526373653772,\n      -3.0326820503072134,\n      2.075844247334887\n    ],\n    [\n      1.3559204473331512,\n      1.1523767775516405,\n      -2.508358539330804,\n      0.274000557888084,\n      -0.443733981323657,\n      0.16932022360007734,\n      -0.2888283315347642,\n      0.5171230891849156,\n      -0.22851056148086935,\n      0.3809340275553489,\n      -0.2002291453102668,\n      -0.18041801978639757,\n      -0.06724358433264975,\n      -0.6376642179487314,\n      0.7058797977793313,\n      -0.31803229031646163,\n      -0.8662503154279437,\n      1.1847663828497896,\n      0.7174227750427185,\n      0.812971565384974,\n      -1.5299678720403185,\n      -0.5954578847455293,\n      3.8990677396987152,\n      -3.3038742896680073,\n      -3.033342471964126,\n      2.075358461948772,\n      0.9575490099684263\n    ],\n    [\n      1.3557050147641527,\n      -2.5084751104641785,\n      1.152101417222144,\n      0.27561493124716874,\n      0.17077817807129247,\n      -0.4420468011525722,\n      -0.2893075917910168,\n      -0.22893468540616166,\n      0.5170816193533547,\n      0.38077465127441984,\n      -0.18082552035471647,\n      -0.20000642737304777,\n      -0.06753792763246488,\n      0.7049671587754693,\n      -0.6381274604471796,\n      -0.3181133655381924,\n      1.183987448995687,\n      -0.8664725772961693,\n      0.7176542426807513,\n      -1.530210105292445,\n      0.8130350327099113,\n      -0.5947706779944034,\n      -3.3035281871311484,\n      3.899870185992636,\n      2.0754106954805547,\n      -3.0335126080530848,\n      0.9576744378401009\n    ],\n    [\n      -2.508463101676718,\n      1.1521566369095548,\n      1.3559027983020024,\n      0.16858477142114542,\n      -0.44347022631407307,\n      0.27356471156124235,\n      -0.22936930142089446,\n      0.5168282497094815,\n      -0.28927513769757673,\n      -0.18060537117407108,\n      -0.20035107818813863,\n      0.3805727116515934,\n      0.7055800509701564,\n      -0.6380920437931494,\n      -0.06724037240432855,\n      1.1846004202278948,\n      -0.8663317759231879,\n      -0.3180940500973939,\n      -1.5305427309123336,\n      0.8132198814480333,\n      0.717200750275748,\n      -3.3040024793292773,\n      3.8997142171273933,\n      -0.5956546036877155,\n      0.9574653999149836,\n      2.0756721487699648,\n      -3.033726746594123\n    ],\n    [\n      -2.50794144260433,\n      1.3561265313025874,\n      1.1524989653252637,\n      0.1681397359937452,\n      0.2730747950117411,\n      -0.4439107008806234,\n      -0.2273744773708578,\n      -0.28812499249713297,\n      0.5181165226249134,\n      -0.18055564721189896,\n      0.38098813828111877,\n      -0.2002585668759204,\n      0.7053737378783104,\n      -0.06706558946891349,\n      -0.6381186494608667,\n      1.184590488451865,\n      -0.3177620084695446,\n      -0.8663069834294636,\n      -1.5305717075474181,\n      0.7170066210784077,\n      0.8132506808877732,\n      -3.3044992399651707,\n      -0.5958774447468135,\n      3.8991252888754566,\n      2.0757534639557425,\n      0.9576702868732402,\n      -3.032934311927463\n    ]\n  ],\n  "contract_sha256": "29ec91e1c436f35997606c6499d5e2854c95839623a57c7ad2a8fed2c0df0231",\n  "intercept": [\n    0.0003329251674269014,\n    -0.00045545547004437886,\n    -0.0006098751404643113,\n    0.00010179007208942919,\n    0.00031770010650142104,\n    0.00031291526450043564\n  ],\n  "manifest_sha256": "dd19cf10197e9d7600c27748cfa5eb024f59ad69145597526c3a27f35856d797",\n  "mean": [\n    0.053028587298149146,\n    0.053028587298149146,\n    0.053028587298149146,\n    0.1306998730193512,\n    0.1306998730193512,\n    0.1306998730193512,\n    0.21627414017861965,\n    0.21627414017861965,\n    0.21627414017861965,\n    0.0884054638588167,\n    0.0884054638588167,\n    0.0884054638588167,\n    0.19486624798702556,\n    0.19486624798702556,\n    0.19486624798702556,\n    0.4404533378179226,\n    0.4404533378179226,\n    0.4404533378179226,\n    0.8037571079576165,\n    0.8037571079576163,\n    0.8037571079576165,\n    0.08722215669084359,\n    0.08722215669084359,\n    0.08722215669084359,\n    0.0021864016584507225,\n    0.0021864016584507225,\n    0.002186401658450722\n  ],\n  "orders": [\n    "RGB",\n    "RBG",\n    "GRB",\n    "GBR",\n    "BRG",\n    "BGR"\n  ],\n  "replay_max_abs": 0.0,\n  "scale": [\n    0.014842181818209843,\n    0.014842181818209845,\n    0.014842181818209845,\n    0.007133049017358925,\n    0.007133049017358925,\n    0.007133049017358925,\n    0.02672573316340951,\n    0.02672573316340951,\n    0.026725733163409506,\n    0.04172575761150148,\n    0.04172575761150148,\n    0.04172575761150148,\n    0.06793678346333133,\n    0.0679367834633313,\n    0.0679367834633313,\n    0.15186766216803435,\n    0.15186766216803438,\n    0.15186766216803438,\n    0.1474852337494775,\n    0.14748523374947747,\n    0.1474852337494775,\n    0.016367648282475014,\n    0.016367648282475018,\n    0.016367648282475018,\n    0.0010196368949520356,\n    0.0010196368949520359,\n    0.001019636894952036\n  ],\n  "threshold": 0.8\n}\n'
import hashlib, json
import numpy as np
from scipy import ndimage as ndi

ORDERS = ("RGB", "RBG", "GRB", "GBR", "BRG", "BGR")
PERMS = {'RGB': (0, 1, 2), 'RBG': (0, 2, 1), 'GRB': (1, 0, 2), 'GBR': (1, 2, 0), 'BRG': (2, 0, 1), 'BGR': (2, 1, 0)}
VARIANTS = ("clean", "perm", "gamma", "blur", "mixA", "mixT")
POLICIES = ("ident", "soft", "hard")


def _f(x): return x.astype(np.float32) / 255.
def _u(x): return np.clip(np.rint(x * 255.), 0, 255).astype(np.uint8)
def gray(x): return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
def saturation(img, s):
    x = _f(img); return _u(s * x + (1 - s) * gray(x)[..., None])
def gamma(img, g, gain=1.0): return _u(gain * _f(img) ** g)
def ps_permute(img, name): return np.ascontiguousarray(img[..., list(PERMS[name])])
def blur(img, sigma): return _u(ndi.gaussian_filter(_f(img), (sigma, sigma, 0)))
def apply(img, spec):
    for name, p in spec:
        img = {'saturation': saturation, 'gamma': gamma, 'permute': ps_permute, 'blur': blur}[name](img, p)
    return img


def seed_of(id_, tag, prefix="rpl"):
    return int.from_bytes(hashlib.sha256(f'{prefix}|{tag}|{id_}'.encode()).digest()[:8], 'little')


def spec(id_, variant):
    if variant == "clean": return []
    if variant == "perm":
        r = np.random.default_rng(seed_of(id_, "perm")); return [('permute', ['RBG', 'GRB', 'GBR', 'BRG', 'BGR'][r.integers(5)])]
    if variant == "gamma":
        r = np.random.default_rng(seed_of(id_, "gamma")); return [('gamma', float(np.exp(r.uniform(np.log(0.5), np.log(2.0)))))]
    if variant == "blur": return [('blur', 0.75)]
    if variant == "mixA":
        r = np.random.default_rng(seed_of(id_, 'mixA', prefix="psB")); s = []
        if r.random() < 0.5: s.append(('gamma', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
        if r.random() < 0.3: s.append(('blur', float(r.uniform(0.5, 1.5))))
        if r.random() < 0.3: s.append(('saturation', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
        if r.random() < 0.5: s.append(('permute', ['RBG', 'GRB', 'GBR', 'BRG', 'BGR'][r.integers(5)]))
        return s
    if variant == "mixT":
        r = np.random.default_rng(seed_of(id_, "mixT")); s = []
        if r.random() < 0.30: s.append(('gamma', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
        if r.random() < 0.24: s.append(('blur', float(r.uniform(0.7, 0.8))))
        if r.random() < 0.04: s.append(('saturation', float(np.exp(r.uniform(np.log(0.5), np.log(2.0))))))
        if r.random() < 0.32: s.append(('permute', ['RBG', 'GRB', 'GBR', 'BRG', 'BGR'][r.integers(5)]))
        return s
    raise ValueError(variant)


def variant(img, id_, v):
    assert img.dtype == np.uint8 and img.shape == (256, 256, 3)
    return apply(img, spec(id_, v))


def permute(pixels, order): return np.ascontiguousarray(pixels[..., ["RGB".index(c) for c in order]])
def inverse(order): return "".join("RGB"[order.index(c)] for c in "RGB")


def features(img):
    a = img[::4, ::4].astype(np.float32) / 255.
    edge = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[8:-8, :8].reshape(-1, 3), a[8:-8, -8:].reshape(-1, 3)])
    centre = a[16:48, 16:48].reshape(-1, 3)
    dx = (a[:, 1:] - a[:, :-1]).reshape(-1, 3)
    covariance = np.cov(dx.T)
    return np.concatenate([np.quantile(edge, [.1, .5, .9], axis=0).ravel(), np.quantile(centre, [.1, .5, .9, .99], axis=0).ravel(),
                           dx.std(0), covariance[np.triu_indices(3, 1)]])


class Posterior:
    def __init__(self):
        raw = PERMUTATION_MODEL_JSON.encode(); assert hashlib.sha256(raw).hexdigest().startswith("f7fbaa422313f29f")
        d = json.loads(raw); assert d["orders"] == list(ORDERS) and d["threshold"] == .8
        self.mean, self.scale = np.asarray(d["mean"]), np.asarray(d["scale"]); self.coef, self.b = np.asarray(d["coef"]), np.asarray(d["intercept"])

    def __call__(self, img):
        z = ((features(img) - self.mean) / self.scale) @ self.coef.T + self.b; z = np.exp(z - z.max()); return z / z.sum()


def flagged(post): return int(post.argmax()) != 0 and post.max() >= .8


def requests_all(img, post):
    """Deployed CNN rule (robust.outputs soft_conf_tta): flagged images are scored under all six undone orders."""
    req = [(0, img)]
    if flagged(post): req += [(c, permute(img, inverse(ORDERS[c]))) for c in range(1, 6)]
    return req


def _conf(x):  # x (views, classes): confidence-weighted TTA, w = .5 + .5 max
    w = .5 + .5 * x.max(-1); return (w[:, None] * x).sum(0) / w.sum()


def combine_conf(post, scored):
    """scored: order -> (8 views, 10). Returns (3,10): ident = ordinary D4 mean; soft = soft_conf_tta; hard = hard_conf_tta."""
    ident = scored[0].mean(0)
    if not flagged(post): return np.stack([ident, ident, ident])
    soft = sum(post[c] * scored[c] for c in range(6))
    return np.stack([ident, _conf(soft), _conf(scored[int(post.argmax())])])
# ---------------- replay kernel body (members cnb / cnl / lp) ----------------
import hashlib, json, os, subprocess, sys, time
T0 = time.time(); W = "/kaggle/working"; OUT = W + "/out"


def find(name, sub=None):
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if name in files and (sub is None or root.endswith(sub)): return root
    raise SystemExit("missing " + name + " " + str(sub))


def worker(gpu, jobs):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import numpy as np, pandas as pd, torch
    from PIL import Image
    from torch import nn
    from torch.nn import functional as F
    from scipy.ndimage import map_coordinates
    B = find("hp_convnext.py"); sys.path.insert(0, B); from hp_convnext import ConvNeXtTiny
    IMG = find("train_00000.png"); TEST = os.path.join(os.path.dirname(IMG), "test")
    sys.addaudithook(lambda e, a: (_ for _ in ()).throw(RuntimeError("COMPLIANCE test path " + a[0]))
                     if e == "open" and isinstance(a[0], str) and (os.path.realpath(a[0]).startswith(TEST + os.sep) or __import__("re").fullmatch(r"test_\d+\.png", os.path.basename(a[0]))) else None)
    DEV = torch.device("cuda"); AC = dict(device_type="cuda", dtype=torch.float16)
    MEAN = torch.tensor((0.485, 0.456, 0.406), device=DEV)[None, :, None, None]; STD = torch.tensor((0.229, 0.224, 0.225), device=DEV)[None, :, None, None]
    PC = [f"p{i}" for i in range(10)]
    SPEC = dict(lp=((3, 3, 9, 3), (96, 192, 384, 768)), cnb=((3, 3, 27, 3), (128, 256, 512, 1024)), cnl=((3, 3, 27, 3), (192, 384, 768, 1536)))
    _r = 1.5 * (128 / 1.5) ** (np.arange(224) / 223); _t = 2 * np.pi * np.arange(224) / 224
    LPY = 127.5 + _r[:, None] * np.sin(_t)[None]; LPX = 127.5 + _r[:, None] * np.cos(_t)[None]

    def prep(a, arm):  # uint8 256 -> uint8 224, exactly as the regen kernels
        if arm == "lp":
            a = a.astype(np.float32)
            return np.stack([map_coordinates(a[..., c], [LPY, LPX], order=1, mode="nearest") for c in range(3)], -1).clip(0, 255).round().astype(np.uint8)
        return np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC))

    def view(x, v, arm):
        if arm == "lp":
            x = torch.roll(x, (v % 4) * 56, 3); return torch.flip(x, (3,)) if v >= 4 else x
        x = torch.rot90(x, v % 4, (2, 3)); return torch.flip(x, (3,)) if v >= 4 else x

    class Net(nn.Module):
        def __init__(self, arm):
            super().__init__(); dep, dim = SPEC[arm]; b = ConvNeXtTiny(dep, dim)
            self.stem, self.stages, self.head_norm = b.stem, b.stages, b.head.norm
            self.head = nn.Sequential(nn.Linear(b.num_features, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 10))

        def forward(self, x):
            return self.head(self.head_norm(self.stages(self.stem(x)).mean((2, 3), keepdim=True)).flatten(1))

    POST = Posterior()
    for arm, seed, fold in jobs:
        dst = f"{OUT}/{arm}_s{seed}_fold{fold}.npz"
        if os.path.exists(dst): continue
        src = find(f"fold{fold}.pt", f"{arm}_s{seed}")
        ref = pd.read_csv(f"{src}/fold{fold}.csv"); ids = ref.id.to_numpy(str); P0 = ref[PC].to_numpy()
        net = Net(arm); net.load_state_dict(torch.load(f"{src}/fold{fold}.pt", map_location="cpu", weights_only=True), strict=True); net.to(DEV).eval()

        def member(arrs):  # list of uint8 256x256x3 -> (n, 8 views, 10) probabilities
            px = np.stack([prep(a, arm) for a in arrs]); out = []
            with torch.inference_mode(), torch.autocast(**AC):
                for j in range(0, len(px), 64):
                    x = torch.from_numpy(px[j:j + 64]).to(DEV).permute(0, 3, 1, 2).float().div_(255); x = (x - MEAN) / STD
                    out.append(np.stack([F.softmax(net(view(x, v, arm)).float(), 1).cpu().numpy() for v in range(8)], 1))
            return np.concatenate(out)

        def load(i):
            with Image.open(f"{IMG}/{i}.png") as im: return np.asarray(im.convert("RGB"))

        err = float(np.abs(member([load(i) for i in ids[:64]]).mean(1) - P0[:64]).max()); print("REPRO", arm, seed, fold, err, flush=True)
        assert err < 5e-3, err
        n = len(ids); PR = np.zeros((6, 6, n)); PP = np.zeros((6, 3, n, 10)); BANK = np.zeros((6, 6, n, 8, 10), np.float16); t = time.time()
        for s in range(0, n, 16):
            jobs_, arrs = [], []
            for i in range(s, min(s + 16, n)):
                raw = load(ids[i])
                for vi, v in enumerate(VARIANTS):
                    img = variant(raw, ids[i], v); PR[vi, :, i] = POST(img)
                    for c in range(6): jobs_.append((i, vi, c)); arrs.append(img if c == 0 else permute(img, inverse(ORDERS[c])))
            probs = member(arrs); sc = {}
            for (i, vi, c), p in zip(jobs_, probs): sc.setdefault((i, vi), {})[c] = p; BANK[vi, c, i] = p
            for (i, vi), scored in sc.items(): PP[vi, :, i] = combine_conf(PR[vi, :, i], scored)
            if s % 160 == 0: print("S", arm, seed, fold, s, n, f"{time.time()-t:.0f}s", flush=True)
        assert np.abs(PP[0, 0] - P0).max() < 5e-3
        np.savez_compressed(dst + ".tmp.npz", ids=ids, label=ref.label.to_numpy(), group=ref.group.to_numpy(), fold=ref.fold.to_numpy(),
                            post=PR, prob=PP, bank=BANK, variants=np.array(VARIANTS), policies=np.array(POLICIES), orders=np.array(ORDERS))
        os.replace(dst + ".tmp.npz", dst); print("DONE", arm, seed, fold, f"{time.time()-t:.0f}s repro {err:.2e}", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    JOBS = [(a, s, f) for a, s in RUNS for f in (1, 2, 3, 4)]
    if len(sys.argv) > 1:
        g, n = int(sys.argv[1]), int(sys.argv[2]); worker(g, JOBS[g::n]); sys.exit(0)
    import torch
    n = max(1, torch.cuda.device_count()); SELF = globals().get("__file__")
    if SELF and os.path.exists(SELF):
        ps = [subprocess.Popen([sys.executable, "-u", SELF, str(g), str(n)]) for g in range(n)]; rc = [p.wait() for p in ps]
    else:
        worker(0, JOBS); rc = [0]
    json.dump(dict(rc=rc, done=sorted(os.listdir(OUT)), seconds=time.time() - T0), open(W + "/RESULT.json", "w"), indent=1); print("RESULT", rc, flush=True)
