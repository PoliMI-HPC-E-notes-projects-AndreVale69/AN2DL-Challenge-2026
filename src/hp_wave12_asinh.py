"""HP Wave 12 step 2: does an asinh-stretched input help fully fine-tuned DINOv3 on class 0?

Hypothesis (from the 2026-11-29 boundary rater study + shared-mistake review): class 0
("tangled mess") errors toward loose spirals (7) involve faint tidal/disturbed structure
that an asinh stretch makes visible. Matched comparison on HP only:
  base  = Dell D2_full recipe (DINOv3 ConvNeXt-Tiny, all stages trainable, 12 epochs,
          batch 32, AdamW wd .05, 1-epoch warmup + cosine, random D4, seed 42, 224 bicubic)
  asinh = identical, but each 256 px image is first asinh-stretched with the exact
          formula of the blinded review sheets: arcsinh(3 (x - median) / std), min-max to 0..255.
Both arms are trained on HP (GTX 1050, FP32) so hardware cancels. Strict folds 1-4 only;
fold 0 never read. Predeclared gate in protocol.json; no threshold or weight search.
Usage: python src/hp_wave12_asinh.py [--analyse-only]
"""
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np, pandas as pd, torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hp_convnext import load_dinov3  # noqa: E402
from hp_runtime_safety import ThermalGovernor, atomic_write_json, file_sha, disk_free  # noqa: E402

R = ROOT / "outputs/runs/hp/wave12_asinh_d2full_20261129"
STRICT = ROOT / "outputs/runs/hp/wave5/strict_development.csv"
STRICT_SHA = "2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8"
WEIGHTS = R / "weights/convnext_tiny.dinov3_lvd1689m.model.safetensors"
WEIGHTS_SHA = "a7637753a2e85d709d1a5474e13382d39e7bc581a35868b477585c970f36847f"
HP6 = ROOT / "outputs/runs/hp/wave5/oof/six_block/probabilities.csv"
ARMS, FOLDS = ("base", "asinh"), (1, 2, 3, 4)
EPOCHS, BATCH, SEED = 12, 32, 42
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PC = [f"p{i}" for i in range(10)]
GATE = dict(
    primary="pooled 4-fold weighted F1 of 50/50 arithmetic HP6+arm: asinh - base >= +0.003, "
            "paired safety-group bootstrap (2000 reps, seed 20261129) P(delta>0) >= 0.9, and >= 3 of 4 folds non-negative",
    secondary="class-0 F1 (ensemble) asinh - base >= +0.03 with standalone weighted F1 drop <= 0.005",
    guard="macro F1 (ensemble) drop <= 0.005",
    decision="promote asinh input for a Dell/HP follow-up only if primary or secondary passes and the guard holds; otherwise reject. No final fit, no test inference, no upload.")
STATUS, HEART = R / "status.json", R / "heartbeat.json"
GOV = ThermalGovernor(heartbeat=HEART)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def status(stage, **kw):
    atomic_write_json(STATUS, dict(stage=stage, at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw))


def asinh_u8(a):
    a = a.astype(np.float64)
    s = np.arcsinh((a - np.median(a)) / (a.std() + 1e-6) * 3)
    return (255 * (s - s.min()) / (np.ptp(s) + 1e-9)).astype(np.uint8)


def load_pixels(ids, arm):
    out = np.empty((len(ids), 224, 224, 3), np.uint8)
    for i, id_ in enumerate(ids):
        with Image.open(ROOT / "data/train" / f"{id_}.png") as im:
            a = np.asarray(im.convert("RGB"))
        assert a.shape == (256, 256, 3)
        if arm == "asinh":
            a = asinh_u8(a)
        out[i] = np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC))
    return out


def d4(x, v):
    x = torch.rot90(x, v % 4, (2, 3))
    return torch.flip(x, (3,)) if v >= 4 else x


def to_input(px, views):
    x = torch.from_numpy(px).to(DEV).permute(0, 3, 1, 2).float().div_(255)
    x = (x - torch.tensor(MEAN, device=DEV)[None, :, None, None]) / torch.tensor(STD, device=DEV)[None, :, None, None]
    return torch.stack([d4(x[i:i + 1], int(v))[0] for i, v in enumerate(views)]).contiguous()


class Net(nn.Module):
    """Dell D2_full head on the DINOv3 ConvNeXt-Tiny backbone (all stages trainable)."""
    def __init__(self):
        super().__init__()
        b = load_dinov3(WEIGHTS)
        self.stem, self.stages, self.head_norm = b.stem, b.stages, b.head.norm
        self.head = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 10))

    def forward(self, x):
        z = self.stages(self.stem(x)).mean((2, 3), keepdim=True)
        return self.head(self.head_norm(z).flatten(1))

    def groups(self):
        parts = [self.stem, *self.stages]; rates = [2e-5, 2e-5, 2e-5, 2e-5, 5e-5]
        g = [dict(params=list(p.parameters()), lr=r) for p, r in zip(parts, rates)]
        return g + [dict(params=list(self.head_norm.parameters()), lr=5e-5), dict(params=list(self.head.parameters()), lr=1e-3)]


def strict():
    assert file_sha(STRICT) == STRICT_SHA, "strict manifest digest"
    d = pd.read_csv(STRICT)
    assert set(d.fold) == set(FOLDS) and len(d) == 2104, "strict population (fold 0 must be absent)"
    return d


def protocol(micro):
    p = R / "protocol.json"
    cur = dict(id="HP-W12-asinh-d2full-v1", hypothesis=__doc__.strip().splitlines()[0], arms=ARMS, folds=FOLDS, epochs=EPOCHS,
               batch=BATCH, micro=micro, seed=SEED, optimizer="AdamW wd .05; lr stem/stages0-2 2e-5, stage3 5e-5, head_norm 5e-5, head 1e-3",
               schedule="1 epoch linear warmup then per-step cosine", loss="CE", augmentation="random D4 per image", tta="mean softmax over 8 D4 views",
               precision="FP32", gate=GATE, strict_sha256=STRICT_SHA, weights_sha256=WEIGHTS_SHA, hp6_reference_sha256=file_sha(HP6),
               source_sha256=file_sha(Path(__file__)), convnext_sha256=file_sha(ROOT / "src/hp_convnext.py"),
               runtime_sha256=file_sha(ROOT / "src/hp_runtime_safety.py"),
               feature_check="hp_convnext reproduces Dell archived DINOv3 pre-logits on 16 strict images: max_abs 0.00196 (fp16 archive), cos_min 0.9999999",
               scope="strict development folds 1-4 only; no fold 0, no test data, no external data, no final fit, no upload; diagnostic Codex rater answers never used")
    if p.exists():
        old = json.loads(p.read_text())
        assert {k: v for k, v in old.items() if k != "sealed_at"} == cur, "protocol changed after sealing; create a new numbered protocol"
        return old
    cur["sealed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); atomic_write_json(p, cur); return cur


def choose_micro():
    """Largest micro-batch (16 or 8) that fits one full training step; fixed for all fits."""
    q = R / "qualification.json"
    if q.exists():
        return json.loads(q.read_text())["micro"]
    for m in (16, 8, 4):
        try:
            torch.manual_seed(0); net = Net().to(DEV); opt = torch.optim.AdamW(net.groups(), weight_decay=.05)
            x = torch.randn(m, 3, 224, 224, device=DEV); y = torch.zeros(m, dtype=torch.long, device=DEV)
            t = time.perf_counter()
            for _ in range(3):
                opt.zero_grad(); F.cross_entropy(net(x), y).backward(); opt.step(); GOV.step()
            if DEV.type == "cuda": torch.cuda.synchronize()
            rec = dict(micro=m, seconds_per_micro=(time.perf_counter() - t) / 3, device=str(DEV),
                       name=torch.cuda.get_device_name() if DEV.type == "cuda" else "cpu",
                       peak_mib=torch.cuda.max_memory_allocated() / 2 ** 20 if DEV.type == "cuda" else None, torch=torch.__version__)
            del net, opt, x, y; torch.cuda.empty_cache() if DEV.type == "cuda" else None
            atomic_write_json(q, rec); print("QUALIFIED", rec, flush=True); return m
        except torch.OutOfMemoryError:
            del net; torch.cuda.empty_cache(); print("OOM micro", m, flush=True)
    raise RuntimeError("OOM: no micro-batch fits")


def fit(arm, f, d, micro):
    out = R / "runs" / arm / f"fold{f}"; out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        return
    tr, va = d[d.fold.ne(f)].reset_index(drop=True), d[d.fold.eq(f)].reset_index(drop=True)
    cfg = dict(arm=arm, fold=f, train_n=len(tr), val_n=len(va), protocol_sha256=file_sha(R / "protocol.json"))
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    if DEV.type == "cuda": torch.cuda.manual_seed_all(SEED)
    net = Net().to(DEV); opt = torch.optim.AdamW(net.groups(), weight_decay=.05)
    steps = math.ceil(len(tr) / BATCH); total = steps * EPOCHS
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / steps if s < steps else .5 * (1 + math.cos(math.pi * (s - steps) / (total - steps))))
    hist, ck = [], out / "resume.pt"
    if ck.exists():
        st = torch.load(ck, weights_only=False)
        assert st["config"] == cfg, "incompatible resume"
        net.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["numpy"]; torch.set_rng_state(st["torch"]); hist = st["history"]
        if DEV.type == "cuda": torch.cuda.set_rng_state(st["cuda"])
        print("RESUME", arm, f, "epoch", len(hist), flush=True)
    px, y = load_pixels(tr.id, arm), tr.label.to_numpy()
    for ep in range(len(hist), EPOCHS):
        status("fit", arm=arm, fold=f, epoch=ep + 1); GOV.cool(82); net.train(); t0 = time.perf_counter(); ls = 0.
        order = rng.permutation(len(tr))
        for j in range(0, len(tr), BATCH):
            idx = order[j:j + BATCH]; views = rng.integers(0, 8, len(idx)); opt.zero_grad(set_to_none=True)
            for k in range(0, len(idx), micro):
                sub = idx[k:k + micro]
                loss = F.cross_entropy(net(to_input(px[sub], views[k:k + micro])), torch.from_numpy(y[sub]).to(DEV), reduction="sum") / len(idx)
                assert torch.isfinite(loss), "SCIENTIFIC nonfinite loss"
                loss.backward(); ls += loss.item() * len(idx); GOV.step()
            opt.step(); sched.step()
        hist.append(dict(epoch=ep + 1, loss=ls / len(tr), seconds=time.perf_counter() - t0, lr_head=sched.get_last_lr()[-1], governor=GOV.summary()))
        tmp = ck.with_suffix(".tmp")
        torch.save(dict(config=cfg, model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), numpy=rng.bit_generator.state,
                        torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if DEV.type == "cuda" else None, history=hist), tmp)
        os.replace(tmp, ck); atomic_write_json(out / "history.json", hist); print("EPOCH", arm, f, hist[-1]["epoch"], round(hist[-1]["loss"], 4), round(hist[-1]["seconds"]), flush=True)
    del px
    net.eval(); vx = load_pixels(va.id, arm); P = np.zeros((len(va), 10))
    with torch.inference_mode():
        for j in range(0, len(va), 32):
            b = vx[j:j + 32]
            for v in range(8):
                P[j:j + len(b)] += F.softmax(net(to_input(b, [v] * len(b))), 1).cpu().numpy() / 8; GOV.step()
    assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-5)
    pr = va[["id", "label", "fold", "group"]].copy(); pr[PC] = P; pr.to_csv(out / "probabilities.csv", index=False)
    torch.save(dict(config=cfg, model=net.state_dict()), out / "final.pt")
    atomic_write_json(out / "complete.json", dict(config=cfg, history=hist, probabilities_sha256=file_sha(out / "probabilities.csv"), final_sha256=file_sha(out / "final.pt")))
    ck.unlink(missing_ok=True); print("COMPLETE", arm, f, flush=True)


def wf1(y, p):
    from sklearn.metrics import f1_score
    return f1_score(y, p, average="weighted")


def analyse():
    from sklearn.metrics import f1_score
    d = strict(); hp6 = pd.read_csv(HP6).set_index("id").loc[d.id]
    have = {a: [f for f in FOLDS if (R / "runs" / a / f"fold{f}" / "complete.json").exists()] for a in ARMS}
    folds = [f for f in FOLDS if all(f in have[a] for a in ARMS)]
    rows, res = [], dict(folds_complete=folds, gate=GATE)
    if not folds:
        atomic_write_json(R / "results.json", res); return res
    P = {a: pd.concat([pd.read_csv(R / "runs" / a / f"fold{f}" / "probabilities.csv") for f in folds]).set_index("id") for a in ARMS}
    ids = P["base"].index; y = P["base"].label.to_numpy(); fo = P["base"].fold.to_numpy(); g = P["base"].group.to_numpy()
    H = hp6.loc[ids, PC].to_numpy()
    pred = {}
    for a in ARMS:
        S = P[a].loc[ids, PC].to_numpy(); pred[a] = S.argmax(1); pred[a + "+hp6"] = (0.5 * S + 0.5 * H).argmax(1)
    pred["hp6"] = H.argmax(1)
    dell = pd.concat([pd.read_csv(R / f"reference/dell_D2_full_oof/f{f}.csv") for f in folds]).set_index("id").loc[ids, PC].to_numpy()
    pred["dell_D2_full(xpu)"] = dell.argmax(1); pred["dell_D2_full+hp6"] = (0.5 * dell + 0.5 * H).argmax(1)
    for k, p in pred.items():
        f1c = f1_score(y, p, average=None, labels=range(10))
        rows.append(dict(model=k, wF1=wf1(y, p), macroF1=f1c.mean(), class0_F1=f1c[0], class6_F1=f1c[6], class7_F1=f1c[7],
                         **{f"wF1_f{f}": wf1(y[fo == f], p[fo == f]) for f in folds}))
    tab = pd.DataFrame(rows); tab.to_csv(R / "summary.csv", index=False)
    # paired safety-group bootstrap of the primary delta
    rs = np.random.default_rng(20261129); ug = np.unique(g); gi = {k: np.flatnonzero(g == k) for k in ug}; deltas = []
    a1, b1 = pred["asinh+hp6"], pred["base+hp6"]
    for _ in range(2000):
        idx = np.concatenate([gi[k] for k in rs.choice(ug, len(ug))]); deltas.append(wf1(y[idx], a1[idx]) - wf1(y[idx], b1[idx]))
    t = tab.set_index("model")
    dE = t.loc["asinh+hp6", "wF1"] - t.loc["base+hp6", "wF1"]; dfold = [t.loc["asinh+hp6", f"wF1_f{f}"] - t.loc["base+hp6", f"wF1_f{f}"] for f in folds]
    d0 = t.loc["asinh+hp6", "class0_F1"] - t.loc["base+hp6", "class0_F1"]; dS = t.loc["asinh", "wF1"] - t.loc["base", "wF1"]
    dM = t.loc["asinh+hp6", "macroF1"] - t.loc["base+hp6", "macroF1"]; pgt = float(np.mean(np.array(deltas) > 0))
    complete = len(folds) == 4
    primary = complete and dE >= .003 and pgt >= .9 and sum(x >= 0 for x in dfold) >= 3
    secondary = complete and d0 >= .03 and dS >= -.005
    guard = dM >= -.005
    res.update(delta_ensemble_wF1=dE, delta_per_fold=dfold, bootstrap_p_gt0=pgt, delta_class0_F1=d0, delta_standalone_wF1=dS, delta_macro=dM,
               primary=bool(primary), secondary=bool(secondary), guard=bool(guard),
               verdict=("PROMOTE" if (primary or secondary) and guard else "REJECT") if complete else "INCOMPLETE")
    atomic_write_json(R / "results.json", res)
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    md = "\n".join(["| " + " | ".join(tab.columns) + " |", "|" + "---|" * len(tab.columns)] + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in tab.itertuples(index=False)])
    (R / "REPORT.md").write_text(f"# HP Wave 12: asinh input for fully fine-tuned DINOv3\n\nFolds complete: {folds}. Verdict: **{res['verdict']}**\n\n{md}\n\n"
                                 f"Ensemble delta {dE:+.4f} (folds {[round(x, 4) for x in dfold]}, bootstrap P>0 {pgt:.3f}); class-0 F1 delta {d0:+.4f}; standalone delta {dS:+.4f}; macro delta {dM:+.4f}.\n\n"
                                 f"Gate: {json.dumps(GATE, indent=1)}\n\nDell D2_full rows are the XPU/BF16 archive, shown only as a cross-hardware reference.\n")
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--analyse-only", action="store_true"); a = ap.parse_args()
    try:
        if a.analyse_only:
            print(json.dumps(analyse(), indent=1, default=str)); return
        assert DEV.type == "cuda" or os.environ.get("HP_ALLOW_CPU_TEST"), "CUDA unavailable"
        assert file_sha(WEIGHTS) == WEIGHTS_SHA, "weights digest"
        assert disk_free(R) > 6 * 2 ** 30, "DISK free space below 6 GiB"
        torch.set_num_threads(4); d = strict(); R.mkdir(parents=True, exist_ok=True)
        status("qualify"); micro = choose_micro(); protocol(micro)
        for f in FOLDS:
            for arm in ARMS:
                fit(arm, f, d, micro); analyse()
        res = analyse(); status("complete", verdict=res.get("verdict")); print("DONE", res.get("verdict"), flush=True)
    except Exception as e:
        status("failed", error=f"{type(e).__name__}: {e}"); print("ERROR", type(e).__name__, e, flush=True); sys.exit(75)


if __name__ == "__main__":
    main()
