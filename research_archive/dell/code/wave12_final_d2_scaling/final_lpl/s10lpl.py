"""S-next-11 candidate (user 2026-12-01: autonomous research, extra submissions allowed): LOG-POLAR DINOv3 ConvNeXt-Large final
fits = s8cnl.py (ConvNeXt-L factory, D2_full recipe, approved 2,979 images, identical selective-RGB test inference) with the
two k11/s10lp log-polar hooks (extract.FG.crop_resize -> 224x224 log-polar about the centre; extract.d4 -> angle roll/flip,
training views 8..455). OOF (Kaggle k14, 4 paired T4 seeds 42-45): replacing ConvNeXt-L by log-polar L in .35 HP6 + .65 (LP+B+L)/3
per-seed +.0042 +.0019 +.0063 +.0016, bag +.0029 (.8538 -> .8568), P .85; deployed-count replay +.0032 (formal gate FAIL: bag < .003, P < .9).
No upload from this script. Usage: s10lpl.py fit SEED | s10lpl.py infer SEED
"""
import os, sys, math, time, json
from pathlib import Path
ROOT = Path(os.environ["WAVE10_ROOT"]).resolve()
sys.path[:0] = [str(ROOT / "src/wave11_s_next")]
import run as prior  # verified S-next runner (preflight, load_net, constants)
import numpy as np, pandas as pd, torch
C, W, R, F = prior.C, prior.W, prior.R, prior.F
from model import Foundation
import hashlib, timm
from safetensors.torch import load_file
_WD = Path("/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/dell/direct_weights_dinov3_large")
_SHA = "77f63fee584d2c38416b865ee4b1bf9d4416df93a44ef641c2675de08d538a7b"


def cnl_net(recipe=None):
    st = _WD / "model.safetensors"; assert hashlib.file_digest(st.open("rb"), "sha256").hexdigest() == _SHA
    pc = json.loads((_WD / "config.json").read_text())["pretrained_cfg"]
    bb = timm.create_model("convnext_large", pretrained=False, num_classes=0); bb.load_state_dict(load_file(str(st)), strict=True)
    net = Foundation(prior.RECIPE, backbone=bb)
    net.info = dict(mean=pc["mean"], std=pc["std"], interpolation=pc["interpolation"], arch="convnext_large", weights=str(st),
                    weights_sha256=_SHA, revision=(_WD / "revision").read_text().strip())
    return net


prior.Foundation = cnl_net  # prior.load_net builds Foundation(RECIPE): route it to the ConvNeXt-Base factory

from scipy.ndimage import map_coordinates
_r = 1.5 * (128 / 1.5) ** (np.arange(224) / 223); _t = 2 * np.pi * np.arange(224) / 224
_LPY = 127.5 + _r[:, None] * np.sin(_t)[None]; _LPX = 127.5 + _r[:, None] * np.cos(_t)[None]


def logpolar(img, bx=None, size=224):
    assert bx is None and size == 224 and img.shape == (256, 256, 3)
    a = img.astype(np.float32)
    return np.stack([map_coordinates(a[..., c], [_LPY, _LPX], order=1, mode="nearest") for c in range(3)], -1).clip(0, 255).round().astype(np.uint8)


def lp_d4(x, v):
    if v < 8: sh, fl = (v % 4) * 56, v >= 4
    else: sh, fl = (v - 8) % 224, (v - 8) >= 224
    x = torch.roll(x, sh, 3); return torch.flip(x, (3,)) if fl else x


def install_logpolar(extract):
    extract.FG.crop_resize = logpolar; extract.d4 = lp_d4


RUN = prior.RUN
OUT = RUN / "final_lpl_20261201"
SEL = RUN / "final_selective_rgb_20261129"


def status(**kw):
    p = OUT / "status.json"; d = C.read(p) if p.exists() else {}
    d.update(updated=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw); C.write(p, d); print("STATUS", json.dumps(kw), flush=True)


def seed_config(config, seed):
    return {**config, "seed": seed, "authorization": "User 2026-12-01: autonomous research, extra submissions allowed; log-polar ConvNeXt-L final fit", "view": "logpolar_k11"}


def fit(m, config, extract, seed):
    T = OUT / f"training_s{seed}"; T.mkdir(parents=True, exist_ok=True)
    C.immutable(T / "config.json", config)
    final = T / "final.pt"; record = T / "training_complete.json"
    if record.exists():
        d = C.read(record); C.verify(final, d["sha256"]); return
    torch.manual_seed(seed); torch.xpu.manual_seed_all(seed); rng = np.random.default_rng(seed)
    net = cnl_net().to("xpu"); names = W.state_names(net)
    opt = torch.optim.AdamW(net.parameter_groups(), weight_decay=.05)
    steps = math.ceil(len(m) / 32); total = steps * 12
    decay = lambda step: (step + 1) / steps if step < steps else .5 * (1 + math.cos(math.pi * (step - steps) / (total - steps)))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, decay)
    history = []; pointer = T / "resume.json"
    if pointer.exists():
        ptr = C.read(pointer); ck = torch.load(C.verify(T / "resume.pt", ptr["sha256"]), map_location="cpu", weights_only=True)
        C.check(ck["config"] == config and len(ck["history"]) == ptr["epoch"], "resume mismatch")
        W.restore(net, ck["model"], names); opt.load_state_dict(ck["optimizer"]); sch.load_state_dict(ck["scheduler"])
        rng.bit_generator.state = ck["numpy"]; torch.set_rng_state(ck["torch"]); torch.xpu.set_rng_state(ck["xpu"]); history = ck["history"]; del ck
    raw = W.read_images(m.id, ROOT / "data/train"); pixels = W.resize(raw, extract); del raw
    y = m.label.to_numpy()
    for epoch in range(len(history), 12):
        C.guard(OUT); torch.xpu.reset_peak_memory_stats(); net.configure(epoch); net.train()
        t = time.perf_counter(); loss = 0.; order = rng.permutation(len(m))
        for j in range(0, len(m), 32):
            ii = order[j:j + 32]; views = 8 + rng.integers(0, 448, len(ii)); x = W.input_batch(pixels[ii], views, net.info, "xpu", extract)
            yt = torch.tensor(y[ii], device="xpu"); loss += len(ii) * W.finite_step(net, x, yt, opt, audit=j == 0); sch.step()
        history.append(dict(epoch=epoch + 1, loss=loss / len(m), seconds=time.perf_counter() - t, updates=(epoch + 1) * steps,
                            exposure=(epoch + 1) * len(m), peak_bytes=W.memory_guard("xpu")))
        W.save(T / "resume.pt", dict(config=config, model=W.model_state(net, names), optimizer=opt.state_dict(), scheduler=sch.state_dict(),
                                      history=history, numpy=rng.bit_generator.state, torch=torch.get_rng_state(), xpu=torch.xpu.get_rng_state()))
        C.write(pointer, dict(epoch=epoch + 1, sha256=C.sha(T / "resume.pt"))); C.write(T / "history.json", history)
        status(stage="final_training", seed=seed, epoch=epoch + 1, loss=history[-1]["loss"])
    C.check(history[-1]["exposure"] == 35748 and history[-1]["updates"] == 1128, "matched final exposure")
    W.save(final, dict(config=config, model=W.model_state(net, names), history=history))
    C.write(record, dict(sha256=C.sha(final), config_sha256=C.sha(T / "config.json"), exposure=35748, updates=1128))
    (T / "resume.pt").unlink(missing_ok=True)


def selection(template):
    meta = C.read(SEL / "posterior_scan.json"); C.verify(SEL / "posterior_scan.npz", meta["sha256"])
    with np.load(SEL / "posterior_scan.npz", allow_pickle=False) as a:
        C.check(np.array_equal(a["id"], template.id.to_numpy(str)), "scan ids"); post = a["posterior"]
    return post, (post.max(1) >= .8) & (post.argmax(1) != 0)


def infer(template, config, extract, seed):
    T = OUT / f"training_s{seed}"; d = C.read(T / "training_complete.json")
    net = prior.load_net(T / "final.pt", d["sha256"], config)
    post, mask = selection(template); ids = template.id.to_numpy(str); out = np.zeros((len(ids), 10))
    cache = OUT / f"inference_s{seed}"; cache.mkdir(exist_ok=True)
    for kind, idx in (("ordinary", np.flatnonzero(~mask)), ("selective", np.flatnonzero(mask))):
        for j in range(0, len(idx), 32):
            C.guard(OUT); ii = idx[j:j + 32]; f = cache / f"{kind}_{j:05}.npz"
            if f.exists():
                with np.load(f, allow_pickle=False) as a:
                    C.check(np.array_equal(a["id"], ids[ii]), "cache ids"); v = a["p"]
            else:
                raw = W.read_images(ids[ii], ROOT / "data/test")
                if kind == "ordinary":
                    v = W.predict(net, raw, ids[ii], "clean_d4", "xpu", extract)
                else:
                    v = R.outputs(R.bank(net, raw, extract), post[ii], "RGB")["soft_conf_tta"]
                with C.atomic_file(f, "wb") as h: np.savez_compressed(h, id=ids[ii], p=v)
            C.check(v.shape == (len(ii), 10) and np.isfinite(v).all() and np.allclose(v.sum(1), 1, atol=1e-5), "bad probs")
            out[ii] = v
            if j % 640 == 0: status(stage=f"infer_{kind}", seed=seed, processed=j + len(ii), total=len(idx))
    pd.DataFrame(out, columns=C.PC).assign(id=ids)[["id", *C.PC]].to_csv(OUT / f"d2_s{seed}_probabilities.csv", index=False)
    status(stage="inferred", seed=seed)


def main():
    cmd, seed = sys.argv[1], int(sys.argv[2])
    torch.set_num_threads(4)
    m, train, template, hp, config = prior.preflight()
    cfg = seed_config(config, seed)
    with C.accelerator():
        extract, _ = C.historical(); install_logpolar(extract)
        if cmd == "fit":
            fit(train, cfg, extract, seed)
        elif cmd == "infer":
            infer(template, cfg, extract, seed)


if __name__ == "__main__":
    main()
