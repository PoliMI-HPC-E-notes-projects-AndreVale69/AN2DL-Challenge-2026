"""Test Wave 10 D4 indexing, Haar energy, optimization and a matched CNN."""
import importlib.util
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from core import ROOT, SEED, W10, check, read, sha, verify
from worker import read_images

W10_MODELS = W10 / "continuation/source/009f1c2b5151db0f/models.py"
HASH = "6082bae8de8c5bfc6dea8e372b5c563b34a5638cb548c16b9641d661080417d9"
B2 = W10 / "continuation/runs/B2/qualify/qualification.json"
B2_HASH = "2b995c1031d75687f10dfc56bd6f95aa1ffbeb9d09f8b4056c93cfbaf3c8d8af"
HISTORY_PINS = {
    "C": "3873dbe55cadeaf7c3472ac6458cc7f293413df77df919afa1c421a0f0f8750e",
    "B": "ca9b7e16bf8acd906b4208d9dbb12e3efa2efcc2c4fc0c355028dac32c4cbdd2",
}


def old_models():
    spec = importlib.util.spec_from_file_location("archived_wave10_models", verify(W10_MODELS, HASH))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def count(net):
    return sum(p.numel() for p in net.parameters())


def ordinary(width):
    layers = []
    for i, (src, dst) in enumerate(zip((3, width, width), (width, width, width))):
        if i:
            layers.append(nn.AvgPool2d(2))
        layers.extend([nn.Conv2d(src, dst, 3, padding=1, bias=False), nn.GELU()])
    return nn.Sequential(nn.AvgPool2d(4), *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(width, 10))


def matched(target):
    return min(range(4, 129), key=lambda w: abs((10*w+10+9*(3*w+2*w*w))-target))


class NormalizeD4(nn.Module):
    """Normalize jointly across orientation and space, which commute with D4."""
    def __init__(self, original, source):
        super().__init__()
        self.original, self.source = original, source
        self.norms = nn.ModuleList(nn.GroupNorm(4, n) for n in (8, 12, 16))

    def features(self, x):
        model, pool = self.original, self.source.group_pool
        a = F.gelu(self.norms[0](model.lift(F.avg_pool2d(x, 4))))
        b = F.gelu(self.norms[1](model.group(pool(a))))
        c = F.gelu(self.norms[2](model.deep(pool(b))))
        return a, b, c

    def forward(self, x):
        return self.original.head(self.features(x)[-1].mean((2, 3, 4)))


def equivariance(model, x, source):
    with torch.inference_mode():
        base, logits = model.features(x), model(x)
        layers, invariance = [], []
        for g in range(8):
            transformed = source.action(x, g)
            for actual, reference in zip(model.features(transformed), base, strict=True):
                expected = source.group_action(reference, g)
                layers.append(float((actual-expected).norm()/expected.norm().clamp_min(1e-9)))
            invariance.append(float((model(transformed)-logits).abs().max()))
    return dict(feature_relative=max(layers), logit_abs=max(invariance))


def group_index_probe(source):
    x = torch.arange(49).reshape(1, 1, 7, 7)
    tests = 0
    for a in range(8):
        for b in range(8):
            c = source.product(a, b)
            check(torch.equal(source.action(source.action(x, b), a), source.action(x, c)),
                  f"D4 indexing fails for {a} × {b}")
            check(set(source.relative_orientations(a, 4)) == set(range(8)), "D4 orientation mapping")
            tests += 1
    return tests


def fit_tiny(net, x, y, steps):
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.0001)
    trace = []
    norms = {}
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = net(x)
        loss = F.cross_entropy(pred, y)
        check(torch.isfinite(loss).item(), "nonfinite diagnostic loss")
        loss.backward()
        if step in (0, steps-1):
            norms[str(step)] = {}
            for name, p in net.named_parameters():
                check(p.grad is not None and p.grad.isfinite().all().item(), f"invalid gradient {name}")
                norms[str(step)][name] = {"gradient_l2": float(p.grad.detach().norm()),
                                          "weight_l2": float(p.detach().norm())}
        opt.step()
        if step == 0 or (step + 1) % 20 == 0:
            trace.append(dict(step=step+1, loss=float(loss.detach()),
                              accuracy=float((pred.argmax(1) == y).float().mean())))
    with torch.no_grad():
        pred = net(x)
    return dict(parameters=count(net), final_accuracy=float((pred.argmax(1) == y).float().mean()),
                final_loss=float(F.cross_entropy(pred, y)), trace=trace, norms=norms,
                optimizer={"name": "AdamW", "lr": .002, "weight_decay": .0001, "updates": steps},
                optimizer_steps_consistent=all(int(v["step"]) == steps for v in opt.state.values()))


def previous_failure():
    out = {}
    for arm, digest in HISTORY_PINS.items():
        directory = W10/"continuation/runs"/arm/"4"
        record = read(verify(directory/"completion.json", digest))
        metrics = read(verify(directory/"metrics.json", record["files"]["metrics.json"]))
        history = read(verify(directory/"history.json", record["files"]["history.json"]))
        out[arm] = dict(weighted_f1=metrics["clean_d4"]["weighted_f1"], epochs=len(history),
                        first_epoch=history[0], last_epoch=history[-1], completion_sha256=digest)
    return out


def diagnostic(m, device, steps=160):
    source = old_models()
    ids = m[m.fold == 1].groupby("label", group_keys=False).head(2)
    check(set(ids.label) == set(range(10)), "diagnostic needs all ten classes")
    pixels = read_images(ids.id, ROOT/"data/train")
    x = torch.from_numpy(pixels).permute(0, 3, 1, 2).float().div_(255).to(device)
    x = F.interpolate(x, (128, 128), mode="bilinear", align_corners=False)
    y = torch.tensor(ids.label.to_numpy(), device=device)
    results = defaultdict(dict)
    for seed in (SEED, SEED+1):
        torch.manual_seed(seed)
        d4 = source.GroupClassifier()
        h = source.HaarClassifier()
        width = matched(count(d4))
        ct = ordinary(width)
        haar_cnn = ordinary(matched(count(h)))
        torch.manual_seed(seed)
        gn = NormalizeD4(source.GroupClassifier(), source)
        check(all(torch.equal(a, b) for a, b in zip(d4.parameters(), gn.original.parameters())),
              "normalization comparison requires identical starting convolution weights")
        h_noise = source.HaarClassifier(noise=True)
        h_noise.load_state_dict(h.state_dict())
        networks = {"D4": d4, "D4_groupnorm": gn, "D4_CNN": ct, "Haar": h,
                    "Haar_noise": h_noise, "Haar_CNN": haar_cnn}
        if read(verify(B2, B2_HASH))["selected"]["status"] == "passed":
            networks["B2"] = source.HaarClassifier(levels=2)
        for key, net in networks.items():
            net = net.to(device)
            outcome = fit_tiny(net, x, y, steps)
            outcome["feature_rms"] = ([
                float(z.detach().square().mean().sqrt())
                for z in net.features(x[:2])] if key.startswith("D4") and key != "D4_CNN" else None)
            if key in {"D4", "D4_groupnorm"}:
                outcome["equivariance"] = equivariance(net, x[:2], source)
            results[key][str(seed)] = outcome
    x64 = x.cpu().double()
    x_energy = x64.square().sum()
    haar_energy = sum(v.square().sum() for v in source.haar(x64))
    causes, haar_causes = {}, {}
    for seed in (str(SEED), str(SEED+1)):
        original, fixed, cnn = (results[key][seed] for key in ("D4", "D4_groupnorm", "D4_CNN"))
        causes[seed] = (fixed["final_accuracy"] >= .9 and cnn["final_accuracy"] >= .9
                        and fixed["final_accuracy"] >= original["final_accuracy"] + .3
                        and fixed["equivariance"]["feature_relative"] <= 2e-5
                        and fixed["equivariance"]["logit_abs"] <= 2e-5)
        haar, normalized, control = (results[key][seed] for key in ("Haar", "Haar_noise", "Haar_CNN"))
        haar_causes[seed] = normalized["final_accuracy"] >= .9 and control["final_accuracy"] >= .9 and (
            normalized["final_accuracy"] >= haar["final_accuracy"] + .3)
    return dict(rows=ids.id.tolist(), labels=ids.label.tolist(), indexing_pairs=group_index_probe(source),
                haar_relative_energy_error=float((x_energy-haar_energy).abs()/x_energy), models=dict(results),
                source_sha256=sha(W10_MODELS), normalization_intervention_passed=all(causes.values()),
                evidence_by_seed=causes, haar_normalization_intervention_passed=all(haar_causes.values()),
                haar_evidence_by_seed=haar_causes, previous=previous_failure(),
                b2_historical_qualification_sha256=sha(B2))


class Scratch(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        source = old_models()
        model = source.GroupClassifier()
        architecture = recipe["scratch"]
        if architecture == "D4_groupnorm":
            self.net = NormalizeD4(model, source)
        elif architecture == "Haar_noise":
            self.net = source.HaarClassifier(noise=True)
        elif architecture == "Haar_CNN":
            self.net = ordinary(matched(count(source.HaarClassifier())))
        else:
            self.net = ordinary(matched(count(model)))
        self.info = {"mean": [0., 0., 0.], "std": [1., 1., 1.]}

    def configure(self, epoch):
        pass

    def parameter_groups(self):
        return [dict(params=list(self.parameters()), lr=.002, weight_decay=.0001)]

    def forward(self, x):
        return self.net(F.interpolate(x, (128, 128), mode="bilinear", align_corners=False))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from core import RUN, development, guard, validate_lock, write
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lock-fd", type=int, required=True)
    args = parser.parse_args()
    validate_lock(args.lock_fd)
    check(args.output.resolve().is_relative_to(RUN.resolve()), "diagnostic output outside campaign")
    check(torch.xpu.is_available(), "Dell XPU required")
    guard(RUN)
    torch.set_num_threads(4)
    write(args.output, diagnostic(development(), "xpu"))
