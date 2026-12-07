"""One qualification or fit process, with restartable training and evaluation."""
import argparse
import math
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from core import (ARCHIVE_SHA, BATCH, CONDITIONS, EPOCHS, MANIFEST_SHA, PROTOCOL_SHA, ROOT, RUN, SEED,
                  SOURCE, WEIGHTS, atomic, atomic_file, check, development, guard,
                  historical, immutable, read, sha, validate_lock, verify, write)
from model import Foundation


def save(path, value):
    with atomic_file(path, "wb") as handle:
        torch.save(value, handle)


def read_images(ids, directory):
    result = []
    for id_ in ids:
        with Image.open(directory / f"{id_}.png") as image:
            pixels = np.asarray(image.convert("RGB"))
        check(pixels.shape == (256, 256, 3), f"invalid image shape: {id_}")
        result.append(pixels)
    return np.stack(result)


def resize(pixels, extract):
    return np.stack([extract.FG.crop_resize(image, None) for image in pixels])


def input_batch(pixels, views, info, device, extract):
    x = torch.from_numpy(pixels).permute(0, 3, 1, 2).float().div_(255)
    x = (x - torch.tensor(info["mean"])[None, :, None, None]) / torch.tensor(info["std"])[None, :, None, None]
    result = torch.empty_like(x)
    for view in np.unique(views):
        indices = np.flatnonzero(views == view)
        result[indices] = extract.d4(x[indices], int(view))
    return result.contiguous().to(device)


def corrupt(pixels, ids, condition, extract):
    if condition in ("clean_d4", "identity"):
        return pixels
    if condition.startswith("center_"):
        return pixels
    return np.stack([extract.T.apply(im, extract.spec(id_, condition))
                     for im, id_ in zip(pixels, ids, strict=True)])


def probabilities(destination, part, p):
    from core import PC
    check(p.shape == (len(part), 10) and np.isfinite(p).all() and (p >= 0).all()
          and np.allclose(p.sum(1), 1, atol=1e-5), "invalid prediction probabilities")
    frame = part.copy()
    frame[PC] = p
    atomic(destination, frame.to_csv(index=False))


def predict(net, raw, ids, condition, device, extract):
    pixels = resize(corrupt(raw, ids, condition, extract), extract)
    views = 8 if condition == "clean_d4" or condition.startswith("center_") else 4
    probs = []
    with torch.inference_mode():
        for start in range(0, len(ids), BATCH):
            batch = pixels[start:start+BATCH]
            outputs = [net(input_batch(batch, np.full(len(batch), view), net.info, device, extract))
                       .softmax(-1) for view in range(views)]
            probs.append(torch.stack(outputs).mean(0).cpu().numpy())
    return np.concatenate(probs)


def state_names(net, epochs=EPOCHS):
    """Persist every tensor that may change and all buffers."""
    names = set(dict(net.named_buffers()))
    for epoch in (0, 4, 8):
        if epoch < epochs:
            net.configure(epoch)
            names.update(name for name, p in net.named_parameters() if p.requires_grad)
    net.configure(0)
    return names


def model_state(net, names):
    return {name: tensor.detach().cpu().clone() for name, tensor in net.state_dict().items() if name in names}


def restore(net, state, names):
    check(set(state) == names, "checkpoint model keys changed")
    net.load_state_dict(state, strict=False)


def finite_step(net, x, y, optimizer, audit=False):
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(net(x), y)
    check(torch.isfinite(loss).item(), "nonfinite loss")
    loss.backward()
    if audit:
        gradients = [p.grad for p in net.parameters() if p.requires_grad]
        check(gradients and all(g is not None for g in gradients), "missing trainable parameter gradient")
        check(torch.stack([g.detach().float().norm() for g in gradients]).isfinite().all().item(),
              "nonfinite gradient norm")
    optimizer.step()
    return loss.item()


def peak(device):
    if device != "xpu":
        return 0
    torch.xpu.synchronize()
    return torch.xpu.max_memory_reserved()


def memory_guard(device):
    used = peak(device)
    if device == "xpu":
        limit = torch.xpu.get_device_properties(0).total_memory
        check(used < .9 * limit, f"XPU reserved memory reached 90% of reported capacity ({used} bytes)")
    return used


def qualification(factory, recipe, config, rows, raw, out, device, extract):
    marker = out / "qualification.json"
    if marker.exists():
        report = read(marker)
        check(report["config"] == config, "qualification configuration changed")
        return report
    torch.manual_seed(SEED)
    net = factory(recipe).to(device)
    names = state_names(net)
    x = input_batch(resize(raw[:BATCH], extract), np.arange(BATCH) % 8, net.info, device, extract)
    y = torch.tensor(rows.label.iloc[:BATCH].to_numpy(), device=device)
    opt = torch.optim.AdamW(net.parameter_groups(), weight_decay=.05)
    start = time.perf_counter()
    checks = []
    for epoch in ([0, 4, 8] if recipe["depth"] == "progressive" else [0]):
        net.configure(epoch)
        net.train()
        active = sum(p.numel() for p in net.parameters() if p.requires_grad)
        loss = finite_step(net, x, y, opt, audit=True)
        checks.append(dict(epoch=epoch, parameters=active, loss=loss, peak_bytes=memory_guard(device)))
    net.eval()
    with torch.inference_mode():
        first = net(x).cpu()
    probe = out / "qualification_replay.pt"
    save(probe, model_state(net, names))
    del net, opt
    torch.manual_seed(SEED)
    net = factory(recipe).to(device)
    restore(net, torch.load(probe, weights_only=True), names)
    net.configure(checks[-1]["epoch"])
    net.eval()
    with torch.inference_mode():
        replay = net(x).cpu()
    check(torch.isfinite(replay).all().item(), "nonfinite qualification replay")
    torch.testing.assert_close(first, replay, rtol=1e-4, atol=1e-5)
    report = dict(config=config, stages=checks, max_replay_error=float((first-replay).abs().max()),
                  replay_sha256=sha(probe), seconds=time.perf_counter()-start)
    write(marker, report)
    return report


def average_weights(average, net, count, policy, names):
    if policy == "ema":
        weight = .01 if count else 1.
    else:
        weight = 1. / (count + 1)
    # Average on the training device; transfer once per epoch with the checkpoint.
    with torch.no_grad():
        for key, parameter in net.named_parameters():
            if key not in names:
                continue
            value = parameter.detach()
            if key in average:
                average[key].lerp_(value, weight)
            else:
                average[key] = value.clone()


def fit(factory, recipe, config, train, val, raw, out, device, extract):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = factory(recipe).to(device)
    names = state_names(net)
    opt = torch.optim.AdamW(net.parameter_groups(), weight_decay=.05)
    steps = math.ceil(len(train) / BATCH)
    total = steps * EPOCHS
    decay = lambda step: ((step + 1) / steps if step < steps else
                          .5 * (1 + math.cos(math.pi * (step - steps) / (total - steps))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, decay)
    pointer = out / "resume.json"
    history, average, count = [], {}, 0
    final = out / "final.pt"
    final_digest = out / "fit_digest.json"
    if not final_digest.exists():
        if pointer.exists():
            current = read(pointer)
            check(isinstance(current["epoch"], int) and 1 <= current["epoch"] <= EPOCHS,
                  "invalid resume checkpoint epoch")
            state_path = out / f"resume_epoch{current['epoch']:02}.pt"
            state = torch.load(verify(state_path, current["sha256"]), weights_only=True)
            history, count = state["history"], state["count"]
            check(state["config"] == config and len(history) == current["epoch"]
                  and history[-1]["updates"] == current["epoch"] * steps
                  and history[-1]["exposure"] == current["epoch"] * len(train), "incompatible resume checkpoint")
            restore(net, state["model"], names)
            opt.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            rng.bit_generator.state = state["numpy"]
            torch.set_rng_state(state["torch"])
            if device == "xpu":
                torch.xpu.set_rng_state(state["xpu"])
            average = {key: value.to(device) for key, value in state["average"].items()}
            del state
        pixels = resize(raw, extract)
        labels = train.label.to_numpy()
        policy = recipe.get("average")
        for epoch in range(len(history), EPOCHS):
            if device == "xpu":
                guard(out)
                torch.xpu.reset_peak_memory_stats()
            start = time.perf_counter()
            net.configure(epoch)
            net.train()
            loss_sum = 0.
            order = rng.permutation(len(train))
            for j in range(0, len(train), BATCH):
                indices = order[j:j+BATCH]
                views = rng.integers(0, 8, len(indices))
                x = input_batch(pixels[indices], views, net.info, device, extract)
                y = torch.tensor(labels[indices], device=device)
                loss_sum += len(indices) * finite_step(net, x, y, opt, audit=(j == 0))
                scheduler.step()
                if policy == "ema":
                    average_weights(average, net, count, policy, names)
                    count += 1
            if policy == "swa" and epoch >= 8:
                average_weights(average, net, count, policy, names)
                count += 1
            history.append(dict(epoch=epoch + 1, loss=loss_sum/len(train), seconds=time.perf_counter()-start,
                                updates=(epoch+1)*steps, exposure=(epoch+1)*len(train),
                                peak_bytes=memory_guard(device)))
            state_path = out / f"resume_epoch{epoch+1:02}.pt"
            save(state_path, dict(config=config, model=model_state(net, names), history=history,
                                  optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                                  average={k: v.cpu() for k, v in average.items()}, count=count,
                                  numpy=rng.bit_generator.state, torch=torch.get_rng_state(),
                                  xpu=torch.xpu.get_rng_state() if device == "xpu" else None))
            write(pointer, {"epoch": epoch+1, "sha256": sha(state_path)})
            for stale in out.glob("resume_epoch*.pt"):
                if stale != state_path:
                    stale.unlink()
            write(out / "history.json", history)
            print("EPOCH", history[-1], flush=True)
        weights = model_state(net, names)
        weights.update({key: value.cpu() for key, value in average.items()})
        save(final, dict(config=config, model=weights, history=history))
        write(final_digest, {"sha256": sha(final)})
    del opt, average
    state = torch.load(verify(final, read(final_digest)["sha256"]), weights_only=True)
    check(state["config"] == config and len(state["history"]) == EPOCHS, "invalid final fold checkpoint")
    restore(net, state["model"], names)
    write(out / "history.json", state["history"])
    net.configure(EPOCHS - 1)
    net.eval()
    raw_val = read_images(val.id, ROOT / "data/train")
    metrics_path = out / "evaluation.json"
    metrics = read(metrics_path) if metrics_path.exists() else {}
    conditions = [*CONDITIONS, *recipe.get("stress", [])]
    for condition in conditions:
        path = out / f"{condition}.csv"
        if condition in metrics:
            verify(path, metrics[condition]["sha256"])
            continue
        if device == "xpu":
            guard(out)
        start = time.perf_counter()
        if hasattr(net, "set_stress"):
            net.set_stress(condition)
        result = predict(net, raw_val, val.id, condition, device, extract)
        probabilities(path, val, result)
        metrics[condition] = dict(seconds=time.perf_counter()-start, sha256=sha(path))
        write(metrics_path, metrics)
    files = ["config.json", "final.pt", "fit_digest.json", "history.json", "evaluation.json", "training_membership.csv",
             "evaluation_membership.csv", *(f"{condition}.csv" for condition in conditions)]
    write(out / "completion.json", dict(config=config, files={name: sha(out / name) for name in files}))
    pointer.unlink(missing_ok=True)
    for stale in out.glob("resume_epoch*.pt"):
        stale.unlink()


def run(kind, recipe, fold, out, device, lock_fd, factory=Foundation):
    validate_lock(lock_fd)
    check(device == "xpu" and torch.xpu.is_available(), "Dell XPU unavailable")
    torch.set_num_threads(4)
    verify(RUN / "PROTOCOL.md", PROTOCOL_SHA)
    guard(RUN)
    m = development()
    out.mkdir(parents=True, exist_ok=True)
    extract, _ = historical()
    train, val = m[m.fold != fold], m[m.fold == fold]
    check(set(train.group).isdisjoint(val.group), "fold safety groups overlap")
    source = read(SOURCE / "hashes.json")
    for name, digest in source.items():
        verify(SOURCE / name, digest)
    config = dict(variant=recipe, fold=fold, protocol=PROTOCOL_SHA, source=source, seed=SEED,
                  batch=BATCH, epochs=EPOCHS, torch=str(torch.__version__), device=torch.xpu.get_device_name(0),
                  train_n=len(train), val_n=len(val), manifest_sha256=MANIFEST_SHA,
                  archive_manifest_sha256=ARCHIVE_SHA, weights_sha256=(
                      None if "scratch" in recipe else WEIGHTS[recipe.get("backbone", "dinov3_cnt")]),
                  dependencies={name: version(name) for name in ("timm", "numpy", "Pillow", "safetensors")})
    immutable(out / "config.json", config)
    if kind == "qualify":
        raw = read_images(train.id.iloc[:BATCH], ROOT / "data/train")
        qualification(factory, recipe, config, train, raw, out, device, extract)
        (out / "qualification_replay.pt").unlink(missing_ok=True)
        return
    qualification_config = {**config, "fold": 4, "train_n": int((m.fold != 4).sum()),
                            "val_n": int((m.fold == 4).sum())}
    check(read(out.parent / "qualify/qualification.json")["config"] == qualification_config,
          "matching qualification is required")
    immutable_csv(out / "training_membership.csv", train)
    immutable_csv(out / "evaluation_membership.csv", val)
    raw = read_images(train.id, ROOT / "data/train") if not (out / "fit_digest.json").exists() else None
    fit(factory, recipe, config, train, val, raw, out, device, extract)


def immutable_csv(path, frame):
    data = frame.to_csv(index=False)
    if path.exists():
        check(path.read_text() == data, f"immutable membership changed: {path}")
    else:
        atomic(path, data)


def main(factory=Foundation):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["qualify", "fit"])
    parser.add_argument("recipe", type=Path)
    parser.add_argument("fold", type=int, choices=[1, 2, 3, 4])
    parser.add_argument("out", type=Path)
    parser.add_argument("--lock-fd", type=int, required=True)
    args = parser.parse_args()
    check(args.out.resolve().is_relative_to(RUN.resolve()), "output must be inside this campaign")
    run(args.kind, read(args.recipe), args.fold, args.out, "xpu", args.lock_fd, factory)


if __name__ == "__main__":
    main()
