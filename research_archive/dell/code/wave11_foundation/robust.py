"""Portable six-order inference, bootstrap verification, and development fallback."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from core import (BATCH, COLS, CONFIRM, MANIFEST_SHA, ORDERS, PC, PROTOCOL_SHA, ROBUST, ROOT,
                  RUN, SCREEN, archived, atomic, check, development, guard, historical, immutable,
                  read, sha, validate_lock, verify, write)
from model import Foundation
from scoring import metrics, paired
from worker import corrupt, input_batch, read_images, resize

MODES = ("original_identity", "original_d4", "hard_identity", "hard_d4", "soft_identity",
         "soft_d4", "hard_conf_tta", "soft_conf_tta")
PANEL = ("clean_d4", *ROBUST, "blur_1.5", "grayscale")
BOOT = RUN / "bootstrap_F"
FALLBACK = RUN / "fallback_F"


def permute(pixels, order):
    return pixels[..., ["RGB".index(c) for c in order]]


def inverse(order):
    return "".join("RGB"[order.index(c)] for c in "RGB")


def compose(left, right):
    return "".join(left["RGB".index(c)] for c in right)


def softmax(logits):
    z = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def features(img):
    """Wave 10 channel quantiles, edge texture, and cross-channel covariance."""
    a = img[::4, ::4].astype(np.float32) / 255.
    edge = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3),
                           a[8:-8, :8].reshape(-1, 3), a[8:-8, -8:].reshape(-1, 3)])
    centre = a[16:48, 16:48].reshape(-1, 3)
    dx = (a[:, 1:] - a[:, :-1]).reshape(-1, 3)
    covariance = np.cov(dx.T)
    return np.concatenate([np.quantile(edge, [.1, .5, .9], axis=0).ravel(),
                           np.quantile(centre, [.1, .5, .9, .99], axis=0).ravel(),
                           dx.std(0), covariance[np.triu_indices(3, 1)]])


def portable_fit(images):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    x = np.stack([features(permute(image, order)) for image in images for order in ORDERS])
    y = np.tile(np.arange(6), len(x)//6)
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=1., max_iter=500, random_state=42).fit(scaler.transform(x), y)
    data = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), coef=lr.coef_.tolist(),
                intercept=lr.intercept_.tolist(), classes=lr.classes_.tolist(), orders=list(ORDERS), threshold=.8)
    error = np.max(np.abs(posterior_features(x, data) - lr.predict_proba(scaler.transform(x))))
    check(error < 1e-10, "portable logistic replay mismatch")
    return data | {"replay_max_abs": float(error)}


def posterior_features(x, data):
    check(data["orders"] == list(ORDERS) and data["classes"] == list(range(6)) and data["threshold"] == .8
          and np.all(np.asarray(data["scale"]) > 0), "invalid RGB posterior contract")
    logits = ((x-data["mean"])/data["scale"])@np.asarray(data["coef"]).T + data["intercept"]
    check(np.isfinite(logits).all(), "invalid RGB posterior")
    return softmax(logits)


def outputs(bank, post, order):
    original = bank[:, ORDERS.index(order)]
    corrected = bank[:, [ORDERS.index(compose(order, inverse(candidate))) for candidate in ORDERS]]
    selected = np.where(post.max(1) >= .8, post.argmax(1), 0)
    hard = corrected[np.arange(len(post)), selected]
    soft = np.einsum("bo,bovc->bvc", post, corrected)

    def weighted(x):
        w = .5 + .5*x.max(-1)
        return (w[..., None]*x).sum(1)/w.sum(1)[:, None]

    return dict(original_identity=original[:, 0], original_d4=original.mean(1),
                hard_identity=hard[:, 0], hard_d4=hard.mean(1), soft_identity=soft[:, 0],
                soft_d4=soft.mean(1), hard_conf_tta=weighted(hard), soft_conf_tta=weighted(soft))


def restore_d2(path, digest, expected_config, device):
    verify(path, digest)
    ck = torch.load(path, weights_only=True, map_location="cpu")
    check(ck["epoch"] == 12 and ck["config"] == expected_config, "D2 checkpoint configuration mismatch")
    net = Foundation({"depth": 2})
    prefix = torch.nn.Sequential(net.stem, net.stages[0], net.stages[1])
    import hashlib
    digest_prefix = hashlib.sha256()
    for name, tensor in prefix.state_dict().items():
        digest_prefix.update(name.encode())
        digest_prefix.update(tensor.cpu().contiguous().numpy().tobytes())
    check(digest_prefix.hexdigest() == expected_config["frozen_prefix_sha256"], "D2 frozen prefix mismatch")
    aliases = {"stage2.": "stages.2.", "tail.stage3.": "stages.3.", "tail.head_norm.": "head_norm.",
               "tail.norm_pre.": "norm_pre.", "tail.mlp.": "head."}
    mapped = {}
    for name, tensor in ck["trainable"].items():
        prefix = next((prefix for prefix in aliases if name.startswith(prefix)), None)
        check(prefix is not None, f"unexpected D2 tensor: {name}")
        mapped[aliases[prefix]+name[len(prefix):]] = tensor
    check(set(mapped) == {k for k, p in net.named_parameters() if p.requires_grad},
          "D2 trainable tensor inventory mismatch")
    net.load_state_dict(mapped, strict=False)
    check(all(torch.equal(net.state_dict()[name], tensor) for name, tensor in mapped.items()),
          "D2 checkpoint tensor replay mismatch")
    return net.to(device).eval()


def same_membership(path, part):
    actual = pd.read_csv(path)[COLS].sort_values("id").reset_index(drop=True)
    expected = part[COLS].sort_values("id").reset_index(drop=True)
    check(actual.equals(expected), f"fit/evaluation population mismatch: {path}")


def read_matrix(path, val, columns):
    data = pd.read_csv(path)
    check(list(data.columns) == ["id", *columns] and data.id.is_unique
          and set(data.id) == set(val.id), f"unexpected probability rows or columns: {path}")
    p = data.set_index("id").loc[val.id, columns].to_numpy(float)
    check(np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-5),
          f"invalid probability matrix: {path}")
    return p / p.sum(1, keepdims=True)


def archive_fold(fold, m):
    base = f"runs/D2_fold{fold}"
    files = {name: archived(f"{base}/{name}") for name in
             ("final.pt", "config.json", "training_membership.csv", "evaluation_membership.csv")}
    same_membership(files["training_membership.csv"], m[m.fold != fold])
    same_membership(files["evaluation_membership.csv"], m[m.fold == fold])
    config = read(files["config.json"])
    check(config["fold"] == fold and config["epochs"] == 12 and config["seed"] == 42, "archived D2 contract")
    return files["final.pt"], config


def verify_fold(directory, fold, m):
    part = m[m.fold == fold]
    checkpoint, _ = archive_fold(fold, m)
    record = read(directory / "completion.json")
    config = read(directory / "config.json")
    check(record["status"] == "complete" and record["base_sha256"] == sha(checkpoint)
          and config["protocol"] == PROTOCOL_SHA and config["strict"] == MANIFEST_SHA
          and config["fold"] == fold and config["orders"] == list(ORDERS)
          and config["conditions"] == list(PANEL) and config["modes"] == list(MODES)
          and config["views"] == 8 and config["batch"] == BATCH, "F bootstrap contract mismatch")
    if directory.parent == BOOT:
        verify(ROOT/"src/wave11_bootstrap/robust_dev.py", config["source"])
        snapshot = RUN.parent/"wave10_autonomous_campaign_20261128/continuation/source/009f1c2b5151db0f"
        check(set(config["snapshot"]) == {"worker.py", "analysis.py", "contracts.py", "models.py"},
              "unexpected F bootstrap source inventory")
        for name, digest in config["snapshot"].items():
            verify(snapshot/name, digest)
    else:
        verify(Path(__file__), config["source"])
    required = {"config.json", "training_membership.csv", "evaluation_membership.csv",
                "permutation_model.json", "metrics.json"}
    required.update(f"{c}__{mode}.csv" for c in PANEL for mode in (*MODES, "posterior"))
    check(required <= record["files"].keys(), "incomplete F bootstrap file registry")
    for name in required:
        verify(directory / name, record["files"][name])
    same_membership(directory / "training_membership.csv", m[m.fold != fold])
    same_membership(directory / "evaluation_membership.csv", part)
    portable = read(directory / "permutation_model.json")
    check(portable["base_sha256"] == record["base_sha256"] and portable["replay_max_abs"] < 1e-10,
          "portable F checkpoint/replay mismatch")
    posterior_features(np.zeros((1, 27)), portable)
    predictions = {cond: {mode: read_matrix(directory / f"{cond}__{mode}.csv", part,
                                           list(ORDERS) if mode == "posterior" else PC)
                          for mode in (*MODES, "posterior")} for cond in PANEL}
    return predictions, record


def evaluate_f():
    m = development()
    fold_results, provenance = [], {}
    for fold in (1, 2, 3, 4):
        dirs = [d/f"fold{fold}" for d in (BOOT, FALLBACK)]
        errors = []
        for directory in dirs:
            try:
                result, record = verify_fold(directory, fold, m)
                provenance[str(fold)] = dict(path=str(directory), seconds=record["seconds"],
                                             completion_sha256=sha(directory/"completion.json"))
                fold_results.append(result)
                break
            except (OSError, ValueError, KeyError) as exc:
                errors.append(str(exc))
        else:
            raise ValueError(f"fold {fold} verified F evidence unavailable: {errors}")
    part = pd.concat([m[m.fold == f] for f in (1, 2, 3, 4)])
    scopes = {"pooled": np.ones(len(part), bool), "screen": part.fold.isin(SCREEN).to_numpy(),
              "confirmation": part.fold.isin(CONFIRM).to_numpy()}
    panels, full_pred = {}, {}
    for condition in PANEL:
        arrays = {mode: np.concatenate([p[condition][mode] for p in fold_results])
                  for mode in (*MODES, "posterior")}
        panels[condition] = {}
        full_pred[condition] = {mode: arrays[mode].argmax(1) for mode in MODES}
        for scope, mask in scopes.items():
            section = part[mask]
            y = section.label.to_numpy()
            p = {mode: value[mask] for mode, value in arrays.items()}
            ambiguous = p["posterior"].max(1) < .8
            comparator = p["original_d4"].argmax(1)
            hard = p["hard_d4"].argmax(1)
            scores = {}
            for mode in MODES:
                value = p[mode]
                scores[mode] = dict(full=metrics(y, value),
                                    ambiguous=metrics(y[ambiguous], value[ambiguous]) if ambiguous.any() else None,
                                    accepted=metrics(y[~ambiguous], value[~ambiguous]) if (~ambiguous).any() else None,
                                    paired_ci_vs_original=paired(y, value.argmax(1), comparator, section.group),
                                    paired_ci_vs_hard=paired(y, value.argmax(1), hard, section.group))
            panels[condition][scope] = dict(n=len(y), ambiguous_n=int(ambiguous.sum()), modes=scores)
    score = lambda c, scope, mode: panels[c][scope]["modes"][mode]["full"]["weighted"]
    deltas = {}
    for mode in MODES:
        deltas[mode] = {}
        for scope in scopes:
            clean = score("clean_d4", scope, mode)
            robust = np.mean([score(c, scope, mode) for c in ROBUST])
            mask = scopes[scope]
            args = (part.label.to_numpy()[mask], [full_pred[c][mode][mask] for c in ROBUST])
            ci_original = paired(*args, [full_pred[c]["original_d4"][mask] for c in ROBUST],
                                 part.group.to_numpy()[mask])
            ci_hard = paired(*args, [full_pred[c]["hard_d4"][mask] for c in ROBUST],
                             part.group.to_numpy()[mask])
            deltas[mode][scope] = dict(robust_paired_ci_vs_original=ci_original,
                                       robust_paired_ci_vs_hard=ci_hard, clean_vs_original=clean-score("clean_d4", scope, "original_d4"),
                                       robust_vs_original=float(robust-np.mean([score(c, scope, "original_d4") for c in ROBUST])),
                                       clean_vs_hard=clean-score("clean_d4", scope, "hard_d4"),
                                       robust_vs_hard=float(robust-np.mean([score(c, scope, "hard_d4") for c in ROBUST])))
    replacements = [mode for mode in ("soft_d4", "hard_conf_tta", "soft_conf_tta")
                    if all(deltas[mode][s]["clean_vs_hard"] >= -.005
                           and deltas[mode][s]["robust_vs_hard"] >= -.002 for s in ("pooled", "confirmation"))]
    hard = deltas["hard_d4"]
    replicated = all(hard[scope]["clean_vs_original"] >= -.005 and hard[scope]["robust_vs_original"] >= .015
                     for scope in ("pooled", "screen", "confirmation"))
    return dict(source=provenance, panel=panels, deltas=deltas, hard_robustness_gate=replicated,
                noninferior_to_hard_d4=replacements,
                latency_scope="measured combined bank runtime by fold; isolated policy latencies unavailable")


def bank(net, pixels, extract):
    result = []
    with torch.inference_mode():
        for order in ORDERS:
            data = resize(permute(pixels, order), extract)
            result.append(np.stack([net(input_batch(data, np.full(len(data), view), net.info, "xpu", extract))
                                    .softmax(-1).cpu().numpy() for view in range(8)], axis=1))
    return np.stack(result, axis=1)


def fallback(fold, lock_fd):
    validate_lock(lock_fd)
    check(torch.xpu.is_available(), "Dell XPU required for F fallback")
    verify(RUN/"PROTOCOL.md", PROTOCOL_SHA)
    torch.set_num_threads(4)
    m = development()
    train, val = m[m.fold != fold], m[m.fold == fold]
    out = FALLBACK / f"fold{fold}"
    checkpoint, cfg = archive_fold(fold, m)
    basehash = sha(checkpoint)
    contract = dict(fold=fold, protocol=PROTOCOL_SHA, strict=MANIFEST_SHA, source=sha(Path(__file__)),
                    orders=list(ORDERS), conditions=list(PANEL), modes=list(MODES), views=8, batch=BATCH)
    immutable(out/"config.json", contract)
    if (out/"completion.json").exists():
        verify_fold(out, fold, m)
        return
    from worker import immutable_csv
    immutable_csv(out/"training_membership.csv", train)
    immutable_csv(out/"evaluation_membership.csv", val)
    train_path = ROOT/"data/train"
    portable_path = out/"permutation_model.json"
    if not portable_path.exists():
        def images():
            for start in range(0, len(train), BATCH):
                yield from read_images(train.id.iloc[start:start+BATCH], train_path)
        write(portable_path, portable_fit(images()) | {"base_sha256": basehash})
    portable = read(portable_path)
    check(portable["base_sha256"] == basehash, "fallback base checkpoint changed")
    net = restore_d2(checkpoint, basehash, cfg, "xpu")
    extract, _ = historical()
    pieces = {f"{c}__{mode}": [] for c in PANEL for mode in (*MODES, "posterior")}
    seconds = 0.
    from core import atomic_file
    for start in range(0, len(val), BATCH):
        guard(RUN)
        ids = val.id.iloc[start:start+BATCH].to_numpy(str)
        path = out/"batches"/f"{start:05}.npz"
        metadata = path.with_suffix(".json")
        if not metadata.exists():
            t0 = time.perf_counter()
            raw = read_images(ids, train_path)
            clean = bank(net, raw, extract)
            arrays = {}
            for condition in PANEL:
                order = condition[5:] if condition.startswith("perm_") else "RGB"
                if condition == "grayscale":
                    observed = np.stack([extract.T.apply(a, [("saturation", 0.)]) for a in raw])
                else:
                    observed = corrupt(raw, ids, condition, extract)
                p = posterior_features(np.stack([features(a) for a in observed]), portable)
                scores = outputs(clean if condition.startswith("perm_") or condition == "clean_d4"
                                 else bank(net, observed, extract), p, order)
                arrays.update({f"{condition}__{k}": v for k, v in (scores | {"posterior": p}).items()})
            with atomic_file(path, "wb") as handle:
                np.savez(handle, ids=ids, seconds=time.perf_counter()-t0, **arrays)
            write(metadata, {"sha256": sha(path)})
        verify(path, read(metadata)["sha256"])
        with np.load(path, allow_pickle=False) as saved:
            check(np.array_equal(saved["ids"], ids), "F fallback resumed different IDs")
            seconds += float(saved["seconds"])
            for k in pieces:
                pieces[k].append(saved[k])
    for k, values in pieces.items():
        columns = list(ORDERS) if k.endswith("__posterior") else PC
        frame = pd.DataFrame(np.concatenate(values), columns=columns)
        frame.insert(0, "id", val.id.to_numpy())
        atomic(out/f"{k}.csv", frame.to_csv(index=False))
    write(out/"metrics.json", {"bank_seconds": seconds})
    write(out/"completion.json", {"status": "complete", "base_sha256": basehash, "seconds": seconds,
                                 "files": {p.name: sha(p) for p in out.iterdir() if p.is_file()
                                           and p.name not in {"completion.json", "worker.log"}}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=int, choices=[1, 2, 3, 4])
    parser.add_argument("--lock-fd", type=int, required=True)
    args = parser.parse_args()
    fallback(args.fold, args.lock_fd)
