"""ID-aligned fixed-slot metrics and paired safety-group uncertainty."""
from functools import lru_cache

import numpy as np
import pandas as pd

from core import COLS, PC, ROBUST, archived, check

THRESHOLDS = {"ensemble": .003, "standalone": .010, "robustness": .015, "morphology": .10}


def load(path, part, group="group"):
    frame = pd.read_csv(path)
    check([name for name in frame if name.startswith("p") and name[1:].isdigit()] == PC,
          f"class order mismatch: {path}")
    if group != "group":
        frame = frame.rename(columns={group: "group"})
    check(frame.id.is_unique and set(frame.id) == set(part.id), f"ID set mismatch: {path}")
    frame = frame.set_index("id").loc[part.id].reset_index()
    check(all(np.array_equal(frame[k], part[k]) for k in COLS), f"label/fold/group mismatch: {path}")
    p = frame[PC].to_numpy(float)
    check(np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-5),
          f"invalid probabilities: {path}")
    return p / p.sum(1, keepdims=True)


@lru_cache(maxsize=1)
def archive_frames():
    from core import development
    return development()


@lru_cache(maxsize=32)
def member(name, condition):
    key = "" if condition == "clean_d4" else f"__{condition}"
    suffix = "__1234" if name == "D2" else ""
    return load(archived(f"oof/{name}{key}{suffix}.csv"), archive_frames())


def confusion(y, q):
    return np.bincount(10*y+q, minlength=100).reshape(10, 10)


def f1(cm):
    ranking = np.diagonal(cm, axis1=-2, axis2=-1)
    actual, predicted = cm.sum(-1), cm.sum(-2)
    per = 2 * ranking / np.maximum(actual + predicted, 1)
    return (per * actual).sum(-1) / actual.sum(-1), per


def metrics(y, p):
    q = p.argmax(1)
    cm = confusion(y, q)
    weighted, per = f1(cm)
    confidence = p.max(1)
    bins = np.minimum((confidence * 15).astype(int), 14)
    return dict(weighted=float(weighted), macro=float(per.mean()), per_class=per.tolist(),
                confusion=cm.tolist(), targets=int(cm[0, 7]+cm[7, 0]+cm[6, 7]+cm[7, 6]),
                nll=float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean()),
                brier=float(np.square(p-np.eye(10)[y]).sum(1).mean()),
                ece=float(np.abs(np.bincount(bins, weights=(q == y)-confidence, minlength=15)).sum()/len(y)))


def paired(y, a, b, groups, reps=2000):
    """Use the same safety-group draws across both models and all conditions."""
    _, inverse = np.unique(groups, return_inverse=True)
    n = int(inverse.max()) + 1
    rng = np.random.default_rng(20261128)
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    check(a.shape == b.shape and a.shape[1] == len(y), "paired bootstrap shape mismatch")
    offsets = 100*np.arange(len(a))[:, None]
    counts_a = (offsets+10*y+a).ravel()
    counts_b = (offsets+10*y+b).ravel()
    values = []
    for _ in range(reps):
        w = np.tile(np.bincount(rng.integers(n, size=n), minlength=n)[inverse], len(a))
        ca = np.bincount(counts_a, weights=w, minlength=100*len(a)).reshape(-1, 10, 10)
        cb = np.bincount(counts_b, weights=w, minlength=100*len(a)).reshape(-1, 10, 10)
        values.append((f1(ca)[0] - f1(cb)[0]).mean())
    return np.quantile(values, [.025, .975]).tolist()


def fold_predictions(paths, m, condition):
    return np.concatenate([load(paths[fold] / f"{condition}.csv", m[m.fold == fold])
                           for fold in sorted(paths)])


def assess(paths, manifest, control_paths=None, fold_subset=None, intervals=False):
    if fold_subset is not None:
        paths = {fold: paths[fold] for fold in fold_subset}
    part = pd.concat([manifest[manifest.fold == fold] for fold in sorted(paths)])
    y = part.label.to_numpy()
    archive_index = archive_frames().set_index("id").index.get_indexer(part.id)
    check((archive_index >= 0).all(), "candidate population is not in the frozen reference")
    results, robustness_labels = {}, []
    for condition in ("clean_d4", *ROBUST):
        p = fold_predictions(paths, part, condition)
        d2 = member("D2", condition)[archive_index]
        fixed = .5*member("HP6", condition)[archive_index] + .25*member("ResN2", condition)[archive_index]
        control = fold_predictions({f: control_paths[f] for f in paths}, part, condition) if control_paths else d2
        arrays = {"candidate": p, "control": control, "ensemble": fixed+.25*p, "reference": fixed+.25*d2}
        result = {key: metrics(y, value) for key, value in arrays.items()}
        if intervals:
            if condition in ROBUST:
                robustness_labels.append((p.argmax(1), control.argmax(1)))
            for a, b in (("candidate", "control"), ("ensemble", "reference")):
                pa, pb = arrays[a].argmax(1), arrays[b].argmax(1)
                result[f"{a}_paired_ci"] = paired(y, pa, pb, part.group)
                result[f"{a}_rescues"] = int(((pa == y) & (pb != y)).sum())
                result[f"{a}_breaks"] = int(((pb == y) & (pa != y)).sum())
                result[f"{a}_disagreement"] = float((pa != pb).mean())
        results[condition] = result
    clean = results["clean_d4"]
    delta = lambda entry, a, b: entry[a]["weighted"] - entry[b]["weighted"]
    ensemble = delta(clean, "ensemble", "reference")
    stand = delta(clean, "candidate", "control")
    robust = float(np.mean([delta(results[key], "candidate", "control") for key in ROBUST]))
    before, after = clean["reference"]["targets"], clean["ensemble"]["targets"]
    targeted = (before-after)/before if before else 0.
    macro = clean["ensemble"]["macro"] - clean["reference"]["macro"]
    effects = dict(ensemble=ensemble, standalone=stand, robustness=robust, morphology=targeted)
    safety = dict(ensemble=True, standalone=True, robustness=stand >= -.005,
                  morphology=ensemble >= -.002 and macro >= -.005)
    interval = None
    if intervals:
        candidates, controls = zip(*robustness_labels, strict=True)
        interval = paired(y, candidates, controls, part.group)
    return dict(effects=effects, safety=safety, folds=sorted(paths), metrics=results,
                robustness_paired_ci=interval,
                passed=[key for key, threshold in THRESHOLDS.items()
                        if safety[key] and effects[key] >= threshold])


def confirm(screen, pool, independent):
    return [key for key in screen["passed"] if key in pool["passed"]
            and independent["safety"][key] and independent["effects"][key] > 0.]
