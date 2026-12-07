"""Receipt-pinned HP/Dell/X58 OOF registry and fixed probability ensembles."""
from itertools import combinations

import numpy as np
import pandas as pd

from core import (COLS, MANIFEST, MANIFEST_SHA, PC, ROBUST, ROOT, W12, archived, check, hashlist,
                  read, sha, verify)
from robust import verify_fold
from scoring import load, member, metrics, paired

MAIN = ROOT.parent / "AN2DL-Challenge-2026/outputs/runs"
HP = MAIN / "hp/received_wave11_data_centric_20261128"
X58 = MAIN / "x58/received_wave9_resgc4_confirmation_20261128/final"
XSUM = "33ae8ac37a6c490c5edbf1f3b55019c243409622f854c1aef4ba2b418785766f"
HP_SUMS = {
    "00_audit_protocol": "3aef8bff1570f449d4584f353c50a0297bc4bb642c240d53f402265da0f4b477",
    "01_teacher": "dd9dc9095e91330ca8a77119d56ac15555e1c192a717c3d41f0f3241111221a3",
    "02_full_patch_screen": "b4c7d08f22e322f44ed679ccc23e37f26ee9e324e4d4cff5081bba551ea74c91",
    "robust_C1": "76e27587f9621d1de5bf1602a2d6f2b311ad81f58b3a85fa4d14c26a60da67be",
    "screen_B1": "8b133d1d7f0d7e8feee9878883fe870a1230862b7ea8c0952c0e9ddfb977bbc3",
    "screen_C1": "2060da23b022d8cd9c22a5503055caf18d76cf2f243ef20d32fda6cbc0d4bfe5",
    "screen_D1": "80c576527dc8acd043860ab069cb71fe1d8b8855eb5b30e47c0d0e6579604332",
    "screen_D2": "c39b790b088577fed8a61635988b56636631a22cc45b75663166849540ff3576",
}
CONDITIONS = ("clean_d4", *ROBUST, "blur_1.5")


def fit_provenance(train, val, m, fold, x58=False):
    actual = {}
    for path, select in ((train, m.fold != fold), (val, m.fold == fold)):
        frame = pd.read_csv(path)
        if x58:
            original = pd.read_csv(verify(MANIFEST, MANIFEST_SHA)).set_index("id")
            check(frame.id.is_unique and set(frame.id) == set(m[select].id)
                  and np.array_equal(original.loc[frame.id, "historical_group"], frame.group),
                  f"X58 historical groups differ: {path}")
            frame["group"] = frame["safety_guard"]
        check(frame[COLS].sort_values("id").reset_index(drop=True)
              .equals(m.loc[select, COLS].sort_values("id").reset_index(drop=True)),
              f"membership differs: {path}")
        actual[path.name] = dict(path=str(path), sha256=sha(path), rows=len(frame))
    return actual


def x58_load(path, part, historical):
    frame = pd.read_csv(path)
    check(frame.id.is_unique and set(frame.id) == set(part.id)
          and [k for k in frame if k.startswith("p") and k[1:].isdigit()] == PC,
          f"X58 IDs or class order differ: {path}")
    frame = frame.set_index("id").loc[part.id]
    check(np.array_equal(frame.label, part.label) and np.array_equal(frame.fold, part.fold)
          and np.array_equal(frame.safety_guard, part.group)
          and np.array_equal(frame.group, historical.loc[part.id, "historical_group"]),
          f"X58 labels, folds, or safety/historical group differ: {path}")
    p = frame[PC].to_numpy(float)
    check(np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-5),
          f"X58 invalid probabilities: {path}")
    return p / p.sum(1, keepdims=True)


def pinned_file(root, checksums, name):
    path = root / name
    check(path.resolve().is_relative_to(root.resolve()), f"outside receipt: {name}")
    return verify(path, checksums[name])


def received(m):
    models, provenance, audits = {}, {}, {"HP": {}, "X58": {}}
    for tag, pin in HP_SUMS.items():
        try:
            root = HP / tag
            checksums = read(verify(root/"transfer_manifest.json", pin))
            receipt = read(root/"receipt.json")
            check(receipt["verified_files"] == len(checksums), f"HP receipt count differs: {tag}")
            milestone = read(pinned_file(root, checksums, f"milestones/{tag}.json"))
            check(milestone["strict_sha256"] == MANIFEST_SHA and milestone["tag"] == tag
                  and all(checksums.get(k) == v for k, v in milestone["files"].items()),
                  f"HP milestone differs: {tag}")
            for name in checksums:
                pinned_file(root, checksums, name)
            outcomes = {}
            audits["HP"][tag] = dict(files=len(checksums), manifest_sha256=pin,
                                     coverage="milestone only", eligible=outcomes)
            for item in sorted(k for k in checksums if k.startswith("train/")
                               and k.endswith("/evaluation_membership.csv")):
                prefix = item.rsplit("/", 1)[0]
                _, arm, fold_label = prefix.split("/")
                fold = int(fold_label.removeprefix("fold"))
                check(fold in (1, 2, 3, 4), f"HP receipt has unexpected fold: {item}")
                try:
                    def file(name):
                        return pinned_file(root, checksums, f"{prefix}/{name}")
                    cfg = read(file("config.json"))
                    shape = fit_provenance(file("training_membership.csv"), file("evaluation_membership.csv"), m, fold)
                    check(cfg["fold"] == fold and cfg["strict_sha256"] == MANIFEST_SHA,
                          "HP configuration has unexpected fit contract")
                    part = m[m.fold == fold]
                    names = {"clean_d4": "probabilities.csv", **{c: f"{c}.csv" for c in CONDITIONS[1:]}}
                    arrays, hashes = {}, {}
                    for condition, name in names.items():
                        if f"{prefix}/{name}" in checksums:
                            path = file(name)
                            arrays[condition] = {fold: load(path, part)}
                            hashes[condition] = sha(path)
                    key = f"HP11_{tag}_{arm}"
                    models[key] = arrays
                    provenance[key] = dict(folds=[fold], population=shape, probabilities=hashes,
                                           checkpoint_sha256=sha(file("final.pt")), config_sha256=sha(file("config.json")),
                                           transfer_manifest_sha256=pin, status="partial; exploratory on matching IDs")
                    outcomes[arm] = provenance[key]["status"]
                except (OSError, KeyError, ValueError) as exc:
                    outcomes[arm] = f"blocked: {exc}"
        except (OSError, KeyError, ValueError) as exc:
            audits["HP"][tag] = {"blocker": str(exc)}
    try:
        root = X58
        checksums = hashlist(verify(root/"SHA256SUMS", XSUM))
        receipt = read(root/"receipt.json")
        check(receipt["manifest_sha256"] == XSUM and receipt["verified_files"] == len(checksums),
              "X58 receipt mismatch")
        for name in checksums:
            pinned_file(root, checksums, name)
        status = read(pinned_file(root, checksums, "status.json"))
        audits["X58"] = dict(manifest_sha256=XSUM, files=len(checksums), phase=status["phase"],
                             completed_sets=status["completed_sets"], skipped=status["skipped"],
                             qualification_sha256=checksums["qualification/equivariance.json"])
        historic = pd.read_csv(verify(MANIFEST, MANIFEST_SHA)).set_index("id")
        for set_name, stem in (("D", "resgc4_N2"), ("A", "shared_c4_N0")):
            for seed in (42, 44):
                name = f"X58_W9_{set_name}{seed}"
                if f"{set_name}{seed}" not in status["completed_sets"]:
                    audits["X58"][name] = "complete fold set unavailable"
                    continue
                model, details = {}, {}
                for fold in (1, 2, 3, 4):
                    tag = f"{stem}_seed{seed}_fold{fold}"
                    check(tag in status["completed_runs"], f"X58 fold incomplete: {tag}")
                    prefix = f"runs/{tag}"
                    def file(name):
                        return pinned_file(root, checksums, f"{prefix}/{name}")
                    config, md = read(file("config.json")), read(file("metadata.json"))
                    check(config["fold"] == fold and config["seed"] == seed and config["epochs"] == 80
                          and config["reference_recipe"]["class_order"] == list(range(10))
                          and md["config"] == config and md["checkpoint_epoch"] == 80,
                          f"X58 configuration mismatch: {tag}")
                    shape = fit_provenance(file("training_membership.csv"), file("evaluation_membership.csv"), m, fold, True)
                    val = m[m.fold == fold]
                    checkpoint = verify(file("last.pt"), md["checkpoint_sha256"])
                    ordinary = verify(file("ordinary.csv"), md["probabilities_sha256"])
                    model.setdefault("clean_d4", {})[fold] = x58_load(ordinary, val, historic)
                    panel = read(pinned_file(root, checksums, f"metrics/{tag}/benchmark.json"))
                    check(panel["checkpoint_sha256"] == md["checkpoint_sha256"], "X58 robustness checkpoint mismatch")
                    hashes = {"clean_d4": sha(ordinary)}
                    # X58 ordinary is its native C4 architecture's clean policy.
                    for condition in CONDITIONS[1:]:
                        relative = f"metrics/{tag}/{condition}.csv"
                        path = verify(pinned_file(root, checksums, relative), panel["conditions"][condition]["sha256"])
                        model.setdefault(condition, {})[fold] = x58_load(path, val, historic)
                        hashes[condition] = sha(path)
                    details[str(fold)] = dict(population=shape, checkpoint_sha256=sha(checkpoint),
                                              config_sha256=sha(file("config.json")), probabilities=hashes)
                models[name] = model
                provenance[name] = dict(folds=[1, 2, 3, 4], details=details, status="verified complete set",
                                        transfer_manifest_sha256=XSUM, clean_view="native ordinary")
    except (OSError, KeyError, ValueError) as exc:
        audits["X58"]["blocker"] = str(exc)
    return models, provenance, audits


def fixed_mix(values, weights, geometric):
    stack = np.stack(values).astype(float)
    w = np.asarray(weights)
    check(len(w) == len(values) and (w > 0).all() and np.isclose(w.sum(), 1), "invalid fixed weights")
    if geometric:
        log_p = (w[:, None, None] * np.log(np.maximum(stack, 1e-12))).sum(0)
        exp = np.exp(log_p-log_p.max(1, keepdims=True))
        return exp / exp.sum(1, keepdims=True)
    return (w[:, None, None]*stack).sum(0)


def comparison(y, groups, p, q):
    a, b = p.argmax(1), q.argmax(1)
    ca, cb = a == y, b == y
    errors_a, errors_b = (~ca).astype(float), (~cb).astype(float)
    corr = (float(np.corrcoef(errors_a, errors_b)[0, 1])
            if errors_a.std() > 0 and errors_b.std() > 0 else None)
    ma, mb = metrics(y, p), metrics(y, q)
    return dict(left=ma, right=mb, delta=ma["weighted"]-mb["weighted"],
                paired_ci=paired(y, a, b, groups), disagreement=float((a != b).mean()),
                error_correlation=corr, rescues=int((ca & ~cb).sum()), breaks=int((~ca & cb).sum()),
                per_class_rescues=np.bincount(y[ca & ~cb], minlength=10).tolist(),
                per_class_breaks=np.bincount(y[~ca & cb], minlength=10).tolist(),
                oracle_accuracy=float((ca | cb).mean()))


def analyze(m, models, baseline, recipes):
    """Every blend and comparator uses the same overlapping IDs and fold coverage."""
    scores = {}
    for name, components, weights in recipes:
        scores[name] = {}
        common_conditions = set(baseline).intersection(*(models[key].keys() for key in components))
        for condition in sorted(common_conditions):
            folds = sorted(set(baseline[condition]).intersection(*(models[k][condition] for k in components)))
            if not folds:
                continue
            part = pd.concat([m[m.fold == fold] for fold in folds])
            values = [np.concatenate([models[key][condition][f] for f in folds]) for key in components]
            base = np.concatenate([baseline[condition][f] for f in folds])
            y, g = part.label.to_numpy(), part.group.to_numpy()
            key = lambda a, b: f"{components[a]} vs {components[b]}"
            scores[name][condition] = dict(
                folds=folds, n=len(part), components=components, weights=weights,
                status="partial; exploratory" if folds != [1, 2, 3, 4] else "complete",
                arithmetic=comparison(y, g, fixed_mix(values, weights, False), base),
                geometric=comparison(y, g, fixed_mix(values, weights, True), base),
                pairwise={key(a, b): comparison(y, g, values[a], values[b])
                          for a, b in combinations(range(len(values)), 2)},
                oracle_accuracy=float(np.any([v.argmax(1) == y for v in values], axis=0).mean()))
    return scores


def historic_members(m):
    models, registry = {}, {}
    hp5 = ROOT/"outputs/runs/hp/received_wave5_final_20261126"
    hp_receipt = read(hp5/"receipt.json")
    hp_checksums = read(hp5/"transfer_manifest.json")
    check(hp_receipt["verified_files"] == len(hp_checksums), "HP5 receipt count mismatch")
    res = read(archived("audit/x58_checkpoint_membership.json"))
    for name in ("HP6", "ResN2", "D2"):
        details = {}
        for fold in (1, 2, 3, 4):
            if name == "D2":
                prefix = f"runs/D2_fold{fold}"
                inputs = {k: archived(f"{prefix}/{k}") for k in
                          ("training_membership.csv", "evaluation_membership.csv", "final.pt", "config.json")}
                details[str(fold)] = fit_provenance(inputs["training_membership.csv"],
                                                     inputs["evaluation_membership.csv"], m, fold)
                details[str(fold)]["checkpoint_sha256"] = sha(inputs["final.pt"])
            elif name == "HP6":
                prefix = f"train/six_block/fold{fold}"
                inputs = {k: pinned_file(hp5, hp_checksums, f"{prefix}/{k}") for k in
                          ("training_membership.csv", "evaluation_membership.csv", "final.pt", "config.json")}
                details[str(fold)] = fit_provenance(inputs["training_membership.csv"],
                                                     inputs["evaluation_membership.csv"], m, fold)
                details[str(fold)]["checkpoint_sha256"] = sha(inputs["final.pt"])
            else:
                details[str(fold)] = res["checkpoints"][f"resgc4_N2_seed43_fold{fold}"]
        arrays, hashes = {}, {}
        for condition in CONDITIONS:
            key = "" if condition == "clean_d4" else f"__{condition}"
            suffix = "__1234" if name == "D2" else ""
            path = archived(f"oof/{name}{key}{suffix}.csv")
            p = member(name, condition)
            arrays[condition] = {fold: p[m.fold == fold] for fold in (1, 2, 3, 4)}
            hashes[condition] = sha(path)
        models[name] = arrays
        registry[name] = dict(folds=[1, 2, 3, 4], details=details, probabilities=hashes,
                              data_source=str(W12), status="locked Wave 12 reference")
    return models, registry


def run_analysis(m, phases, f_report):
    models, registry, audit = received(m)
    historical, hp = historic_members(m)
    models.update(historical)
    registry.update(hp)
    for directory, records in phases:
        for name, entry in records.items():
            if entry.get("state") != "promoted":
                continue
            arrays = {c: {} for c in CONDITIONS}
            details = {}
            for fold in (1, 2, 3, 4):
                path = directory/"jobs"/name/f"fold{fold}"
                completion = read(path/"completion.json")
                for file, digest in completion["files"].items():
                    verify(path/file, digest)
                shape = fit_provenance(path/"training_membership.csv", path/"evaluation_membership.csv", m, fold)
                details[str(fold)] = {"population": shape, "files": completion["files"]}
                for condition in CONDITIONS:
                    arrays[condition][fold] = load(path/f"{condition}.csv", m[m.fold == fold])
            models[name], registry[name] = arrays, dict(folds=[1, 2, 3, 4], details=details)
    if f_report:
        arrays = {p: {c: {} for c in CONDITIONS} for p in ("hard_d4", "soft_d4")}
        from pathlib import Path
        for fold, record in f_report["source"].items():
            directory = Path(record["path"])
            verify(directory/"completion.json", record["completion_sha256"])
            result, _ = verify_fold(directory, int(fold), m)
            for mode in arrays:
                for condition in CONDITIONS:
                    arrays[mode][condition][int(fold)] = result[condition][mode]
        for mode, values in arrays.items():
            models[f"F_{mode}"] = values
            registry[f"F_{mode}"] = dict(folds=[1, 2, 3, 4], details=f_report["source"])
    baseline = {c: {f: fixed_mix([models[n][c][f] for n in ("HP6", "ResN2", "D2")],
                                 [.5, .25, .25], False) for f in (1, 2, 3, 4)} for c in CONDITIONS}
    names = sorted(set(models)-{"HP6", "ResN2"})
    recipes = [("R_equal", ["HP6", "ResN2", "D2"], [1/3]*3)]
    for name in names:
        recipes.extend([(f"slot_{name}", ["HP6", "ResN2", name], [.5, .25, .25]),
                        (f"half_{name}", ["HP6", name], [.5, .5])])
    recipes.append(("half_ResN2", ["HP6", "ResN2"], [.5, .5]))
    for entry in registry.values():
        entry.update(manifest_sha256=MANIFEST_SHA, class_order=list(range(10)), group_column="safety group")
    return dict(registry=registry, receipt_audit=audit, results=analyze(m, models, baseline, recipes),
                adaptive=dict(status="blocked", reason="no genuine inner predictions and outer refits with group-disjoint fit membership"))
