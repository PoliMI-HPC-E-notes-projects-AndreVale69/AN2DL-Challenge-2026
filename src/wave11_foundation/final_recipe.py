"""Audit exact historical D2 and gate any new final F-hard fit/inference."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from core import (BATCH, COLS, PC, PROTOCOL_SHA, ROOT, RUN, accelerator, atomic, atomic_file, check,
                  guard, hashlist, historical, immutable, read, sha, verify, write)
from robust import features, inverse, permute, portable_fit, posterior_features, restore_d2
from worker import input_batch, read_images, resize

ARCHIVE = RUN.parent / "independent_submission_v3_dinov3_d2_20261128"
ARCHIVE_SHA = "569ea82216134fcd5ba54f28df0d039da2506f42728dc7d3ce9e0432505f90b5"
D2 = "c69b5497a32338962008d1d67c4a849124589c2e7f3dab8d2a647124f5dc3b39"
TRAIN = "dd19cf10197e9d7600c27748cfa5eb024f59ad69145597526c3a27f35856d797"
FAMILY = "dbf6b01957d4bac1b980cd27189fbbc1058307ed554e6b16a5f598703bc03db1"
TEMPLATE = "417de953194f8497793abf5952baac3ed0ac832570979b41af6a3a026a65a73d"
DEST = RUN / "final_recipe_F_hard"
SCOPES = ["fit_F_order_classifier_2979", "infer_F_hard_D2_test_and_write_candidate"]


def inspect():
    from core import SOURCE, WEIGHTS
    import hashlib
    import json
    verify(RUN/"PROTOCOL.md", PROTOCOL_SHA)
    sums = hashlist(verify(ARCHIVE/"SHA256SUMS", ARCHIVE_SHA))
    for name in ("final.pt", "config.json", "training_complete.json", "final_train.csv",
                 "final_membership_with_families.csv"):
        verify(ARCHIVE/name, sums[name])
    cfg = read(ARCHIVE/"config.json")
    record = read(ARCHIVE/"training_complete.json")
    verified = dict(seed=42, batch=32, epochs=12, membership_sha256=TRAIN, family_sha256=FAMILY,
                    stage2_lr=2e-5, stage3_lr=5e-5, head_lr=.001, weight_decay=.05, no_validation=True)
    check(all(cfg[k] == v for k, v in verified.items()) and cfg["weights"]["weights_sha256"] == WEIGHTS["dinov3_cnt"]
          and sums["final.pt"] == D2 and record["checkpoint_sha256"] == D2
          and record["config_sha256"] == sums["config.json"]
          and record["exposure"] == 2979*12 and record["updates"] == 1128,
          "exact final D2 replay contract")
    m = pd.read_csv(verify(ARCHIVE/"final_train.csv", TRAIN))
    f = pd.read_csv(verify(ARCHIVE/"final_membership_with_families.csv", FAMILY))
    labels = pd.read_csv(ROOT/"data/train.csv").set_index("id")
    check(len(m) == 2979 and m.id.is_unique and m.id.str.fullmatch(r"train_\d{5}").all()
          and f[COLS].equals(m[COLS]) and np.array_equal(labels.loc[m.id, "label"], m.label)
          and f.groupby("acquisition_family").label.nunique().max() == 1,
          "approved final training population mismatch")
    template = pd.read_csv(verify(ROOT/"data/sample_submission.csv", TEMPLATE))
    check(len(template) == 14736 and template.id.is_unique
          and list(template) == ["id", "label"] and template.id.str.fullmatch(r"test_\d{5}").all(),
          "template ID/header contract")
    torch.set_num_threads(4)
    # Strict CPU freeze hash and tensor replay without reading any image.
    restore_d2(ARCHIVE/"final.pt", D2, cfg, "cpu")
    recipe = dict(protocol_sha256=PROTOCOL_SHA, d2_checkpoint_sha256=D2, d2_config_sha256=sums["config.json"],
                  train_sha256=TRAIN, family_sha256=FAMILY, template_sha256=TEMPLATE,
                  scope=SCOPES, threshold=.8, modes=["hard_d4"], seed=42, batch=BATCH,
                  portable="StandardScaler and six-order logistic coefficients", no_upload=True,
                  source={name: sha(SOURCE/name) for name in ("core.py", "worker.py", "model.py",
                                                              "robust.py", "final_recipe.py")})
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return (recipe, digest, m, template, cfg)


def authorized(path, digest, recipe_sha):
    check(path is not None and digest is not None, "separate explicit exact-recipe authorization is required")
    auth = read(verify(path, digest))
    check(auth.get("status") == "USER_AUTHORIZED" and auth.get("recipe_sha256") == recipe_sha
          and auth.get("scopes") == SCOPES and auth.get("no_upload") is True,
          "authorization does not match this final recipe")
    return digest


def execute(recipe, recipe_sha, membership, template, cfg, auth):
    from core import ORDERS
    check(torch.xpu.is_available(), "Dell XPU required for final inference")
    guard(RUN)
    immutable(DEST/"contract.json", dict(recipe=recipe, recipe_sha256=recipe_sha, authorization_sha256=auth))
    portable = DEST/"portable.json"
    if not portable.exists():
        def images():
            for start in range(0, len(membership), BATCH):
                yield from read_images(membership.id.iloc[start:start+BATCH], ROOT/"data/train")
        write(portable, portable_fit(images()) | {"recipe_sha256": recipe_sha})
    model = read(portable)
    check(model["recipe_sha256"] == recipe_sha and model["replay_max_abs"] < 1e-10,
          "portable final model contract")
    immutable(DEST/"portable_digest.json", {"sha256": sha(portable)})
    net = restore_d2(ARCHIVE/"final.pt", D2, cfg, "xpu")
    extract, _ = historical()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(template), BATCH):
            guard(RUN)
            ids = template.id.iloc[start:start+BATCH].to_numpy(str)
            path = DEST/"batches"/f"{start:05}.npz"
            meta = path.with_suffix(".json")
            if not meta.exists():
                raw = read_images(ids, ROOT/"data/test")
                post = posterior_features(np.stack([features(a) for a in raw]), model)
                order = np.where(post.max(1) >= .8, post.argmax(1), 0)
                pixels = resize(np.stack([permute(im, inverse(ORDERS[j]))
                                          for im, j in zip(raw, order, strict=True)]), extract)
                p = torch.stack([net(input_batch(pixels, np.full(len(ids), v), net.info, "xpu", extract))
                                 .softmax(-1) for v in range(8)]).mean(0).cpu().numpy()
                with atomic_file(path, "wb") as handle:
                    np.savez(handle, ids=ids, probabilities=p)
                write(meta, {"sha256": sha(path)})
            with np.load(verify(path, read(meta)["sha256"]), allow_pickle=False) as values:
                check(np.array_equal(ids, values["ids"]), "final batch IDs differ")
                p = values["probabilities"]
                check(p.shape == (len(ids), 10) and np.isfinite(p).all() and (p >= 0).all()
                      and np.allclose(p.sum(1), 1, atol=1e-5), "invalid final probabilities")
                parts.append(p)
            write(DEST/"status.json", dict(state="inference", completed=min(start+BATCH, len(template))))
    p = np.concatenate(parts)
    frame = pd.DataFrame(p, columns=PC)
    frame.insert(0, "id", template.id)
    atomic(DEST/"probabilities.csv", frame.to_csv(index=False))
    submission = template.assign(label=p.argmax(1))
    atomic(DEST/"submission.csv", submission.to_csv(index=False))
    write(DEST/"status.json", dict(state="complete", recipe_sha256=recipe_sha, uploaded=False,
                                   probabilities_sha256=sha(DEST/"probabilities.csv"),
                                   submission_sha256=sha(DEST/"submission.csv")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--authorization-sha256")
    args = parser.parse_args()
    recipe, digest, m, template, cfg = inspect()
    print("final D2 checkpoint and recipe verified on CPU; recipe SHA256", digest, flush=True)
    if args.run:
        auth = authorized(args.authorization, args.authorization_sha256, digest)
        with accelerator():
            execute(recipe, digest, m, template, cfg, auth)


if __name__ == "__main__":
    main()
