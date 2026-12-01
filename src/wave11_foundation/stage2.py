"""Standalone Phase 2 controller. Run from the repository root."""
import argparse
import csv
import io
import signal
import subprocess
import sys

from core import (CONDITIONS, CONFIRM, PROTOCOL_SHA, RUN, SCREEN, SOURCE, accelerator, atomic,
                  check, completed, development, immutable, read, snapshot, verify, write)
from scoring import assess, confirm

PHASE2 = {
    "D2_last3": {"depth": 3},
    "D2_full": {"depth": 4},
    "D2_progressive": {"depth": "progressive"},
    "D2_full_llrd": {"depth": 4, "rates": "llrd"},
    "D2_full_discriminative": {"depth": 4, "rates": "discriminative"},
    "D2_adapters": {"depth": 0, "method": "adapter"},
    "D2_lora": {"depth": 0, "method": "lora"},
    "D2_ema": {"depth": 2, "average": "ema"},
    "D2_swa": {"depth": 2, "average": "swa"},
}
SOURCES = ("core.py", "model.py", "worker.py", "scoring.py", "stage2.py")
STAGE = RUN / "phase2"


def invoke(script, args, log, fd):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        process = subprocess.Popen([sys.executable, "-B", str(script), *map(str, args),
                                    "--lock-fd", str(fd)], pass_fds=(fd,), stdout=handle,
                                   stderr=subprocess.STDOUT)
        try:
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if code in (-signal.SIGINT, -signal.SIGTERM):
        raise KeyboardInterrupt
    if code:
        tail = log.read_text(errors="replace").splitlines()[-5:]
        raise ValueError(f"worker failed ({code}) in {log}: " + " | ".join(tail))


class Stage:
    def __init__(self, directory, sources, recipes, fd, script="worker.py", publish=None, retry=False):
        self.directory, self.fd, self.publish = directory, fd, publish
        self.source_dir = directory / "source"
        self.hashes = snapshot(self.source_dir, sources)
        immutable(directory / "contract.json", dict(protocol=PROTOCOL_SHA, recipes=recipes,
                                                     source=self.hashes, screen=SCREEN, confirm=CONFIRM)
                  | {"screen": list(SCREEN), "confirm": list(CONFIRM)})
        self.manifest = development()
        self.script = self.source_dir / script
        self.registry = directory / "registry.json"
        self.records = read(self.registry) if self.registry.exists() else {}
        self.retry = retry

    def update(self, name, **entry):
        self.records.setdefault(name, {}).update(entry)
        write(self.registry, self.records)
        if self.publish:
            self.publish()
        print(name, entry.get("state", ""), flush=True)

    def job(self, recipe_path, kind, fold, out):
        if kind == "fit" and (out / "completion.json").exists():
            recipe = read(recipe_path)
            expected = ["config.json", "final.pt", "fit_digest.json", "history.json", "evaluation.json",
                        "training_membership.csv", "evaluation_membership.csv",
                        *(f"{c}.csv" for c in (*CONDITIONS, *recipe.get("stress", [])))]
            config = read(out / "config.json")
            check(config["variant"] == recipe and config["source"] == self.hashes and config["fold"] == fold
                  and config["protocol"] == PROTOCOL_SHA, "completed fold configuration mismatch")
            completed(out, config, expected)
        else:
            invoke(self.script, [kind, recipe_path, fold, out], out / "worker.log", self.fd)

    def candidate(self, name, recipe, control_paths=None, gate_control=True, ensure_controls=None):
        old = self.records.get(name, {})
        if old.get("state") == "blocked" and not self.retry:
            return
        branch = self.directory / "jobs" / name
        path = branch / "recipe.json"
        immutable(path, recipe)
        try:
            self.update(name, state="qualifying", recipe=recipe, reason=None)
            self.job(path, "qualify", 4, branch / "qualify")
            qpath = branch / "qualify/qualification.json"
            self.update(name, state="screening", qualification=read(qpath))
            paths = {}
            for fold in SCREEN:
                paths[fold] = branch / f"fold{fold}"
                self.job(path, "fit", fold, paths[fold])
                self.update(name, folds=sorted(paths))
            screen = assess(paths, self.manifest, control_paths)
            if gate_control and not screen["passed"]:
                self.update(name, state="screen_rejected", screen=screen, reason="fold 1/4 gates missed")
                return
            self.update(name, state="confirming", screen=screen)
            if ensure_controls:
                ensure_controls()
            for fold in CONFIRM:
                paths[fold] = branch / f"fold{fold}"
                self.job(path, "fit", fold, paths[fold])
                self.update(name, folds=sorted(paths))
            pool = assess(paths, self.manifest, control_paths, intervals=True)
            independent = assess(paths, self.manifest, control_paths, CONFIRM, intervals=True)
            promoted = confirm(screen, pool, independent) if gate_control else []
            self.update(name, state=("promoted" if promoted else "not_confirmed") if gate_control else "control_complete",
                        pool=pool, independent=independent, promoted=promoted)
        except (OSError, ValueError, KeyError, RuntimeError, AssertionError) as exc:
            self.update(name, state="blocked", reason=str(exc))

    def skip(self, name, reason):
        self.update(name, state="conditional_blocked", reason=reason)


def phase2(fd, retry=False, publish=None):
    stage = Stage(STAGE, SOURCES, PHASE2, fd, publish=publish, retry=retry)
    full = STAGE / "jobs/D2_full"
    full_paths = {fold: full / f"fold{fold}" for fold in (*SCREEN, *CONFIRM)}

    def full_controls():
        for fold in CONFIRM:
            stage.job(full / "recipe.json", "fit", fold, full_paths[fold])
        stage.update("D2_full", matched_control_folds=[1, 2, 3, 4])

    for name, recipe in PHASE2.items():
        if "rates" not in recipe:
            stage.candidate(name, recipe)
        elif not all((full_paths[f] / "completion.json").is_file() for f in SCREEN):
            stage.skip(name, "matched full-depth control did not complete folds 1 and 4")
        else:
            stage.candidate(name, recipe, full_paths, ensure_controls=full_controls)
    # One depth × averaging interaction, chosen by fixed preference among separately promoted parents.
    depths = [name for name in ("D2_last3", "D2_progressive", "D2_full")
              if stage.records[name]["state"] == "promoted"]
    average = [name for name in ("D2_ema", "D2_swa") if stage.records[name]["state"] == "promoted"]
    if depths and average:
        stage.candidate("D2_depth_average", PHASE2[depths[0]] |
                        {"average": PHASE2[average[0]]["average"], "parents": [depths[0], average[0]]},
                        {f: STAGE / "jobs" / depths[0] / f"fold{f}" for f in (*SCREEN, *CONFIRM)})
    else:
        stage.skip("D2_depth_average", "requires independently promoted depth and averaging parents")
    return stage.records


def summary(path, entries):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["candidate", "state", "folds", "promoted", "reason"])
    for name, entry in entries.items():
        writer.writerow([name, entry.get("state"), ",".join(map(str, entry.get("folds", []))),
                         ",".join(entry.get("promoted", [])), entry.get("reason")])
    atomic(path, stream.getvalue())


def verify_ready(name):
    marker = read(SOURCE / name)
    files = marker.get("files", marker.get("sha256"))
    check(marker.get("status", "ready") == "ready" and files, f"invalid release marker: {name}")
    for source, digest in files.items():
        path = SOURCE / source
        check(path.resolve().is_relative_to(SOURCE), f"release source leaves package: {source}")
        verify(path, digest)


def install_signals():
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-blocked", action="store_true")
    args = parser.parse_args()
    verify_ready("PHASE2_READY")
    install_signals()
    def report():
        registry = read(STAGE / "registry.json")
        summary(STAGE / "summary.csv", registry)
        write(STAGE / "status.json", {"states": {name: row["state"] for name, row in registry.items()}})
    try:
        with accelerator() as fd:
            phase2(fd, args.retry_blocked, report)
    except BlockingIOError:
        sys.exit("Dell accelerator lock busy")
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
