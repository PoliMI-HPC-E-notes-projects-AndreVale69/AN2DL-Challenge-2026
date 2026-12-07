"""Frozen campaign contracts and atomic, process-safe persistence."""
import fcntl
import hashlib
import json
import os
import resource
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(os.environ.get("WAVE10_ROOT", Path(__file__).resolve().parents[2])).resolve()
DELL = ROOT / "outputs/runs/dell"
RUN = DELL / "wave11_foundation_optimization_20261128"
W10 = DELL / "wave10_autonomous_campaign_20261128"
W12 = DELL / "wave12_adaptation_integration_20261128"
OLD = DELL / "wave11_multiscale_foundation_20261127"
LOCK = W10 / "accelerator.lock"
MANIFEST = ROOT / "outputs/runs/hp/received_wave5_final_20261126/strict_development.csv"
PROTOCOL_SHA = "84018b4b892909cf9719671e41f14f97e9754a0ab830bf5097220b9c7dc9eac0"
MANIFEST_SHA = "2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8"
ARCHIVE_SHA = "14ee465e49cab46e799b78307c5cdda3d9fd5f1c525651afcaf53f9587bb723e"
OLD_SHA = "8744a995674a5a31d448a866812dd2e6d0a7dc86c3fec49a1c0c94d88d933587"
WEIGHTS = {"dinov3_cnt": "a7637753a2e85d709d1a5474e13382d39e7bc581a35868b477585c970f36847f",
           "convnextv2_t": "6652fd90fc9c23977659e58515778e16fbbcd43f0b01fc693089cebe6d64c2a9"}
COLS = ["id", "label", "fold", "group"]
PC = [f"p{i}" for i in range(10)]
ORDERS = ("RGB", "RBG", "GRB", "GBR", "BRG", "BGR")
ROBUST = tuple("perm_" + p for p in ORDERS[1:]) + ("mixture_A",)
CONDITIONS = ("clean_d4", "identity", *ROBUST, "blur_1.5")
SCREEN, CONFIRM = (1, 4), (2, 3)
BATCH, EPOCHS, SEED = 32, 12, 42
SOURCE = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(path, digest):
    check(sha(path) == digest, f"SHA256 mismatch: {path}")
    return path


def read(path):
    return json.loads(Path(path).read_text())


@contextmanager
def atomic_file(path, mode="w"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode=mode, dir=path.parent, prefix=".pending-", delete=False) as handle:
        temp = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp, path)
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temp.unlink(missing_ok=True)


def atomic(path, data):
    with atomic_file(path) as handle:
        handle.write(data)


def write(path, data):
    atomic(path, json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def immutable(path, data):
    if path.exists():
        check(read(path) == data, f"immutable configuration changed: {path}")
    else:
        write(path, data)


def hashlist(path):
    return {name.strip().removeprefix("*").removeprefix("./"): digest
            for digest, name in (line.split(maxsplit=1) for line in path.read_text().splitlines() if line)}


def archived(relative):
    checksums = hashlist(verify(W12 / "SHA256SUMS", ARCHIVE_SHA))
    return verify(W12 / relative, checksums[relative])


def historical():
    checksums = hashlist(verify(OLD / "SHA256SUMS", OLD_SHA))
    for name in ("finetune", "extract_features", "w11common", "foreground", "ps_transforms"):
        relative = f"src/{name}.py"
        verify(OLD / relative, checksums[relative])
    sys.path.insert(0, str(OLD / "src"))
    import extract_features
    import finetune
    return extract_features, finetune


def development():
    import pandas as pd
    m = pd.read_csv(verify(MANIFEST, MANIFEST_SHA))[COLS]
    check(len(m) == 2104 and m.id.is_unique and set(m.fold) == {1, 2, 3, 4}
          and m.group.nunique() == 2097 and m.groupby("group").fold.nunique().max() == 1
          and not m.isna().any().any() and m.id.str.fullmatch(r"train_\d{5}").all()
          and m.label.between(0, 9).all(), "strict development manifest contract")
    return m


@contextmanager
def accelerator():
    check(LOCK.is_file() and not LOCK.is_symlink(), f"existing shared Dell lock missing: {LOCK}")
    with LOCK.open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield handle.fileno()


def validate_lock(fd):
    check(fd is not None, "XPU workers must inherit the shared Dell accelerator lock")
    check(os.path.samestat(os.fstat(fd), LOCK.stat()), "incorrect Dell lock descriptor")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def guard(destination):
    mem = next(line for line in Path("/proc/meminfo").read_text().splitlines()
               if line.startswith("MemAvailable:"))
    check(int(mem.split()[1]) >= 3 * 2**20, "available RAM below 3 GiB")
    check(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 6 * 2**20, "process RSS reached 6 GiB")
    check(shutil.disk_usage(destination).free >= 30 * 2**30, "free disk below 30 GiB")


def snapshot(destination, names):
    verify(RUN / "PROTOCOL.md", PROTOCOL_SHA)
    hashes = {name: sha(SOURCE / name) for name in names}
    destination.mkdir(parents=True, exist_ok=True)
    for name, digest in hashes.items():
        target = destination / name
        if not target.exists():
            atomic(target, (SOURCE / name).read_text())
        verify(target, digest)
    immutable(destination / "hashes.json", hashes)
    return hashes


def completed(path, config, expected):
    record = read(path / "completion.json")
    check(record["config"] == config and set(record["files"]) == set(expected),
          f"invalid completion contract: {path}")
    for name, digest in record["files"].items():
        verify(path / name, digest)
    return record
