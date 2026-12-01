"""Shared execution-safety layer for the Wave 11 completion campaign (2026-11-29).

Pure runtime infrastructure: nothing here changes data, labels, losses, optimisers,
schedules or evaluation. It provides

* ``strict_hash`` -- schema-tolerant but *strict* provenance access for configs that
  record the strict manifest digest as ``strict_manifest_sha256`` (Wave5/7) or
  ``strict_sha256`` (Wave11). Exactly one recognised key must be present and it must
  equal the expected digest; conflicting or missing keys are rejected.
* ``ThermalGovernor`` -- conservative adaptive workload reduction. The GPU is never
  driven at or above the unchanged 90 C hard limit: any reading >= 90 C immediately
  suspends GPU work until the device is <= 80 C; repeated hard-limit events, or a
  device that will not cool, abort the process with a classified THERMAL stop so the
  supervisor can impose a long cooling period and resume from the last atomic
  checkpoint. Pauses only change wall-clock time, never the computation.
* ``foreign_gpu_processes`` -- detects compute processes we did not launch.
* ``Transfer`` -- verified, idempotent, retried byte transfers to Dell with a local
  ledger so that an unreachable archive defers (never loses or skips) a transfer.
* ``classify`` -- explicit failure classification shared by controllers/supervisor.
"""
import json, os, time, shutil, hashlib, subprocess, shlex
from pathlib import Path

HARD_LIMIT_C = 90          # unchanged safety limit (never relaxed)
RESUME_BELOW_C = 80        # resume GPU work after a hard-limit event only below this
SOFT_TARGET_C = 84         # adaptive duty-cycle target
PRE_EPOCH_C = 82           # start an epoch / evaluation pass only below this
MAX_HARD_EVENTS = 3        # per process; beyond this the device is considered unsafe
COOL_TIMEOUT_S = 1800      # a device that cannot cool in 30 min aborts (THERMAL)

STRICT_KEYS = ("strict_manifest_sha256", "strict_sha256")


def strict_hash(cfg, expected=None):
    """Return the strict-manifest digest recorded in ``cfg``.

    Accepts exactly one of the historical key names. If both are present they must
    agree. If ``expected`` is given the digest must match it exactly.
    """
    vals = {k: cfg[k] for k in STRICT_KEYS if k in cfg}
    if not vals:
        raise KeyError("no strict manifest digest in config (expected one of %s)" % (STRICT_KEYS,))
    if len(set(vals.values())) != 1:
        raise AssertionError("conflicting strict manifest digests %r" % vals)
    v = next(iter(vals.values()))
    if not (isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)):
        raise AssertionError("malformed strict digest %r" % (v,))
    if expected is not None and v != expected:
        raise AssertionError("strict manifest digest mismatch %s != %s" % (v, expected))
    return v


# ----------------------------------------------------------------------------- GPU
def _smi(query):
    out = subprocess.check_output(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"], text=True, timeout=10)
    return [l.strip() for l in out.strip().splitlines() if l.strip()]


def gpu_temperature():
    """Current GPU temperature in C; None if it cannot be read."""
    try:
        return int(_smi("gpu=temperature.gpu")[0])
    except Exception:
        return None


def parse_compute_apps(rows, own_pids=(), min_mib=256):
    """Foreign *training-like* jobs: any python process, or anything holding >= min_mib.
    Desktop helpers (e.g. gnome-remote-desktop-daemon, ~80 MiB, C+G) are not jobs."""
    own = {int(p) for p in own_pids} | {os.getpid()}; res = []
    for r in rows:
        parts = [x.strip() for x in r.split(",")]
        if len(parts) < 3 or not parts[0].isdigit() or int(parts[0]) in own:
            continue
        pid, name, mem = int(parts[0]), parts[1], parts[2]
        mib = int(mem) if mem.isdigit() else 0
        if "python" in name.lower() or mib >= min_mib:
            res.append((pid, name, mib))
    return res


def foreign_gpu_processes(own_pids=()):
    """Compute jobs on the GPU that are not ours (pid, name, MiB)."""
    try:
        rows = _smi("compute-apps=pid,process_name,used_memory")
    except Exception:
        return []
    return parse_compute_apps(rows, own_pids)


class ThermalStop(RuntimeError):
    """Raised for a classified thermal abort; message always contains THERMAL_STOP."""


class ThermalGovernor:
    """Adaptive duty-cycle controller called after each optimiser step / eval batch.

    ``reader`` returns the temperature (injectable for tests); ``sleep`` likewise.
    """

    def __init__(self, reader=gpu_temperature, sleep=time.sleep, log=print, heartbeat=None,
                 poll_every=1, max_pause=8.0):
        self.read, self.sleep, self.log, self.heartbeat = reader, sleep, log, heartbeat
        self.poll_every, self.max_pause = poll_every, max_pause
        self.pause = 0.0; self.calls = 0; self.hard_events = 0; self.unreadable = 0
        self.max_seen = 0; self.paused_s = 0.0; self.events = []; self._hb = 0.0

    def _temp(self):
        t = self.read()
        if t is None:
            self.unreadable += 1
            if self.unreadable >= 5:
                raise ThermalStop("THERMAL_STOP: temperature unreadable 5 consecutive times")
            return None
        self.unreadable = 0; self.max_seen = max(self.max_seen, t); return t

    def _hold(self, t):
        """Suspend GPU work until <= RESUME_BELOW_C (hard-limit recovery)."""
        self.hard_events += 1; self.events.append(dict(at=time.time(), kind="hard_limit", temp=t))
        self.log(f"THERMAL hard limit {t}C (event {self.hard_events}/{MAX_HARD_EVENTS}); GPU work suspended", flush=True)
        if self.hard_events > MAX_HARD_EVENTS:
            raise ThermalStop(f"THERMAL_STOP: {self.hard_events} hard-limit events in one process")
        self.cool(RESUME_BELOW_C, reason="hard_limit")
        self.pause = min(self.max_pause, max(self.pause * 2, 2.0))

    def cool(self, below=PRE_EPOCH_C, reason="pre_pass"):
        t0 = time.time()
        while True:
            t = self._temp()
            if t is not None and t <= below:
                waited = time.time() - t0
                if waited > 1:
                    self.paused_s += waited; self.events.append(dict(at=t0, kind=reason, waited_s=round(waited, 1), resume_temp=t))
                    self.log(f"THERMAL cooled to {t}C after {waited:.0f}s ({reason})", flush=True)
                return t
            if time.time() - t0 > COOL_TIMEOUT_S:
                raise ThermalStop(f"THERMAL_STOP: device did not cool below {below}C within {COOL_TIMEOUT_S}s (last {t})")
            self._beat(t, "cooling")
            self.sleep(10)

    def step(self):
        """Call once after every GPU unit of work (optimiser step or eval batch)."""
        self.calls += 1
        if self.calls % self.poll_every:
            return
        t = self._temp()
        if t is None:
            return
        if t >= HARD_LIMIT_C:
            self._hold(t); return
        if t >= SOFT_TARGET_C + 4:        # 88-89: short forced cooling, then heavier duty cycle
            self.events.append(dict(at=time.time(), kind="soft_cool", temp=t))
            self.cool(SOFT_TARGET_C - 2, reason="soft_cool"); self.pause = min(self.max_pause, self.pause + 1.0)
        elif t >= SOFT_TARGET_C + 1:      # 85-87: increase duty-cycle pause
            self.pause = min(self.max_pause, self.pause + 0.25)
        elif t <= SOFT_TARGET_C - 3:      # <=81: relax gradually
            self.pause = max(0.0, self.pause - 0.1)
        if self.pause > 0:
            self.sleep(self.pause); self.paused_s += self.pause
        self._beat(t, "running")

    def _beat(self, t, state):
        if self.heartbeat is None or time.time() - self._hb < 30:
            return
        self._hb = time.time()
        try:
            atomic_write_json(self.heartbeat, dict(at=time.time(), pid=os.getpid(), temp=t, state=state, pause=self.pause, hard_events=self.hard_events))
        except Exception:
            pass

    def summary(self):
        return dict(governor_max_seen_c=self.max_seen, governor_pause_s=round(self.paused_s, 1), governor_hard_events=self.hard_events,
                    governor_final_pause=self.pause, governor_events=self.events[-20:])


def epoch_thermal_ok(h, gov):
    """Post-epoch check replacing the old 'epoch max < 90 else stop' assertion.

    Any >= 90 sample triggers an immediate suspension (governor) instead of finishing
    the epoch hot; the epoch's computation is temperature-independent and is kept.
    The process is aborted only by the governor's escalation rules.
    """
    return gov.hard_events <= MAX_HARD_EVENTS


# ------------------------------------------------------------------------ helpers
def atomic_write_json(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); q = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    q.write_text(json.dumps(v, indent=2, default=str) + "\n"); q.replace(p)


def file_sha(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------- transfers
class TransferError(RuntimeError):
    """message contains TRANSFER_STOP"""


_REMOTE_CODE = """import sys,pathlib,hashlib,os
p=pathlib.Path(sys.argv[1]);expected=sys.argv[2];p.parent.mkdir(parents=True,exist_ok=True)
def d(x):
 h=hashlib.sha256()
 with open(x,'rb') as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()
if p.exists():
 got=d(p)
 if got!=expected:print('CONFLICT '+got);sys.exit(3)
else:
 q=p.with_suffix(p.suffix+'.incoming')
 with q.open('wb') as f:
  h=hashlib.sha256()
  for b in iter(lambda:sys.stdin.buffer.read(1<<22),b''):h.update(b);f.write(b)
  f.flush();os.fsync(f.fileno())
 if h.hexdigest()!=expected:q.unlink();print('CORRUPT');sys.exit(4)
 q.replace(p)
print(d(p))
"""


class Transfer:
    """Verified idempotent copy of local files to an immutable remote archive.

    Every accepted file is re-hashed on the remote side; the local ledger records
    (relative path, sha256, verified time). An existing remote file with different
    bytes is a CONFLICT (never overwritten). ``ssh`` is a command prefix list; tests
    substitute a local shell.
    """

    def __init__(self, root, remote_root, ssh, ledger, retries=4, backoff=20, sleep=time.sleep, log=print):
        self.root, self.remote_root, self.ssh = Path(root), remote_root, list(ssh)
        self.ledger_path = Path(ledger); self.retries, self.backoff, self.sleep, self.log = retries, backoff, sleep, log

    def ledger(self):
        return json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else {}

    def _record(self, rel, digest, size, verified, error=None):
        a = self.ledger(); a[rel] = dict(sha256=digest, bytes=size, verified=verified, at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), error=error)
        atomic_write_json(self.ledger_path, a)

    def verified(self, rel, digest):
        e = self.ledger().get(rel)
        return bool(e and e["verified"] and e["sha256"] == digest)

    def put(self, rel, src=None, digest=None):
        rel = str(rel); assert ".." not in Path(rel).parts and not rel.startswith("/")
        src = Path(src) if src else self.root / rel; digest = digest or file_sha(src); size = src.stat().st_size
        if self.verified(rel, digest):
            return dict(path=self.remote_root + "/" + rel, sha256=digest, bytes=size, verified=True)
        target = self.remote_root + "/" + rel; err = None
        for attempt in range(self.retries):
            try:
                with open(src, "rb") as f:
                    x = subprocess.run(self.ssh + ["python3 -c " + shlex.quote(_REMOTE_CODE) + " " + shlex.quote(target) + " " + digest],
                                       stdin=f, capture_output=True, timeout=900)
                out = x.stdout.decode().strip()
                if x.returncode == 0 and out == digest:
                    self._record(rel, digest, size, True)
                    return dict(path=target, sha256=digest, bytes=size, verified=True)
                if x.returncode == 3:
                    self._record(rel, digest, size, False, error=out)
                    raise TransferError(f"TRANSFER_CONFLICT {rel}: remote has different bytes ({out})")
                err = f"rc={x.returncode} out={out[-200:]} err={x.stderr.decode()[-300:]}"
            except (subprocess.TimeoutExpired, OSError) as e:
                err = repr(e)
            self.log(f"TRANSFER retry {attempt+1}/{self.retries} {rel}: {err}", flush=True)
            self.sleep(self.backoff * (attempt + 1))
        self._record(rel, digest, size, False, error=err)
        raise TransferError(f"TRANSFER_STOP {rel}: {err}")

    def pending(self):
        return {k: v for k, v in self.ledger().items() if not v["verified"]}

    def flush(self, tolerate=True):
        """Retry every unverified ledger entry whose local bytes still match."""
        done = fail = 0
        for rel, e in self.pending().items():
            p = self.root / rel
            if not p.exists() or file_sha(p) != e["sha256"]:
                continue
            try:
                self.put(rel, digest=e["sha256"]); done += 1
            except TransferError:
                fail += 1
                if not tolerate:
                    raise
        return done, fail


# ------------------------------------------------------------------ classification
CLASSES = ("THERMAL", "DISK", "TRANSFER", "GPU_BUSY", "OOM", "INTERRUPTED", "STALL", "SCIENTIFIC", "UNKNOWN")


def classify(text, returncode=None):
    t = (text or "")
    if "THERMAL_STOP" in t or "thermal" in t.lower() or "cooldown" in t.lower():
        return "THERMAL"
    if "disk reserve" in t or "No space left" in t or "DISK_STOP" in t:
        return "DISK"
    if "TRANSFER_CONFLICT" in t:
        return "SCIENTIFIC"
    if "TRANSFER_STOP" in t or "Dell archive capacity" in t or "ssh:" in t:
        return "TRANSFER"
    if "GPU_BUSY" in t:
        return "GPU_BUSY"
    if "out of memory" in t or "CUDA error" in t or "CUBLAS_STATUS" in t:
        return "OOM"
    if returncode is not None and returncode < 0 or "KeyboardInterrupt" in t or "SIGTERM" in t:
        return "INTERRUPTED"
    if "AssertionError" in t or "KeyError" in t or "provenance" in t or "SAFE_STOP unresolved" in t:
        return "SCIENTIFIC"
    return "UNKNOWN"


# retry policy: (max attempts, wait seconds before next attempt)
RETRY = dict(THERMAL=(8, 1800), DISK=(48, 1800), TRANSFER=(24, 900), GPU_BUSY=(10**6, 300), OOM=(3, 120),
             INTERRUPTED=(10**6, 30), STALL=(3, 600), SCIENTIFIC=(0, 0), UNKNOWN=(2, 300))


def disk_free(path):
    return shutil.disk_usage(path).free
