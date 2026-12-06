"""Persistent, resumable, strictly sequential supervisor for the Wave 11 completion
campaign (Wave 11 remaining objectives -> data-scarcity learning curves -> analyses ->
verified Dell transfers).

Guarantees
* single instance (flock); only one GPU task at a time; refuses to launch while a
  compute process it did not start is on the GPU (waits instead);
* every task is an idempotent, checkpoint-resumable child in its own process group;
* every attempt is recorded atomically (state.json, attempts.jsonl) with an explicit
  failure class and bounded class-specific retries (hp_runtime_safety.RETRY);
* stalled children (no log/heartbeat/status progress for STALL_S) are terminated and
  classified STALL; SIGTERM/SIGINT terminate the child group cleanly (atomic
  checkpoints make this safe) and are recorded as INTERRUPTED;
* never terminates silently: final state and reason are written to state.json and
  REPORT.md; a cron watchdog (scripts/hp-campaign-watchdog.sh) restarts it after a
  crash or reboot unless STOP exists or the campaign is finished.

No wall-clock budgets. The 90 C limit is enforced inside the children (governor) and
before each launch here.
"""
import os, sys, json, time, signal, fcntl, subprocess, traceback, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hp_runtime_safety import (classify, RETRY, gpu_temperature, foreign_gpu_processes, atomic_write_json,
                               disk_free, Transfer, TransferError, HARD_LIMIT_C)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/runs/hp"
C = Path(os.environ.get("HP_CAMPAIGN_ROOT", str(OUT / "campaign_w11_completion_20261129")))
STATE, ATTEMPTS, STOP, LOCK = C / "state.json", C / "attempts.jsonl", C / "STOP", C / "supervisor.lock"
W11 = OUT / "wave11_data_centric_20261128"; SC = OUT / "wave11_scarcity_extension_20261128"
DELL = "/home/andre/university/HPC-E-PoliMI-university-notes/artificial-neural-networks-and-deep-learning/AN2DL-Challenge-2026/outputs/runs/hp"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30",
       os.environ.get("HP_DELL_SSH", "andre@192.168.1.8")]
STALL_S = int(os.environ.get("HP_STALL_S", 7200))
MIN_FREE = 8 * 2**30
PY = sys.executable


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def jload(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def task_list():
    """Ordered campaign. ``status`` is the child-maintained status file used to decide
    success; ``gpu`` tasks get thermal/foreign-process preconditions."""
    if os.environ.get("HP_CAMPAIGN_TEST_TASKS"):
        return json.loads(Path(os.environ["HP_CAMPAIGN_TEST_TASKS"]).read_text())
    src = str(ROOT / "src")
    return [
        dict(name="wave11_resume", gpu=True, cmd=[PY, "-u", src + "/hp_wave11_controller.py", "--resume"], status=str(W11 / "status.json"), ok_stage="complete", independent_next=True),
        # Added 2026-11-29 (user request): Wave 12 asinh-input DINOv3 test, before the long scarcity study.
        dict(name="wave12_asinh", gpu=True, cmd=[PY, "-u", src + "/hp_wave12_asinh.py"], status=str(OUT / "wave12_asinh_d2full_20261129/status.json"), ok_stage="complete", independent_next=True),
        dict(name="wave11_shared_mistakes", gpu=False, cmd=[PY, "-u", src + "/hp_wave11_shared_mistakes.py"], status=str(OUT / "wave11_shared_mistakes_20261129/status.json"), ok_stage="complete", independent_next=True),
        dict(name="scarcity", gpu=True, cmd=[PY, "-u", src + "/hp_wave11_scarcity.py"], status=str(SC / "status.json"), ok_stage="complete", independent_next=True),
        dict(name="scarcity_analysis", gpu=False, cmd=[PY, "-u", src + "/hp_wave11_scarcity_analysis.py"], status=str(SC / "analysis/status.json"), ok_stage="complete", independent_next=True),
        dict(name="transfers", gpu=False, cmd=[PY, "-u", src + "/hp_campaign_supervisor.py", "--transfer-only"], status=str(C / "transfer_status.json"), ok_stage="complete", independent_next=True),
    ]


class Supervisor:
    def __init__(self):
        C.mkdir(parents=True, exist_ok=True)
        self.child = None; self.stop_reason = None
        self.state = jload(STATE, None) or dict(created=now(), tasks={}, history=[])

    def save(self, **kw):
        self.state.update(kw, updated=now(), pid=os.getpid()); atomic_write_json(STATE, self.state)

    def log(self, *a):
        print(now(), *a, flush=True)

    def attempt_record(self, rec):
        with ATTEMPTS.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def _signal(self, signum, frame):
        self.stop_reason = f"signal {signum}"
        self.log("SUPERVISOR received", signal.Signals(signum).name, "- terminating child group")
        self.kill_child()

    def kill_child(self):
        c = self.child
        if c is None or c.poll() is not None:
            return
        try:
            os.killpg(c.pid, signal.SIGTERM)
            for _ in range(90):
                if c.poll() is not None:
                    return
                time.sleep(1)
            os.killpg(c.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def preconditions(self, t):
        """Block (never fail) until safe to launch. Returns False if STOP requested."""
        waited = 0
        while True:
            if STOP.exists() or self.stop_reason:
                return False
            reasons = []
            if disk_free(ROOT) < MIN_FREE:
                reasons.append(f"disk free {disk_free(ROOT)/2**30:.1f} GiB < {MIN_FREE/2**30:.0f} GiB")
            if t.get("gpu"):
                f = foreign_gpu_processes()
                if f:
                    reasons.append(f"GPU_BUSY foreign compute processes {f}")
                temp = gpu_temperature()
                if temp is None or temp > 75:
                    reasons.append(f"pre-launch cooling (temp {temp}C > 75C)")
            if not reasons:
                return True
            if waited % 600 == 0:
                self.log("WAIT", t["name"], "; ".join(reasons)); self.save(waiting=dict(task=t["name"], reasons=reasons, since=now()))
            time.sleep(30); waited += 30

    def progress_mtime(self, logp, t):
        ps = [logp, Path(t["status"]), C / "heartbeat.json"]
        return max((p.stat().st_mtime for p in ps if p.exists()), default=time.time())

    def run_once(self, t, attempt):
        logp = C / "logs" / f"{t['name']}_{attempt:03d}_{time.strftime('%Y%m%dT%H%M%S')}.log"; logp.parent.mkdir(exist_ok=True)
        rec = dict(task=t["name"], attempt=attempt, start=now(), log=str(logp.relative_to(C)), temp_start=gpu_temperature())
        self.save(running=dict(task=t["name"], attempt=attempt, log=rec["log"], since=rec["start"]))
        self.log("LAUNCH", t["name"], "attempt", attempt, " ".join(t["cmd"][-2:]))
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        with logp.open("w") as f:
            self.child = subprocess.Popen(t["cmd"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
            stalled = False
            while self.child.poll() is None:
                time.sleep(min(20, max(1, STALL_S / 4)))
                if self.child.poll() is not None:
                    break      # exited: never misclassify a finished child as stalled
                if time.time() - self.progress_mtime(logp, t) > STALL_S:
                    self.log("STALL", t["name"], f"no progress for {STALL_S}s; terminating"); stalled = True; self.kill_child(); break
            rc = self.child.wait(); self.child = None
        st = jload(t["status"], {}) or {}
        tail = logp.read_text(errors="replace")[-6000:]
        ok = rc == 0 and st.get("stage") == t["ok_stage"]
        cls = None
        if not ok:
            cls = "STALL" if stalled else ("INTERRUPTED" if self.stop_reason else classify(str(st.get("error", "")) + "\n" + tail, rc))
        rec.update(end=now(), rc=rc, ok=ok, failure_class=cls, child_stage=st.get("stage"), child_error=st.get("error"), temp_end=gpu_temperature())
        self.attempt_record(rec); return ok, cls, rec

    def run(self):
        signal.signal(signal.SIGTERM, self._signal); signal.signal(signal.SIGINT, self._signal)
        self.save(state="running", started=now(), stop_reason=None)
        for t in task_list():
            ts = self.state["tasks"].setdefault(t["name"], dict(status="pending", attempts=0, by_class={}))
            if ts["status"] in ("complete", "failed_permanent"):
                continue
            while True:
                if not self.preconditions(t):
                    return self.finish("stopped", f"STOP requested ({self.stop_reason or 'STOP file'}) before {t['name']}")
                ts["attempts"] += 1; ts["status"] = "running"; self.save()
                ok, cls, rec = self.run_once(t, ts["attempts"])
                if ok:
                    ts.update(status="complete", completed=now(), consecutive=0); self.save(running=None); self.log("COMPLETE", t["name"]); break
                ts["by_class"][cls] = ts["by_class"].get(cls, 0) + 1; ts["last_failure"] = dict(cls=cls, at=now(), error=rec.get("child_error"), log=rec["log"])
                if self.stop_reason or STOP.exists():
                    ts["status"] = "interrupted"; self.save()
                    return self.finish("stopped", f"interrupted during {t['name']} ({self.stop_reason or 'STOP file'})")
                limit, wait = RETRY.get(cls, (0, 0))
                wait = int(wait * float(os.environ.get("HP_RETRY_WAIT_SCALE", 1)))
                self.log("FAILED", t["name"], "class", cls, f"({ts['by_class'][cls]}/{limit})", str(rec.get("child_error"))[:300])
                if ts["by_class"][cls] > limit:
                    ts["status"] = "failed_permanent"; self.save()
                    if t.get("independent_next") and cls == "SCIENTIFIC":
                        self.log("TASK FAILED PERMANENTLY (scientific/provenance); continuing with independent next task"); break
                    return self.finish("halted", f"{t['name']} exceeded retry budget for {cls}: {rec.get('child_error')}")
                ts["status"] = "retry_wait"; self.save(waiting=dict(task=t["name"], reason=f"{cls} backoff {wait}s", since=now()))
                end = time.time() + wait
                while time.time() < end:
                    if STOP.exists() or self.stop_reason:
                        return self.finish("stopped", "STOP during backoff")
                    if cls == "THERMAL" and (gpu_temperature() or 99) <= 60 and time.time() > end - wait + 600:
                        break      # cooled well below limit after >=10 min
                    time.sleep(15)
        failed = [k for k, v in self.state["tasks"].items() if v["status"] == "failed_permanent"]
        return self.finish("finished" if not failed else "finished_with_failures", "all tasks processed" + (f"; permanent failures: {failed}" if failed else ""))

    def finish(self, state, reason):
        self.save(state=state, finished=now(), reason=reason, running=None)
        self.state["history"].append(dict(at=now(), state=state, reason=reason)); self.save()
        self.log("SUPERVISOR", state, reason); write_report(self.state); return 0 if state.startswith("finished") else 3


def write_report(s):
    lines = ["# Wave 11 completion campaign — supervisor report", "", f"Supervisor state: **{s.get('state')}** ({s.get('reason')}); updated {s.get('updated')}", "",
             "| task | status | attempts | failures by class |", "|---|---|---|---|"]
    for k, v in s.get("tasks", {}).items():
        lines.append(f"| {k} | {v['status']} | {v['attempts']} | {v.get('by_class', {})} |")
    lines += ["", "Attempt log: attempts.jsonl; child logs: logs/. Stop cleanly: `touch STOP` in this folder (watchdog will not restart). Resume: delete STOP; the cron watchdog or `scripts/hp-campaign-watchdog.sh` restarts the supervisor, which resumes every task from its atomic checkpoints."]
    (C / "REPORT.md").write_text("\n".join(lines) + "\n")


def transfer_only():
    """Verified transfer of Wave 11, shared-mistake and campaign artefacts to Dell.
    Binary weights (*.pt) stay on HP by the Wave 7-10 convention, except scarcity
    checkpoints, which the scarcity ledger already transfers. Deferred on outage."""
    st = C / "transfer_status.json"; res = {}
    jobs = [(W11, "received_wave11_data_centric_20261128"), (OUT / "wave11_shared_mistakes_20261129", "received_wave11_shared_mistakes_20261129"), (C, "received_campaign_w11_completion_20261129")]
    pending = 0
    for root, dest in jobs:
        if not root.exists():
            continue
        tr = Transfer(root, DELL + "/" + dest, SSH, C / f"ledger_{dest}.json", retries=3, backoff=30)
        files = [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix not in (".pt", ".lock", ".tmp") and "external" not in p.relative_to(root).parts and not p.name.endswith(".tmp") and p.name not in ("supervisor.lock", "heartbeat.json", "state.json", "transfer_status.json") and not p.name.startswith("ledger_")]
        ok = fail = 0
        for p in files:
            try:
                tr.put(str(p.relative_to(root))); ok += 1
            except TransferError as e:
                fail += 1
                if "CONFLICT" in str(e):
                    # a mutable report re-sent: archive under a content-addressed name, never overwrite
                    from hp_runtime_safety import file_sha
                    try:
                        tr.put(str(p.relative_to(root)) + f".{file_sha(p)[:12]}", src=p); fail -= 1; ok += 1
                    except TransferError:
                        pass
        res[dest] = dict(files=len(files), verified=ok, failed=fail); pending += fail
    sc = subprocess.run([PY, "-u", str(ROOT / "src/hp_wave11_scarcity.py"), "--flush"], cwd=ROOT, capture_output=True, text=True)
    res["scarcity_flush"] = sc.stdout.strip()[-300:]
    atomic_write_json(st, dict(stage="complete" if pending == 0 and sc.returncode == 0 else "deferred", error=None if pending == 0 else f"TRANSFER_STOP {pending} files deferred", at=now(), result=res))
    print("TRANSFERS", res, flush=True); return 0 if pending == 0 else 77


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--transfer-only", action="store_true"); ap.add_argument("--status", action="store_true"); ap.add_argument("--resume-halted", action="store_true"); a = ap.parse_args()
    if a.transfer_only:
        sys.exit(transfer_only())
    if a.status:
        print(json.dumps(jload(STATE, {}), indent=1)); return
    C.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(now(), "supervisor already running; exiting", flush=True); return
        s = jload(STATE, {}) or {}
        if s.get("state", "").startswith("finished"):
            print(now(), "campaign already finished; nothing to do", flush=True); return
        if s.get("state") == "halted" and not a.resume_halted:
            print(now(), "campaign HALTED (", s.get("reason"), "); needs human review; rerun with --resume-halted after fixing", flush=True); return
        if a.resume_halted:
            for v in s.get("tasks", {}).values():
                if v["status"] == "failed_permanent" and v.get("last_failure", {}).get("cls") != "SCIENTIFIC":
                    v.update(status="pending", by_class={})
            s["state"] = "resuming"; atomic_write_json(STATE, s)
        try:
            sys.exit(Supervisor().run())
        except SystemExit:
            raise
        except Exception as e:
            s = jload(STATE, {}) or {}; s.update(state="crashed", reason=repr(e), traceback=traceback.format_exc(), updated=now()); atomic_write_json(STATE, s); raise


if __name__ == "__main__":
    main()
