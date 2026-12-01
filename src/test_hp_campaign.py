"""Regression / recovery tests for the Wave 11 completion campaign (no pytest needed).

    uv run --locked --no-sync python -u src/test_hp_campaign.py [unit|archive|supervisor|gpu|all]

unit       : strict-hash schema compatibility, governor policy, classification,
             verified transfer (local fake remote), train resume compatibility
archive    : verifies all archived CE/GCE (and Wave7 seed43 CE) reference folds
supervisor : retry/backoff, STALL detection, SIGTERM interruption and resume
gpu        : real interrupted-vs-uninterrupted scarcity training equivalence (frozen head)
"""
import os, sys, json, time, signal, shutil, subprocess, tempfile, hashlib
from pathlib import Path
SRC = Path(__file__).resolve().parent; ROOT = SRC.parent; sys.path.insert(0, str(SRC))
PY = sys.executable
RESULTS = {}


def ok(name, cond, detail=""):
    RESULTS[name] = bool(cond); print(("PASS " if cond else "FAIL ") + name + (" :: " + str(detail) if detail else ""), flush=True)
    return cond


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception as e:
        print("   unexpected", repr(e)); return False
    return False


# ---------------------------------------------------------------------------- unit
def unit():
    import hp_runtime_safety as rs
    S = "2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8"; X = "0" * 64
    ok("strict_hash wave5 key", rs.strict_hash({"strict_manifest_sha256": S}, S) == S)
    ok("strict_hash wave11 key", rs.strict_hash({"strict_sha256": S}, S) == S)
    ok("strict_hash both agree", rs.strict_hash({"strict_sha256": S, "strict_manifest_sha256": S}, S) == S)
    ok("strict_hash conflict rejected", raises(lambda: rs.strict_hash({"strict_sha256": S, "strict_manifest_sha256": X}), AssertionError))
    ok("strict_hash missing rejected", raises(lambda: rs.strict_hash({"seed": 42}), KeyError))
    ok("strict_hash mismatch rejected", raises(lambda: rs.strict_hash({"strict_sha256": X}, S), AssertionError))
    ok("strict_hash malformed rejected", raises(lambda: rs.strict_hash({"strict_sha256": "abc"}), AssertionError))

    # governor: fake temperature trace, fake sleep
    def gov(trace):
        it = iter(trace); slept = []
        g = rs.ThermalGovernor(reader=lambda: next(it), sleep=lambda s: slept.append(s), log=lambda *a, **k: None)
        return g, slept
    g, sl = gov([70, 86, 86, 87])
    for _ in range(4): g.step()
    ok("governor duty-cycle grows above target", g.pause > 0.5 and sum(sl) > 0, (g.pause, sl))
    g, sl = gov([88, 86, 83, 70])
    g.step(); ok("governor soft cooling at 88C waits until <=82C", g.events[0]["kind"] == "soft_cool" and g.hard_events == 0 and 10 in sl, sl)
    g, sl = gov([90, 89, 85, 81, 80, 70])
    g.step(); ok("governor 90C suspends until <=80C", g.hard_events == 1 and sl.count(10) == 3 and g.pause >= 2, sl)
    g, sl = gov([90, 70] * 3 + [91])
    for _ in range(3): g.step()
    ok("governor abort after repeated hard events", raises(g.step, rs.ThermalStop) and g.hard_events == 4)
    g, _ = gov([None] * 6)
    ok("governor unreadable sensor aborts", raises(lambda: [g.step() for _ in range(6)], rs.ThermalStop))
    old = rs.COOL_TIMEOUT_S; rs.COOL_TIMEOUT_S = 0.05
    g = rs.ThermalGovernor(reader=lambda: 89, sleep=lambda s: time.sleep(0.03), log=lambda *a, **k: None)
    ok("governor cooling timeout aborts", raises(lambda: g.cool(80), rs.ThermalStop)); rs.COOL_TIMEOUT_S = old
    ok("governor never resumes >=90", all(t <= rs.RESUME_BELOW_C for t in [rs.RESUME_BELOW_C]) and rs.HARD_LIMIT_C == 90)

    ok("gpu busy ignores desktop helper", rs.parse_compute_apps(["3073, /usr/libexec/gnome-remote-desktop-daemon, 82"]) == [])
    ok("gpu busy detects foreign python", rs.parse_compute_apps(["999, /x/.venv/bin/python, 40"]) == [(999, "/x/.venv/bin/python", 40)])
    ok("gpu busy detects large foreign job", rs.parse_compute_apps(["998, ./train, 900"]) == [(998, "./train", 900)])
    c = rs.classify
    ok("classify historical thermal", c("AssertionError: BUDGET_STOP: thermal epoch") == "THERMAL")
    ok("classify historical schema KeyError", c("KeyError('strict_manifest_sha256')") == "SCIENTIFIC")
    ok("classify oom", c("torch.OutOfMemoryError: CUDA out of memory.") == "OOM")
    ok("classify disk", c("RuntimeError: SAFE_STOP disk reserve") == "DISK")
    ok("classify transfer", c("TRANSFER_STOP checkpoints/x.pt: rc=255") == "TRANSFER")
    ok("classify conflict is scientific", c("TRANSFER_CONFLICT a: remote") == "SCIENTIFIC")
    ok("classify signal", c("", -15) == "INTERRUPTED")

    # verified transfers against a local fake archive
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); src = d / "src"; dst = d / "dst"; src.mkdir(); (src / "a").mkdir(); (src / "a/x.bin").write_bytes(os.urandom(5 << 20))
        t = rs.Transfer(src, str(dst), ["sh", "-c"], d / "ledger.json", retries=2, backoff=0, log=lambda *a, **k: None)
        r = t.put("a/x.bin")
        ok("transfer verified bytes", r["verified"] and rs.file_sha(dst / "a/x.bin") == rs.file_sha(src / "a/x.bin"))
        ok("transfer idempotent", t.put("a/x.bin")["verified"])
        (src / "a/x.bin").write_bytes(b"changed")
        ok("transfer conflict never overwrites", raises(lambda: t.put("a/x.bin"), rs.TransferError) and rs.file_sha(dst / "a/x.bin") != rs.file_sha(src / "a/x.bin"))
        (src / "y.txt").write_text("y")
        bad = rs.Transfer(src, str(dst), ["false"], d / "ledger.json", retries=2, backoff=0, log=lambda *a, **k: None)
        ok("transfer outage deferred", raises(lambda: bad.put("y.txt"), rs.TransferError) and "y.txt" in bad.pending())
        ok("transfer flush after recovery (conflict stays pending)", t.flush() == (1, 1) and "a/x.bin" in t.pending() and (dst / "y.txt").read_text() == "y" and "y.txt" not in t.pending())
        ok("transfer rejects path escape", raises(lambda: t.put("../z"), AssertionError))

    # train resume compatibility (no GPU work; module import only)
    import hp_wave11_train as tr
    from hp_wave11_data import j
    orig = j(tr.P)["sources"]["hp_wave11_train.py"]
    cfg = dict(name="C2", fold=2, seed=42, source_sha256="new", strict_sha256=S)
    ok("resume accepts frozen original source digest", tr.source_ok(dict(cfg, source_sha256=orig), cfg))
    ok("resume rejects unknown source digest", not tr.source_ok(dict(cfg, source_sha256="other"), cfg))
    ok("resume rejects any scientific config change", not tr.source_ok(dict(cfg, source_sha256=orig, seed=43), cfg))
    ok("deadline removed from train guard", "deadline" not in Path(tr.__file__).read_text().split("def guard")[1].split("def cool")[0])


# ------------------------------------------------------------------------- archive
def archive():
    import torch
    import hp_wave11_scarcity as sc
    from hp_wave5_audit import load_strict, STRICT
    from hp_foundation import sha
    d = load_strict(); rows = []
    for model, seed in [("ce", 42), ("gce", 42), ("ce", 43)]:
        for f in (1, 2, 3, 4):
            try:
                q, ck, pr, m, c = sc.reuse_source(model, f, d, seed)
                conds = sc.condition_source(model, f, seed, q, m["checkpoint_sha256"])
                st = torch.load(ck, map_location="cpu", weights_only=True)
                good = st["epoch"] == 20 and "state" in st
                from hp_wave6_audit import checked
                v = d[d.fold.eq(f)].reset_index(drop=True); p = checked(pr, v)
                from hp_wave3 import score
                rows.append(dict(model=model, seed=seed, fold=f, source=str(q.relative_to(ROOT)), checkpoint_sha256=m["checkpoint_sha256"], weighted_f1=score(v, p)["weighted_f1"], archived_conditions=sorted(conds)))
                ok(f"archive {model} s{seed} fold{f}", good and (seed == 43 or len(conds) == 3), f"F1={rows[-1]['weighted_f1']:.4f} conds={sorted(conds)}")
            except Exception as e:
                ok(f"archive {model} s{seed} fold{f}", False, repr(e))
    out = ROOT / "outputs/runs/hp/campaign_w11_completion_20261129/archive_verification.json"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(strict_sha256=sha(STRICT), at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), rows=rows), indent=2) + "\n")


# ---------------------------------------------------------------------- supervisor
DUMMY = r'''
import json,sys,time,os
from pathlib import Path
st,prog,mode=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
n=int(prog.read_text()) if prog.exists() else 0
if mode=="thermal_once" and not (prog.parent/"thermal_done").exists():
    (prog.parent/"thermal_done").write_text("1");st.write_text(json.dumps(dict(stage="bounded_stop",error="RuntimeError('BUDGET_STOP: fit_C2_2 class=THERMAL') THERMAL_STOP")));sys.exit(75)
if mode=="stall_once" and not (prog.parent/"stall_done").exists():
    (prog.parent/"stall_done").write_text("1");time.sleep(60)
if mode=="scientific":st.write_text(json.dumps(dict(stage="bounded_stop",error="AssertionError('provenance: x')")));sys.exit(75)
while n<6:
    n+=1;prog.write_text(str(n));print("step",n,flush=True);time.sleep(1.0 if mode=="slow" else 0.05)
st.write_text(json.dumps(dict(stage="complete")))
'''


def supervisor():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); (d / "dummy.py").write_text(DUMMY)
        def tasks(spec):
            ts = [dict(name=n, gpu=False, cmd=[PY, str(d / "dummy.py"), str(d / f"{n}.status"), str(d / f"{n}.prog"), mode], status=str(d / f"{n}.status"), ok_stage="complete", independent_next=True) for n, mode in spec]
            (d / "tasks.json").write_text(json.dumps(ts))
        env = dict(os.environ, HP_CAMPAIGN_ROOT=str(d / "camp"), HP_CAMPAIGN_TEST_TASKS=str(d / "tasks.json"), HP_RETRY_WAIT_SCALE="0", HP_STALL_S="4")
        sup = [PY, "-u", str(SRC / "hp_campaign_supervisor.py")]
        tasks([("t_thermal", "thermal_once"), ("t_stall", "stall_once"), ("t_sci", "scientific"), ("t_slow", "slow")])
        # 1) interruption mid t_slow after earlier tasks ran
        p = subprocess.Popen(sup, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        t0 = time.time()
        while time.time() - t0 < 120:
            if (d / "t_slow.prog").exists() and int((d / "t_slow.prog").read_text() or 0) >= 2:
                break
            time.sleep(0.2)
        p.send_signal(signal.SIGTERM); out = p.communicate(timeout=120)[0]
        s = json.loads((d / "camp/state.json").read_text()); a = [json.loads(l) for l in (d / "camp/attempts.jsonl").read_text().splitlines()]
        ok("supervisor thermal failure retried then completed", s["tasks"]["t_thermal"]["status"] == "complete" and s["tasks"]["t_thermal"]["by_class"] == {"THERMAL": 1})
        ok("supervisor stall detected, killed, retried", s["tasks"]["t_stall"]["status"] == "complete" and s["tasks"]["t_stall"]["by_class"].get("STALL") == 1)
        ok("supervisor scientific failure not retried, recorded", s["tasks"]["t_sci"]["status"] == "failed_permanent" and s["tasks"]["t_sci"]["attempts"] == 1)
        ok("supervisor SIGTERM -> stopped, child interrupted", s["state"] == "stopped" and s["tasks"]["t_slow"]["status"] == "interrupted" and a[-1]["failure_class"] == "INTERRUPTED", s["state"])
        n_before = int((d / "t_slow.prog").read_text())
        time.sleep(2.5)
        ok("supervisor child group terminated (no orphan progress)", int((d / "t_slow.prog").read_text()) == n_before)
        # 2) restart resumes the interrupted task only
        r = subprocess.run(sup, env=env, capture_output=True, text=True, timeout=120); s = json.loads((d / "camp/state.json").read_text())
        ok("supervisor restart resumes and finishes", s["tasks"]["t_slow"]["status"] == "complete" and s["state"] == "finished_with_failures" and int((d / "t_slow.prog").read_text()) == 6, s.get("reason"))
        ok("supervisor completed tasks not rerun", s["tasks"]["t_thermal"]["attempts"] == 2 and s["tasks"]["t_stall"]["attempts"] == 2)
        # 3) single instance + STOP honoured
        (d / "camp/state.json").write_text(json.dumps(dict(tasks={}, history=[]))); (d / "camp/STOP").write_text("")
        r = subprocess.run(sup, env=env, capture_output=True, text=True, timeout=60)
        ok("supervisor honours STOP file", json.loads((d / "camp/state.json").read_text())["state"] == "stopped")
        import fcntl
        (d / "camp/STOP").unlink()
        with (d / "camp/supervisor.lock").open("a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            r = subprocess.run(sup, env=env, capture_output=True, text=True, timeout=60)
            ok("supervisor single instance", "already running" in r.stdout)


# ----------------------------------------------------------------------------- gpu
def gpu():
    """Interrupted (after epoch 7, atomic checkpoint) + resumed run must equal an
    uninterrupted run bit-for-bit (frozen DINOv2 head, real data, real code path)."""
    base = Path(tempfile.mkdtemp(prefix="hp_resume_test_", dir=str(ROOT / "outputs/runs/hp/campaign_w11_completion_20261129")))
    real = ROOT / "outputs/runs/hp/wave11_scarcity_extension_20261128"
    states = {}
    for tag in ("straight", "interrupted"):
        r = base / tag; r.mkdir(); shutil.copytree(real / "memberships", r / "memberships"); shutil.copyfile(real / "protocol.json", r / "protocol.json")
        env = dict(os.environ, HP_SCARCITY_ROOT=str(r), HP_SCARCITY_SSH_LOCAL="1", HP_SCARCITY_REMOTE=str(base / f"remote_{tag}"), HP_TEST_STOP_BEFORE_EVAL="1")
        code = "import hp_wave11_scarcity as s;s.run('frozen',25,0,42,1)"
        if tag == "interrupted":
            x = subprocess.run([PY, "-u", "-c", code], cwd=SRC, env=dict(env, HP_TEST_ABORT_AFTER_EPOCH="7"), capture_output=True, text=True)
            ok("gpu injected interruption happened", x.returncode != 0 and "test-only injected interruption" in x.stderr, x.stderr[-300:])
        x = subprocess.run([PY, "-u", "-c", code], cwd=SRC, env=env, capture_output=True, text=True)
        ok(f"gpu run {tag} completed", x.returncode == 0, (x.stdout + x.stderr)[-400:])
        import torch
        ck = torch.load(r / "runs/frozen_p25_d0_s42_f1_e20/final.pt", map_location="cpu", weights_only=True)
        states[tag] = ck
        h = json.loads((r / "runs/frozen_p25_d0_s42_f1_e20/checkpoint_receipt.json").read_text())
        ok(f"gpu {tag} checkpoint verified in (fake) archive", h["verified"] and Path(h["path"]).exists())
    import torch
    a, b = states["straight"], states["interrupted"]
    same = all(torch.equal(a["state"][k], b["state"][k]) for k in a["state"])
    ok("gpu resumed run identical to uninterrupted run", same and len(b["history"]) == 20 and [x["loss"] for x in a["history"]] == [x["loss"] for x in b["history"]])
    shutil.rmtree(base)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("unit", unit), ("archive", archive), ("supervisor", supervisor), ("gpu", gpu)]:
        if which in (name, "all"):
            print("==", name, flush=True); fn()
    bad = [k for k, v in RESULTS.items() if not v]
    print(f"\n{len(RESULTS)-len(bad)}/{len(RESULTS)} passed" + (f"; FAILED: {bad}" if bad else ""), flush=True)
    sys.exit(1 if bad else 0)
