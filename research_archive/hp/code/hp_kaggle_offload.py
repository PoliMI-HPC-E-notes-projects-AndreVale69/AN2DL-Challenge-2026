"""Kaggle T4 offload for the scarcity study (amendment 02). Runs on HP, CPU only.

    uv run --locked --no-sync python -u src/hp_kaggle_offload.py bundle     # build flat private-dataset bundle
    uv run --locked --no-sync python -u src/hp_kaggle_offload.py publish    # create/version the private dataset
    uv run --locked --no-sync python -u src/hp_kaggle_offload.py simulate   # local CPU dry run of the Kaggle driver
    uv run --locked --no-sync python -u src/hp_kaggle_offload.py daemon     # push / poll / download / verify loop
    uv run --locked --no-sync python -u src/hp_kaggle_offload.py status

Design: one private dataset (flat file names, sha-manifested) holds the sealed sources,
manifests, memberships, DINOv2 vendor code + pinned ViT-B/14 weights, prefix-cache
identity (metadata/ids), an HP prefix reference sample and the sha256 of every training
PNG. Each kernel (T4 x2, no internet) rebuilds the 6-block prefix with the identical
builder, verifies inputs, then trains its cells with the sealed scarcity ``run()`` (one
process per GPU, one subprocess per cell). Results are downloaded, digest-verified and
staged in OFF/verified/<cell>/ (+ <cell>.json); the HP scarcity controller is the only
process that imports them into the study (hp_wave11_scarcity.import_offloaded).
"""
import os, sys, json, time, shutil, hashlib, subprocess, argparse, fcntl, traceback, re
from pathlib import Path
SRC = Path(__file__).resolve().parent; ROOT = SRC.parent; sys.path.insert(0, str(SRC))
from hp_runtime_safety import atomic_write_json, file_sha

OUT = ROOT / "outputs/runs/hp"; SC = OUT / "wave11_scarcity_extension_20261128"
OFF = Path(os.environ.get("HP_OFFLOAD_ROOT", str(OUT / "kaggle_offload_20261129"))); OFF.mkdir(parents=True, exist_ok=True)
STATE = OFF / "state.json"; BUNDLE = OFF / "bundle"; USER = "andrevale69"; DATASET = f"{USER}/an2dl-hp-scarcity-bundle"
IMAGES = OFF / "images_bundle"; IMG_DATASET = f"{USER}/an2dl-hp-dev-images"   # competition data cannot be attached to kernels (silently dropped)
KAGGLE = [str(ROOT.parent / "AN2DL-Challenge-2026/scripts/kaggle-cli/kaggle-cli")]
CELLS_PER_BATCH = int(os.environ.get("HP_KAGGLE_BATCH", 12)); MAX_ATTEMPTS = 3; MAX_CONCURRENT = 1
REF_IDS = 16


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def jl(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


def flat(rel):
    return rel.replace("/", "__")


# ------------------------------------------------------------------------ bundle
def bundle_files():
    rels = [f"src/{p.name}" for p in sorted(SRC.glob("*.py")) if not p.name.startswith("test_")]
    rels += ["data/train.csv", "outputs/manifests/data_manifest_v1.csv", "outputs/splits/split_v1.csv", "outputs/runs/hp/wave5/strict_development.csv",
             "outputs/runs/hp/wave4/prefix_base_blocks6_224_c4/metadata.json", "outputs/runs/hp/wave4/prefix_base_blocks6_224_c4/ids.csv",
             "outputs/runs/hp/vendor/dinov2_vitb14_pretrain.pth",
             "outputs/runs/hp/wave6_robust_foundation_20261127/external/dell/src/ps_transforms.py"]   # imported by hp_wave6_train (corruption transforms)
    for n in ["protocol.json", "protocol_amendment_01.json", "protocol_amendment_02.json", "kaggle_claims.json", "logbook_20261128.txt"]:
        rels.append(f"outputs/runs/hp/wave11_scarcity_extension_20261128/{n}")
    rels += [str(p.relative_to(ROOT)) for p in sorted((SC / "memberships").rglob("*")) if p.is_file()]
    # full pinned vendor checkout incl. .git (hp_foundation.model_load verifies the revision with git rev-parse)
    rels += [str(p.relative_to(ROOT)) for p in sorted((OUT / "vendor/dinov2").rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.stat().st_size < 16 << 20]
    return rels


def bundle():
    import numpy as np, pandas as pd
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    BUNDLE.mkdir(parents=True); man = {}
    for rel in bundle_files():
        src = ROOT / rel; dst = BUNDLE / flat(rel)
        os.link(src, dst) if src.stat().st_dev == BUNDLE.stat().st_dev else shutil.copyfile(src, dst)
        man[rel] = file_sha(dst)
    # prefix reference sample (first REF_IDS strict ids that are in the dev cache)
    meta = ROOT / "outputs/runs/hp/wave4/prefix_base_blocks6_224_c4"; ids = pd.read_csv(meta / "ids.csv")
    p = np.load(meta / "prefix.npy", mmap_mode="r"); rows = list(range(0, len(ids), len(ids) // REF_IDS))[:REF_IDS]
    np.save(BUNDLE / "prefix_reference_sample.npy", np.asarray(p[rows])); pd.DataFrame(dict(row=rows, id=ids.id.iloc[rows].to_numpy())).to_csv(BUNDLE / "prefix_reference_rows.csv", index=False)
    img = pd.DataFrame(dict(id=ids.id)); img["sha256"] = [file_sha(ROOT / "data/train" / f"{i}.png") for i in ids.id]; img.to_csv(BUNDLE / "image_sha256.csv", index=False)
    for n in ("prefix_reference_sample.npy", "prefix_reference_rows.csv", "image_sha256.csv"):
        man["@" + n] = file_sha(BUNDLE / n)
    (BUNDLE / "kaggle_driver.py").write_text(DRIVER); man["@kaggle_driver.py"] = file_sha(BUNDLE / "kaggle_driver.py")
    atomic_write_json(BUNDLE / "BUNDLE_MANIFEST.json", dict(created=now(), files=man, flat="relative path with '/' -> '__'; '@' entries live at bundle root"))
    atomic_write_json(BUNDLE / "dataset-metadata.json", dict(title="an2dl-hp-scarcity-bundle", id=DATASET, licenses=[dict(name="other")]))
    print("BUNDLE", len(man), "files", sum(f.stat().st_size for f in BUNDLE.iterdir()) / 2**20, "MiB", flush=True)


def images():
    """Private copy of exactly the 2,382 development-fold (1-4) training PNGs used by the
    study; fold 0 and test images are never included. Hardlinks, no re-encoding."""
    import pandas as pd
    ids = pd.read_csv(ROOT / "outputs/runs/hp/wave4/prefix_base_blocks6_224_c4/ids.csv"); assert set(ids.fold) == {1, 2, 3, 4} and len(ids) == 2382
    if IMAGES.exists():
        shutil.rmtree(IMAGES)
    IMAGES.mkdir(parents=True)
    import tarfile   # one uncompressed tar (Kaggle rejected a 2,382-file dataset); members are byte-identical PNGs
    with tarfile.open(IMAGES / "dev_train_images.tar", "w", format=tarfile.PAX_FORMAT) as t:
        for i in ids.id:
            t.add(ROOT / "data/train" / f"{i}.png", arcname=f"train/{i}.png")
    atomic_write_json(IMAGES / "dataset-metadata.json", dict(title="an2dl-hp-dev-images", id=IMG_DATASET, licenses=[dict(name="other")]))
    print("IMAGES", len(ids), (IMAGES / "dev_train_images.tar").stat().st_size / 2**20, "MiB", file_sha(IMAGES / "dev_train_images.tar"), flush=True)


def kaggle(*args, timeout=1800):
    x = subprocess.run(KAGGLE + list(args), capture_output=True, text=True, timeout=timeout)
    return x.returncode, (x.stdout + x.stderr).strip()


def publish(which="bundle"):
    ds, d = (DATASET, BUNDLE) if which == "bundle" else (IMG_DATASET, IMAGES)
    rc, out = kaggle("datasets", "status", ds, timeout=120)
    if rc == 0 and "ready" in out.lower():
        rc, out = kaggle("datasets", "version", "-p", str(d), "-m", f"{which} {now()}", timeout=7200)
    else:
        rc, out = kaggle("datasets", "create", "-p", str(d), timeout=7200)
    print(rc, out[-1000:], flush=True); return rc


# ------------------------------------------------------------------------ driver (runs on Kaggle)
DRIVER = r'''
import os, sys, json, time, hashlib, shutil, subprocess, glob, platform
T0 = time.time(); WORK = "/kaggle/working"; REPO = "/tmp/repo"; SESSION_LIMIT_S = float(os.environ.get("SESSION_LIMIT_S", 10.5 * 3600))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def find(name):
    for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
        if name in files: return root
    raise SystemExit("missing " + name)
B = find("BUNDLE_MANIFEST.json"); man = json.load(open(B + "/BUNDLE_MANIFEST.json"))["files"]; cells = json.load(open(os.environ.get("CELLS", "cells.json")))
comp = None
for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
    if "dev_train_images.tar" in files:
        import tarfile
        with tarfile.open(os.path.join(root, "dev_train_images.tar")) as t:
            assert all(m.isfile() and m.name.startswith("train/train_") and m.name.endswith(".png") for m in t.getmembers()); t.extractall("/tmp/devimg")
        comp = "/tmp/devimg/train"; break
    if "train_00000.png" in files and "BUNDLE_MANIFEST.json" not in files: comp = root; break
res = dict(started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), python=platform.python_version(), cells={}, comp_train=comp)
try:
    assert comp, "training images not mounted"
    import torch; res.update(torch=torch.__version__, cuda=torch.version.cuda, gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    # 1. rebuild repo layout from the flat bundle, verifying every digest
    for rel, h in man.items():
        src = B + "/" + (rel[1:] if rel.startswith("@") else rel.replace("/", "__"))
        assert sha(src) == h, "bundle digest " + rel
        if rel.startswith("@"): continue
        dst = os.path.join(REPO, rel); os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copyfile(src, dst)
    os.makedirs(REPO + "/data", exist_ok=True); os.symlink(comp, REPO + "/data/train")
    for d in ["outputs/runs/hp/wave11_data_centric_20261128", "outputs/runs/hp/campaign_w11_completion_20261129"]: os.makedirs(os.path.join(REPO, d), exist_ok=True)
    import csv
    bad = [r["id"] for r in csv.DictReader(open(B + "/image_sha256.csv")) if sha(f"{comp}/{r['id']}.png") != r["sha256"]]
    assert not bad, f"{len(bad)} training images differ from HP: {bad[:5]}"; res["images_verified"] = True
    # 2. test-set guard for this process and every child (sitecustomize audit hook)
    g = "/tmp/guard"; os.makedirs(g, exist_ok=True)
    tdir = os.path.join(os.path.dirname(os.path.realpath(comp)), "test")
    open(g + "/sitecustomize.py", "w").write("import sys,os,re\nT=%r\ndef _h(e,a):\n    if e=='open' and isinstance(a[0],str):\n        p=os.path.realpath(a[0])\n        if p.startswith(T+os.sep) or p==T or re.fullmatch(r'test_\\d+\\.png',os.path.basename(p)):\n            raise RuntimeError('COMPLIANCE: test path opened '+p)\nsys.addaudithook(_h)\n" % tdir)
    env0 = dict(os.environ, PYTHONPATH=g, PYTHONUNBUFFERED="1")
    # 3. rebuild the 6-block prefix with the identical builder, then verify against HP sample
    build = r"""
import sys,json,time,numpy as np,torch;sys.path.insert(0,'/tmp/repo/src')
from hp_wave2 import dev,backbone,prefix,DEVICE
from hp_foundation import load_image
from hp_wave3 import COLS
c='/tmp/repo/outputs/runs/hp/wave4/prefix_base_blocks6_224_c4';d=dev()[COLS].reset_index(drop=True);shape=(len(d),4,257,768)
m,_=backbone('base');m=m.to(DEVICE).eval();p=np.lib.format.open_memmap(c+'/prefix.npy',mode='w+',dtype=np.float32,shape=shape);t=time.time()
with torch.inference_mode():
    for j in range(0,len(d),16):
        x=torch.stack([load_image(i,224) for i in d.id.iloc[j:j+16]]).to(DEVICE)
        for v in range(4):
            z=prefix(m,torch.rot90(x,v,(-2,-1)),6);assert torch.isfinite(z).all();p[j:j+len(x),v]=z.cpu().numpy()
p.flush();ref=np.load(sys.argv[1]);rows=[int(r.split(',')[0]) for r in open(sys.argv[2]).read().split()[1:]]
diff=np.abs(np.asarray(p[rows])-ref);out=dict(seconds=time.time()-t,max_abs=float(diff.max()),mean_abs=float(diff.mean()),ref_max=float(np.abs(ref).max()),rows=rows)
json.dump(out,open(c+'/kaggle_rebuild.json','w'));print('PREFIX',out,flush=True);assert out['max_abs']<1e-2,'prefix mismatch vs HP reference'
"""
    x = subprocess.run([sys.executable, "-c", build, B + "/prefix_reference_sample.npy", B + "/prefix_reference_rows.csv"], env=dict(env0, CUDA_VISIBLE_DEVICES="0"), capture_output=True, text=True)
    log(x.stdout[-500:], x.stderr[-2000:]); assert x.returncode == 0, "prefix rebuild failed"
    res["prefix"] = json.load(open(REPO + "/outputs/runs/hp/wave4/prefix_base_blocks6_224_c4/kaggle_rebuild.json"))
    # 4. workers: one per GPU, one subprocess per cell, separate scarcity roots (separate resume slots)
    ngpu = max(1, torch.cuda.device_count()); queues = [cells[i::ngpu] for i in range(ngpu)]; procs = []
    src_sc = REPO + "/outputs/runs/hp/wave11_scarcity_extension_20261128"
    for g_ in range(ngpu):
        wr = f"{WORK}/w{g_}"; os.makedirs(wr, exist_ok=True)
        for n in ["protocol.json", "protocol_amendment_01.json", "protocol_amendment_02.json", "kaggle_claims.json", "logbook_20261128.txt"]: shutil.copyfile(f"{src_sc}/{n}", f"{wr}/{n}")
        shutil.copytree(f"{src_sc}/memberships", f"{wr}/memberships", dirs_exist_ok=True)
        script = "import json,os,sys,subprocess,time\nq=json.loads(sys.argv[1]);st={}\nfor c in q:\n    if time.time()-%f>%f: st[c['name']]='not_started_session_limit';continue\n    t=time.time();lg=open('%s/logs_'+c['name']+'.log','w')\n    r=subprocess.run([sys.executable,'-u','-c',\"import sys;sys.path.insert(0,'/tmp/repo/src');import hp_wave11_scarcity as s;s.run(%%r,%%d,%%d,%%d,%%d)\"%%(c['model'],c['pct'],c['draw'],c['seed'],c['fold'])],stdout=lg,stderr=subprocess.STDOUT)\n    st[c['name']]=dict(rc=r.returncode,seconds=time.time()-t);print(c['name'],st[c['name']],flush=True)\njson.dump(st,open('%s/worker_status.json','w'))\n" % (T0, SESSION_LIMIT_S, wr, wr)
        env = dict(env0, CUDA_VISIBLE_DEVICES=str(g_), HP_SCARCITY_ROOT=wr, HP_SCARCITY_SSH_LOCAL="1", HP_SCARCITY_REMOTE=f"/tmp/archive_w{g_}", HP_OFFLOAD_ROOT=f"/tmp/offload_w{g_}")
        procs.append(subprocess.Popen([sys.executable, "-u", "-c", script, json.dumps(queues[g_])], env=env, cwd=REPO + "/src"))
    for p in procs: p.wait()
    for g_ in range(ngpu):
        wr = f"{WORK}/w{g_}"; st = json.load(open(wr + "/worker_status.json"))
        for n, v in st.items():
            d = f"{wr}/runs/{n}"; ok = isinstance(v, dict) and v["rc"] == 0 and os.path.exists(d + "/complete.json") and os.path.exists(d + "/final.pt")
            res["cells"][n] = dict(status=v if not isinstance(v, dict) else ("complete" if ok else "failed"), seconds=v.get("seconds") if isinstance(v, dict) else None, gpu=g_, dir=f"w{g_}/runs/{n}",
                                   files={os.path.relpath(f, d): sha(f) for f in glob.glob(d + "/**", recursive=True) if os.path.isfile(f)} if ok else None)
        for junk in glob.glob(wr + "/active_resume.pt*"): os.remove(junk)
    res["ok"] = True
except BaseException as e:
    import traceback; res.update(ok=False, error=repr(e), traceback=traceback.format_exc()); log(traceback.format_exc())
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); res["seconds"] = time.time() - T0
json.dump(res, open(WORK + "/RESULT.json", "w"), indent=1); log("RESULT", res.get("ok"), {k: v["status"] for k, v in res["cells"].items()})
'''


# ------------------------------------------------------------------------ orchestration
def cell_spec(n):
    m = re.fullmatch(r"(ce|gce|frozen)_p(\d+)_d(\d)_s(\d+)_f(\d)_e20", n); assert m, n
    return dict(name=n, model=m[1], pct=int(m[2]), draw=int(m[3]), seed=int(m[4]), fold=int(m[5]))


def load_state():
    s = jl(STATE, None)
    if s is None:
        claims = jl(SC / "kaggle_claims.json"); assert claims, "amendment 02 claims missing"
        s = dict(created=now(), cells={n: dict(state="pending", attempts=0, role="claim") for n in claims["cells"]}, kernels={}, backoff_until=0, push_failures=0)
        for n in claims["calibration"]:
            s["cells"][n] = dict(state="pending", attempts=0, role="calibration")
    return s


def save(s):
    s["heartbeat"] = time.time(); s["updated"] = now(); atomic_write_json(STATE, s)


def push_batch(s, names):
    k = len(s["kernels"]) + len(s.get("kernels_retired", [])) + 1; slug = f"an2dl-hp-scarcity-b{k:02d}"; kd = OFF / "kernels" / slug; kd.mkdir(parents=True, exist_ok=True)
    (kd / "cells.json").write_text(json.dumps([cell_spec(n) for n in names]))
    drv = DRIVER   # the executed driver is the module constant; its digest is recorded per kernel
    atomic_write_json(kd / "driver_sha256.json", dict(sha256=hashlib.sha256(drv.encode()).hexdigest()))
    (kd / "run.py").write_text("import os,json\nCELLS=" + json.dumps([cell_spec(n) for n in names]) + "\njson.dump(CELLS,open('/kaggle/working/cells.json','w'));os.environ['CELLS']='/kaggle/working/cells.json'\n" + drv)
    atomic_write_json(kd / "kernel-metadata.json", dict(id=f"{USER}/{slug}", title=slug, code_file="run.py", language="python", kernel_type="script", is_private=True,
                                                         enable_gpu=True, enable_internet=False, dataset_sources=[DATASET, IMG_DATASET], competition_sources=[], kernel_sources=[]))
    rc, out = kaggle("kernels", "push", "-p", str(kd), "--accelerator", "NvidiaTeslaT4", timeout=600)
    print("PUSH", slug, rc, out[-400:], flush=True)
    if rc != 0 or "error" in out.lower():
        s["push_failures"] += 1; s["backoff_until"] = time.time() + min(24 * 3600, 900 * 2 ** min(s["push_failures"], 6)); s["last_push_error"] = out[-500:]; return False
    s["push_failures"] = 0; s["kernels"][slug] = dict(cells=names, pushed=now(), pushed_epoch=time.time(), status="queued")
    for n in names:
        s["cells"][n].update(state="running", kernel=slug); s["cells"][n]["attempts"] += 1
    return True


def harvest(s, slug):
    k = s["kernels"][slug]; dl = OFF / "downloads" / slug
    if dl.exists():
        shutil.rmtree(dl)
    rc, out = kaggle("kernels", "output", f"{USER}/{slug}", "-p", str(dl), timeout=7200)
    r = jl(dl / "RESULT.json")
    if rc != 0 or r is None:
        k["status"] = "harvested"; k["error"] = "no RESULT.json: " + out[-400:]
        for n in k["cells"]:      # kernel died before reporting: every cell failed this attempt (bounded retries)
            st = s["cells"][n]; st.update(state="failed" if st["attempts"] < MAX_ATTEMPTS else "failed_permanent", last_error=k["error"][-200:])
        return False
    k["result_summary"] = dict(ok=r.get("ok"), error=r.get("error"), prefix=r.get("prefix"), torch=r.get("torch"), gpus=r.get("gpus"), seconds=r.get("seconds"))
    for n in k["cells"]:
        c = r.get("cells", {}).get(n); st = s["cells"][n]
        if c and c["status"] == "complete" and c["files"]:
            d = dl / c["dir"]; good = all((d / rel).exists() and file_sha(d / rel) == h for rel, h in c["files"].items())
            if good:
                dest = OFF / ("verified" if st["role"] == "claim" else "calibration") / n
                if dest.exists():
                    shutil.rmtree(dest)
                dest.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(d), str(dest))
                atomic_write_json(dest.with_suffix(".json"), dict(cell=n, files=c["files"], kernel=f"{USER}/{slug}", accelerator="NvidiaTeslaT4", gpu_index=c["gpu"], gpus=r.get("gpus"), torch=r.get("torch"), cuda=r.get("cuda"), python=r.get("python"), prefix_rebuild=r.get("prefix"), seconds=c["seconds"], images_verified=r.get("images_verified"), downloaded=now()))
                st.update(state="verified", verified=now()); continue
        st.update(state="failed" if st["attempts"] < MAX_ATTEMPTS else "failed_permanent", last_error=(c or {}).get("status") if c else r.get("error"))
    shutil.rmtree(dl, ignore_errors=True); k["status"] = "harvested"; return True


def daemon():
    with (OFF / "daemon.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        s = load_state(); save(s)
        while True:
            if (OFF / "STOP").exists():
                print("STOP", flush=True); save(s); return
            for slug, k in s["kernels"].items():
                if k["status"] in ("harvested",):
                    continue
                rc, out = kaggle("kernels", "status", f"{USER}/{slug}", timeout=120); low = out.lower()
                if rc != 0:
                    k["last_status_error"] = out[-300:]; continue   # transient CLI/network failure: never harvest on it
                if "complete" in low:
                    harvest(s, slug)
                elif "error" in low or "cancel" in low:
                    print("KERNEL ERROR", slug, out[-300:], flush=True); harvest(s, slug)   # RESULT.json may still hold finished cells
                else:
                    k["status"] = "running" if "running" in low else k["status"]
                    k.setdefault("pushed_epoch", time.time())
                    if time.time() - k["pushed_epoch"] > 24 * 3600:   # stuck in queue/running beyond any session: count as failed attempt
                        k["status"] = "harvested"; k["error"] = "not finished 24 h after push (" + low[-80:] + ")"
                        for n in k["cells"]:
                            st = s["cells"][n]; st.update(state="failed" if st["attempts"] < MAX_ATTEMPTS else "failed_permanent", last_error=k["error"])
                save(s)
            running = [k for k in s["kernels"].values() if k["status"] in ("queued", "running")]
            todo = [n for n, c in s["cells"].items() if c["state"] in ("pending", "failed")]
            if s.get("push_failures", 0) and time.time() - s.get("first_push_failure", time.time()) > 72 * 3600:
                for n in todo:
                    s["cells"][n]["state"] = "abandoned"
                todo = []
            if todo and len(running) < MAX_CONCURRENT and time.time() >= s.get("backoff_until", 0):
                todo.sort(key=lambda n: (s["cells"][n]["role"] != "calibration", n))
                size = CELLS_PER_BATCH if any(c["state"] == "verified" for c in s["cells"].values()) else 4   # 4-cell pilot until something verified
                if not push_batch(s, todo[:size]):
                    s.setdefault("first_push_failure", time.time())
                else:
                    s.pop("first_push_failure", None)
            save(s)
            if not todo and not running:
                print("OFFLOAD DONE", {n: c["state"] for n, c in s["cells"].items()}, flush=True); s["done"] = now(); save(s); return
            time.sleep(300)


def simulate():
    """Run the driver's layout + verification + a CPU dry run of one cell's setup locally,
    mimicking /kaggle/input with symlinks; no GPU, no training."""
    import tempfile
    t = Path(tempfile.mkdtemp(prefix="kaggle_sim_", dir=str(OFF)))
    try:
        inp = t / "input"; (inp / "bundle").mkdir(parents=True); (inp / "an2dl2627").mkdir()
        for f in BUNDLE.iterdir():
            os.symlink(f, inp / "bundle" / f.name)
        os.symlink(IMAGES / "dev_train_images.tar", inp / "an2dl2627/dev_train_images.tar")
        drv = DRIVER.replace('"/tmp/devimg', f'"{t}/devimg').replace("'/tmp/devimg", f"'{t}/devimg").replace("/kaggle/input", str(inp)).replace('"/kaggle/working"', f'"{t}/working"').replace('"/tmp/repo"', f'"{t}/repo"').replace("'/tmp/repo", f"'{t}/repo").replace('"/tmp/guard"', f'"{t}/guard"').replace("/tmp/repo", f"{t}/repo")
        stop = drv.index("    # 3. rebuild"); drv = drv[:stop] + "    res['ok']=True\nexcept BaseException as e:\n    import traceback; res.update(ok=False, error=repr(e), traceback=traceback.format_exc()); log(traceback.format_exc())\nprint('SIM', res.get('ok'), res.get('error'))\n"
        (t / "working").mkdir(); (t / "cells.json").write_text("[]"); (t / "drv.py").write_text(drv)
        x = subprocess.run([sys.executable, str(t / "drv.py")], env=dict(os.environ, CELLS=str(t / "cells.json"), CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=3600)
        print(x.stdout[-1500:], x.stderr[-1500:]); assert "SIM True" in x.stdout
        # setup + cfg check of a claimed cell inside the reconstructed repo (prefix linked from HP: identity only)
        pre = t / "repo/outputs/runs/hp/wave4/prefix_base_blocks6_224_c4/prefix.npy"; os.symlink(ROOT / "outputs/runs/hp/wave4/prefix_base_blocks6_224_c4/prefix.npy", pre)
        wr = t / "w0"; wr.mkdir(); sc = t / "repo/outputs/runs/hp/wave11_scarcity_extension_20261128"
        for n in ["protocol.json", "protocol_amendment_01.json", "protocol_amendment_02.json", "kaggle_claims.json"]:
            shutil.copyfile(sc / n, wr / n)
        shutil.copytree(sc / "memberships", wr / "memberships")
        code = ("import sys;sys.path.insert(0,'%s/repo/src');import hp_wave11_scarcity as s,json;d=s.load_strict();"
                "m,get,state,restore,opt,sch,steps,frozen=s.setup('gce',1,43,d,20);import numpy as np;print('SETUP',get(np.array([0,1]),np.array([0,3])).shape);"
                "c=s.cell_cfg('gce',25,1,43,1,20,d);print('CFG',json.dumps(c,sort_keys=True))" % t)
        y = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HP_SCARCITY_ROOT=str(wr), HP_SCARCITY_SSH_LOCAL="1", PYTHONPATH=str(t / "guard")), capture_output=True, text=True, timeout=1800, cwd=str(t / "repo/src"))
        print(y.stdout[-800:], y.stderr[-800:])
        import hp_wave11_scarcity as hs
        from hp_wave5_audit import load_strict
        ref = json.dumps(hs.cell_cfg("gce", 25, 1, 43, 1, 20, load_strict()), sort_keys=True)
        line = [l for l in y.stdout.splitlines() if l.startswith("CFG ")][0][4:]
        print("SIM CONFIG IDENTICAL", line == ref); assert line == ref and "SETUP torch.Size([2, 10])" in y.stdout
    finally:
        shutil.rmtree(t, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["bundle", "images", "publish", "publish-images", "simulate", "daemon", "status"]); a = ap.parse_args()
    if a.cmd == "bundle": bundle()
    elif a.cmd == "images": images()
    elif a.cmd == "publish": sys.exit(publish())
    elif a.cmd == "publish-images": sys.exit(publish("images"))
    elif a.cmd == "simulate": simulate()
    elif a.cmd == "daemon":
        try:
            daemon()
        except BlockingIOError:
            print("daemon already running", flush=True)
    else:
        s = jl(STATE, {}); from collections import Counter
        print(json.dumps(dict(cells=Counter(c["state"] for c in s.get("cells", {}).values()), kernels={k: v["status"] for k, v in s.get("kernels", {}).items()}, heartbeat_age_s=time.time() - s.get("heartbeat", 0) if s else None), indent=1))


if __name__ == "__main__":
    main()
