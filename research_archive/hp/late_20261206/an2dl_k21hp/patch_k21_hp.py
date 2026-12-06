"""Make hp_k21.py from the exact Kaggle k21 kernel source (sha e951e656...) for the HP GTX 1050 (2026-12-04 ~13:50 CET).
Purpose: k21 matched control (ctl = HP6 recipe) seed 42 in CUDA FP32, the deployed HP6's own precision, to separate
"k21 code path" from "Dell XPU bf16 draw" for the +0.0043 Dell-ctl result. Changes (everything else identical to k21):
  1. device CUDA, autocast disabled (FP32); mark_step -> no-op; torch.cuda seed instead of xm rng.
  2. batch 32 computed as 2 micro-batches of 16 with gradient accumulation (4 GiB GPU; production HP6 does the same);
     the loss of each micro-batch is divided by the full batch n, so the update is the same sum as k21.
  3. paths: HP copies of the same inputs (weights sha asserted by k21, strict_development.csv sha 2bca20c6.. = Dell's).
  4. thermal governor: same thresholds as Dell (>=90 C hard pause to 80, >=86 C pause to 80, proportional sleep from 80 C),
     reading hwmon + nvidia-smi GPU temperature.
  5. jobs: ctl seed 42 folds 1-4, OOF only (no test predictions).
"""
import sys
src = open(sys.argv[1]).read()
def rep(a, b, n=1):
    global src
    assert src.count(a) == n, (src.count(a), a[:80]); src = src.replace(a, b)

H = "/home/andre/AN2DL-HP-foundation"
rep('if SMOKE: dev, xm = torch.device("cpu"), None\n    else:\n        import torch_xla.core.xla_model as xm\n        dev = xm.xla_device()',
    'dev, xm = torch.device("cuda"), None\n    if False:')
rep('''    if SMOKE:
        pkg = f"{W}/dinov2_pkg"''', f'''    pkg = "{H}/outputs/runs/hp/vendor/dinov2"
    if False:''')
rep('''    else:
        pkg = os.path.dirname(os.path.dirname(find("backbones.py"))); assert''', '''    else:
        assert''')
rep('B10 = find("dinov2_vitb14_pretrain.pth")', f'B10 = "{H}/outputs/runs/hp/vendor"')
rep('IMG = find("train_00000.png"); TEST = find("test_00000.png"); RO = pd.read_csv(find("test_rgb_order.csv") + "/test_rgb_order.csv")',
    f'IMG = "{H}/data/train"; TEST = "{H}/data/test"; RO = pd.read_csv("{H}/outputs/runs/hp/kaggle_d2arms_20261130/bundle7/test_rgb_order.csv")')
rep('d = pd.read_csv(find("strict_development.csv") + "/strict_development.csv")', f'd = pd.read_csv("{H}/outputs/runs/hp/wave5/strict_development.csv")')
rep('AC = dict(device_type="xla", dtype=torch.bfloat16) if not SMOKE else dict(device_type="cpu", enabled=False)', 'AC = dict(device_type="cuda", enabled=False)')
rep('step = (lambda: xm.mark_step()) if not SMOKE else (lambda: None)', 'step = lambda: None')
rep('        if not SMOKE: xm.set_rng_state(seed)\n', '        torch.cuda.manual_seed_all(seed)\n')
rep('''                with torch.autocast(**AC): logits = net(xb)
                loss = (F.cross_entropy(logits.float(), yb, reduction="none", label_smoothing=ls) * wb).sum() / n
                loss.backward(); nn.utils.clip_grad_norm_(params, 1.); opt.step(); sched.step(); lsum = lsum + loss.detach() * n; step()''',
'''                loss = torch.zeros((), device=dev)
                for q in range(0, bs, 16):
                    with torch.autocast(**AC): logits = net(xb[q:q + 16])
                    lq = (F.cross_entropy(logits.float(), yb[q:q + 16], reduction="none", label_smoothing=ls) * wb[q:q + 16]).sum() / n
                    lq.backward(); loss = loss + lq.detach()
                nn.utils.clip_grad_norm_(params, 1.); opt.step(); sched.step(); lsum = lsum + loss.detach() * n; step(); GOV.step()''')
rep('            hist.append(dict(epoch=ep + 1', '            GOV.cool(); hist.append(dict(epoch=ep + 1')
rep('backend="cpu-smoke" if SMOKE else "tpu-v5e-xla-bf16"', 'backend="hp-gtx1050-cuda-fp32-accum2x16", governor=GOV.summary()')
rep('''        print("DONE-OOF", arm, seed, f, round(time.time() - T0), flush=True)
        np.save''', '''        print("DONE-OOF", arm, seed, f, round(time.time() - T0), flush=True); del net; torch.cuda.empty_cache(); continue
        np.save''')
rep('if os.path.exists(f"{out}/test_fold{f}.npy"): continue', 'if os.path.exists(f"{out}/fold{f}.csv"): continue')
rep('    if index == 0: RO[["id"]].to_csv(f"{OUT}/test_ids.csv", index=False)\n', '')
rep('JOBS = [(a, s, f) for s in (42, 43, 44) for a in ARMS for f in (1, 2, 3, 4)]', 'JOBS = [("ctl", 42, f) for f in (1, 2, 3, 4)]')
rep('T0 = time.time(); DEADLINE = 8.5 * 3600', 'T0 = time.time(); DEADLINE = 1e9')
rep('W = os.environ.get("KWORK", "/kaggle/working")', 'W = os.environ.get("K21HP_W", "/home/andre/an2dl_k21hp")')
rep('''        return ((x - MEAN) / STD).transpose(2, 0, 1)
''', '''        return ((x - MEAN) / STD).transpose(2, 0, 1)

    # Throughput/thermal fix (2026-12-04 14:30): memoise the deterministic (no-augmentation) preprocessing of the training-population
    # arrays held in RAW (bit-identical tensors; arms with TrivialAugment still call the original per draw).
    _prep0 = prep; _memo = {}; _raw_ids = {id(v) for v in RAW.values()}
    def prep(a, rng=None):
        if rng is not None or id(a) not in _raw_ids: return _prep0(a, rng)
        if id(a) not in _memo: _memo[id(a)] = _prep0(a)
        return _memo[id(a)]
''')
GOV = '''
import glob, subprocess
class ThermalGovernor:  # HP policy unchanged (hp_runtime_safety.py: GPU temperature, 90 C hard limit) + extra CPU pause rule
    def __init__(self, hb): self.hb = hb; self.maxseen = 0; self.hard = 0; self.soft = 0; self.n = 0; self.cpumax = 0; self.cpupause = 0
    def cpu(self):
        v = []
        for f in glob.glob("/sys/class/hwmon/hwmon*/temp*_input"):
            try:
                if open(f.rsplit("/", 1)[0] + "/name").read().strip() == "coretemp": v.append(int(open(f).read()) / 1000)
            except (OSError, ValueError): pass
        return max(v) if v else 0
    def temp(self):
        c = self.cpu(); self.cpumax = max(self.cpumax, c)
        if c >= 95:  # stricter than the HP policy: CPU package/core >= 95 C (crit 100) pauses until <= 85 C, not counted as a stop
            self.cpupause += 1; t0 = time.time()
            while self.cpu() > 85:
                assert time.time() - t0 < 1800, "THERMAL_STOP: CPU cannot cool in 30 min"; time.sleep(3)
        t = float(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.split()[0])
        self.maxseen = max(self.maxseen, t); return t
    def _wait(self, below):
        t0 = time.time()
        while self.temp() > below:
            assert time.time() - t0 < 1800, "THERMAL_STOP: cannot cool in 30 min"; time.sleep(5)
    def step(self):
        self.n += 1; t = self.temp()
        if t >= 90:
            self.hard += 1; print("THERMAL hard limit", t, flush=True); assert self.hard <= 3, "THERMAL_STOP: repeated hard-limit events"; self._wait(80)
        elif t >= 86: self.soft += 1; self._wait(80)
        elif t >= 80: time.sleep((t - 79) * .15)
        if self.n % 10 == 0: json.dump(dict(at=time.time(), temp=t, max=self.maxseen, hard=self.hard, soft=self.soft), open(self.hb, "w")) if False else json.dump(dict(at=time.time(), gpu=t, gpu_max=self.maxseen, cpu_max=self.cpumax, cpu_pauses=self.cpupause, hard=self.hard, soft=self.soft), open(self.hb, "w"))
    def cool(self): self._wait(82)
    def summary(self): return dict(governor_gpu_max_c=self.maxseen, governor_hard_events=self.hard, governor_soft_pauses=self.soft, cpu_max_c=self.cpumax, cpu_pauses=self.cpupause)
'''
rep('\n\ndef job(index, nproc=8):', '\n' + GOV + '\n\ndef job(index, nproc=8):')
rep('    os.environ["XFORMERS_DISABLED"] = "1"\n', '    os.environ["XFORMERS_DISABLED"] = "1"; global GOV; GOV = ThermalGovernor(OUT + "/heartbeat.json"); import torch as _t; _t.set_num_threads(4)\n')
main = src.index('if __name__ == "__main__":')
src = src[:main] + 'if __name__ == "__main__":\n    os.makedirs(OUT, exist_ok=True); job(0, 1); print("QUEUE DONE", flush=True)\n'
open(sys.argv[2], "w").write(src); print("ok")
