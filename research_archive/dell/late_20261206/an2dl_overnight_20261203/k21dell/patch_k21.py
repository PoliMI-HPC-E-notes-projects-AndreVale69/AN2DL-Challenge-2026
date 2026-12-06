"""Make dell_k21.py from the exact Kaggle k21 kernel source (Priority 2 local fallback, 2026-12-04 ~10:50 CET).
Changes (all listed, everything else byte-identical to k21 v2 training/eval code):
  1. device: Intel XPU instead of TPU/XLA; autocast bf16 on XPU (k21 uses bf16 autocast on TPU); mark_step -> no-op; no xm rng.
  2. paths: Dell copies of the same inputs (~/hp6dell vendor DINOv2 package + weights (sha asserted), strict_development.csv, train PNGs).
  3. thermal: the unchanged Dell governor (dell_lpr.py ThermalGovernor, 90 C hard limit) is stepped after every update.
  4. jobs: arms ctl and llrd only, seed 42, interleaved (ctl f1, llrd f1, ctl f2, ...); sequential single process; OOF only
     (test predictions skipped for the pilot; would be added only if llrd passes).
"""
import re, sys
src = open(sys.argv[1]).read()
def rep(a, b, n=1):
    global src
    assert src.count(a) == n, (src.count(a), a[:80]); src = src.replace(a, b)

rep('if SMOKE: dev, xm = torch.device("cpu"), None\n    else:\n        import torch_xla.core.xla_model as xm\n        dev = xm.xla_device()',
    'dev, xm = torch.device("xpu"), None\n    if False:')
rep('''    if SMOKE:
        pkg = f"{W}/dinov2_pkg"''', '''    pkg = os.path.expanduser("~/hp6dell/vendor/dinov2")
    if False:''')
rep('''    else:
        pkg = os.path.dirname(os.path.dirname(find("backbones.py"))); assert''', '''    else:
        assert''')
rep('B10 = find("dinov2_vitb14_pretrain.pth")', 'B10 = os.path.expanduser("~/hp6dell/vendor")')
rep('IMG = find("train_00000.png"); TEST = find("test_00000.png"); RO = pd.read_csv(find("test_rgb_order.csv") + "/test_rgb_order.csv")',
    'IMG = os.path.expanduser("~/hp6dell/data/train"); TEST = os.path.expanduser("~/hp6dell/data/test"); RO = pd.read_csv(os.path.expanduser("~/hp6dell/inputs/test_rgb_order.csv"))')
rep('d = pd.read_csv(find("strict_development.csv") + "/strict_development.csv")', 'd = pd.read_csv(os.path.expanduser("~/hp6dell/inputs/strict_development.csv"))')
rep('AC = dict(device_type="xla", dtype=torch.bfloat16) if not SMOKE else dict(device_type="cpu", enabled=False)', 'AC = dict(device_type="xpu", dtype=torch.bfloat16)')
rep('step = (lambda: xm.mark_step()) if not SMOKE else (lambda: None)', 'step = lambda: None')
rep('        if not SMOKE: xm.set_rng_state(seed)\n', '        torch.xpu.manual_seed_all(seed)\n')
rep('loss.backward(); nn.utils.clip_grad_norm_(params, 1.); opt.step(); sched.step(); lsum = lsum + loss.detach() * n; step()',
    'loss.backward(); nn.utils.clip_grad_norm_(params, 1.); opt.step(); sched.step(); lsum = lsum + loss.detach() * n; step(); GOV.step()')
rep('            hist.append(dict(epoch=ep + 1', '            GOV.cool(); hist.append(dict(epoch=ep + 1')
rep('backend="cpu-smoke" if SMOKE else "tpu-v5e-xla-bf16"', 'backend="dell-xpu-bf16", governor=GOV.summary()')
rep('''        print("DONE-OOF", arm, seed, f, round(time.time() - T0), flush=True)
        np.save''', '''        print("DONE-OOF", arm, seed, f, round(time.time() - T0), flush=True); del net; continue
        np.save''')
rep('if os.path.exists(f"{out}/test_fold{f}.npy"): continue', 'if os.path.exists(f"{out}/fold{f}.csv"): continue')
rep('    if index == 0: RO[["id"]].to_csv(f"{OUT}/test_ids.csv", index=False)\n', '')
rep('JOBS = [(a, s, f) for s in (42, 43, 44) for a in ARMS for f in (1, 2, 3, 4)]',
    'JOBS = [(a, s, f) for s in (42,) for f in (1, 2, 3, 4) for a in ("ctl", "llrd")]')
rep('T0 = time.time(); DEADLINE = 8.5 * 3600', 'T0 = time.time(); DEADLINE = 1e9')
rep('W = os.environ.get("KWORK", "/kaggle/working")', 'W = os.path.expanduser("~/an2dl_overnight_20261203/k21dell")')
gov = open(sys.argv[3]).read(); g0 = gov.index("class ThermalGovernor"); g1 = gov.index("\ndef main")
rep('\n\ndef job(index, nproc=8):', '\n\nimport glob\n' + gov[g0:g1] + '\n\ndef job(index, nproc=8):')
rep('    os.environ["XFORMERS_DISABLED"] = "1"\n', '    os.environ["XFORMERS_DISABLED"] = "1"; global GOV; GOV = ThermalGovernor(OUT + "/heartbeat.json")\n')
main = src.index('if __name__ == "__main__":')
src = src[:main] + 'if __name__ == "__main__":\n    os.makedirs(OUT, exist_ok=True); job(0, 1); print("QUEUE DONE", flush=True)\n'
open(sys.argv[2], "w").write(src); print("ok")
