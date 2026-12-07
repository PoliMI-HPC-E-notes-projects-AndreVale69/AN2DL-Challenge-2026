"""Qualification of ResGC4: numerical C4 equivariance (per module, per block, full features), output invariance,
reflection (reported only), gradients, parameter counts, checkpoint round trip, deterministic inference,
GPU memory/throughput vs Shared C4. Writes ../qualification/equivariance.json."""
import sys, json, time, io, os
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).parent))
import gcnn
from gcnn import GroupConv1x1C4, EquivariantDown, ResGC4Block, ResGC4Net, GroupConvC4, LiftC4
O = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(gcnn.ROOT / 'src/x58/wave4'))


def act(f, r):  # T_r f[g,u] = f[g-r, R_-r u]  (torch.rot90 with k=r on spatial dims, roll orientation axis)
    return torch.rot90(torch.roll(f, r, dims=1), r, (-2, -1))


def main():
    torch.manual_seed(8); torch.set_num_threads(4); torch.set_default_dtype(torch.float64)
    res = {}
    x = torch.randn(2, 3, 64, 64); f = torch.randn(2, 4, 5, 32, 32)
    mods = {'lift': LiftC4(3, 6), 'gconv3': GroupConvC4(5, 7), 'gconv1x1': GroupConv1x1C4(5, 7),
            'down_max': EquivariantDown('max'), 'down_maxblur': EquivariantDown('maxblur'),
            'block_proj_maxblur': ResGC4Block(5, 7, 'maxblur'), 'block_id_max': ResGC4Block(5, 5, 'max')}
    for n, m in mods.items():
        m.eval(); inp = x if n == 'lift' else f
        with torch.no_grad():
            ref = m(inp)
            err = max(float((m(torch.rot90(inp, r, (-2, -1)) if n == 'lift' else act(inp, r)) - act(ref, r)).abs().max()) for r in range(4))
        res[n] = dict(equivariance_max_abs=err); assert err < 1e-10, (n, err)
    # A 3-tap stride-2 blur (the naive variant) is NOT exactly equivariant on even grids: documented negative control.
    k3 = torch.tensor([1., 2., 1.]); k3 = (torch.outer(k3, k3) / 16)[None, None]
    naive = lambda z: F.conv2d(z.reshape(-1, 1, 32, 32), k3, stride=2, padding=1).reshape(2, 4, 5, 16, 16)
    res['negative_control_3tap_stride2_blur'] = dict(equivariance_max_abs=max(float((naive(act(f, r)) - act(naive(f), r)).abs().max()) for r in range(1, 4)))
    # 1x1 group conv is consistent with GroupConvC4 when only the 3x3 centre tap is non-zero.
    g3 = GroupConvC4(5, 7); g1 = GroupConv1x1C4(5, 7)
    with torch.no_grad():
        g3.weight.zero_(); g3.weight[..., 1, 1] = g1.weight
        res['gconv1x1_matches_centre_tap_gconv3'] = float((g3(f) - g1(f)).abs().max())
    assert res['gconv1x1_matches_centre_tap_gconv3'] < 1e-12
    for arch in ('resgc4', 'resgc4_max'):
        torch.manual_seed(43); m = gcnn.make(arch); m.eval(); xi = torch.randn(3, 3, 128, 128)
        with torch.no_grad():
            fe = m.features(xi); out = m(xi)
            feq = max(float((m.features(torch.rot90(xi, r, (-2, -1))) - act(fe, r)).abs().max()) for r in range(4))
            inv = max(float((m(torch.rot90(xi, r, (-2, -1))) - out).abs().max()) for r in range(4))
            refl = float((m(xi.flip(-1)) - out).abs().max())
            again = float((m(xi) - out).abs().max())
        buf = io.BytesIO(); torch.save(m.state_dict(), buf); buf.seek(0)
        m2 = gcnn.make(arch); m2.load_state_dict(torch.load(buf, weights_only=True)); m2.eval()
        with torch.no_grad():
            rt = float((m2(xi) - out).abs().max())
        m.train(); loss = F.cross_entropy(m(xi), torch.tensor([0, 7, 3])); loss.backward()
        grads = all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in m.parameters())
        n = sum(p.numel() for p in m.parameters())
        res[arch] = dict(parameters=n, feature_equivariance_max_abs_fp64=feq, output_rotation_max_abs_fp64=inv,
                         reflection_output_max_abs_fp64_reported_not_required=refl, repeat_inference_max_abs=again,
                         checkpoint_round_trip_max_abs=rt, all_gradients_finite_nonzero=bool(grads), feature_shape=list(fe.shape))
        assert feq < 1e-9 and inv < 1e-9 and again == 0 and rt == 0 and grads, res[arch]
    torch.set_default_dtype(torch.float32)
    # FP32 rotation error of the actual training precision
    torch.manual_seed(43); m = gcnn.make('resgc4').eval(); xi = torch.randn(4, 3, 128, 128)
    with torch.no_grad():
        q = m(xi).softmax(1); res['resgc4_fp32_rotation_prob_max_abs'] = max(float((m(torch.rot90(xi, r, (-2, -1))).softmax(1) - q).abs().max()) for r in range(4))
    assert res['resgc4_fp32_rotation_prob_max_abs'] < 1e-5
    if torch.cuda.is_available():
        from train_strict import model as w4model
        dev = torch.device('cuda'); gpu = {}
        for arch in ('shared_c4', 'resgc4', 'resgc4_max'):
            torch.manual_seed(43); m = (w4model('baseline') if arch == 'shared_c4' else gcnn.make(arch)).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=1e-4); xb = torch.randn(64, 3, 128, 128); yb = torch.randint(0, 10, (64,))
            torch.cuda.reset_peak_memory_stats(); ts = []
            for it in range(4):
                torch.cuda.synchronize(); t = time.perf_counter(); opt.zero_grad()
                for k in range(0, 64, 16):
                    l = F.cross_entropy(m(xb[k:k + 16].to(dev)), yb[k:k + 16].to(dev), label_smoothing=.1); (l / 4).backward()
                opt.step(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
            m.eval()
            with torch.no_grad():
                a = xb[:16].to(dev); p1 = m(a).softmax(1); p2 = m(a).softmax(1)
                gdelta = max(float((m(torch.rot90(a, r, (-2, -1))).softmax(1) - p1).abs().max()) for r in range(4))
                torch.cuda.synchronize(); t = time.perf_counter()
                for k in range(0, 512, 16): m(torch.randn(16, 3, 128, 128, device=dev))
                torch.cuda.synchronize(); inf = 512 / (time.perf_counter() - t)
            gpu[arch] = dict(parameters=sum(p.numel() for p in m.parameters()), train_img_s=64 / min(ts[1:]), infer_img_s=inf,
                             peak_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20, peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20,
                             gpu_rotation_prob_max_abs=gdelta, gpu_repeat_inference_max_abs=float((p1 - p2).abs().max()))
            del m, opt; torch.cuda.empty_cache()
        res['gpu'] = gpu
    (O / 'qualification').mkdir(exist_ok=True)
    (O / 'qualification/equivariance.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
