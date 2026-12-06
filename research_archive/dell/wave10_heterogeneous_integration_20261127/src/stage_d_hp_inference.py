"""Stage D: HP strict-fold checkpoints -> development corruption predictions on Dell XPU.

Inference only, on each fold's own strict evaluation rows (never on its training rows).
Transforms: byte-identical ps_transforms.py shared by Dell Wave 9 and X58 Wave 5, applied to the native
256x256 uint8 image BEFORE HP preprocessing (bicubic 224, ImageNet mean/std), then C4 views, mean of softmax.
Gate: identity predictions must reproduce HP's delivered view_logits.npz for that fold.
"""
import os, sys, json, time, hashlib, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.nn.attention import sdpa_kernel, SDPBackend
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from w10common import *
sys.path.insert(0, str(DELL9 / 'src'))
import ps_transforms as T
assert sha(DELL9 / 'src/ps_transforms.py') == '772f0b5aa73ed47690384c29bc8a0616fe564c447b6b539ff8bd4e5620b6b799'

V = RUNS / 'dell/wave6/teacher_vendor/outputs/runs/hp/vendor'
WEIGHT = '0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'
COND = ['identity'] + [f'perm_{p}' for p in PERMS] + ['blur_0.7', 'blur_1.5', 'mixture_A']


def rng_for(*args):  # identical to Dell Wave 9 engine.rng_for and X58 common.seed_of
    return np.random.default_rng(int.from_bytes(hashlib.sha256('|'.join(map(str, args)).encode()).digest()[:8], 'little'))


def spec(id, cond):
    if cond == 'identity': return []
    if cond.startswith('perm_'): return [('permute', cond[5:])]
    if cond.startswith('blur_'): return [('blur', float(cond[5:]))]
    assert cond == 'mixture_A'
    r = rng_for('psB', 'mixA', id); s = []
    if r.random() < .5: s.append(('gamma', float(np.exp(r.uniform(np.log(.5), np.log(2))))))
    if r.random() < .3: s.append(('blur', float(r.uniform(.5, 1.5))))
    if r.random() < .3: s.append(('saturation', float(np.exp(r.uniform(np.log(.5), np.log(2))))))
    if r.random() < .5: s.append(('permute', PERMS[r.integers(5)]))
    return s


MEAN = np.array([.485, .456, .406], np.float32); STD = np.array([.229, .224, .225], np.float32)
def image(id, cond):
    with Image.open(ROOT / 'data/train' / f'{id}.png') as im:
        a = np.asarray(im.convert('RGB')); assert a.shape == (256, 256, 3)
    s = spec(id, cond)
    if s: a = T.apply(a, s)
    x = np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255
    return torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1).copy())


class HPNet(nn.Module):
    def __init__(self, m):
        super().__init__(); self.model = m
        self.head = nn.Sequential(nn.LayerNorm(768, elementwise_affine=False), nn.Dropout(.1), nn.Linear(768, 10))
    def forward(self, x):
        with sdpa_kernel(SDPBackend.MATH):
            return self.head(self.model.forward_features(x)['x_norm_clstoken'])


def build(exp, fold, dev):
    sys.path.insert(0, str(V / 'dinov2'))
    from dinov2.hub.backbones import dinov2_vitb14
    assert sha(V / 'dinov2_vitb14_pretrain.pth') == WEIGHT
    m = dinov2_vitb14(pretrained=False)
    m.load_state_dict(torch.load(V / 'dinov2_vitb14_pretrain.pth', map_location='cpu', weights_only=True), strict=True)
    net = HPNet(m)
    cp = HP5 / 'train' / exp / f'fold{fold}' / 'final.pt'
    ck = torch.load(cp, map_location='cpu', weights_only=True)
    assert ck['epoch'] == 20 and ck['config']['pretrained']['checkpoint_sha256'] == WEIGHT and ck['config']['spec']['pooling'] == 'cls'
    names = dict(net.named_parameters()); assert set(ck['state']) <= set(names), set(ck['state']) - set(names)
    with torch.no_grad():
        for k, v in ck['state'].items(): names[k].copy_(v)
    return net.to(dev).eval().requires_grad_(False), sha(cp)


def softmax(a): a = a - a.max(-1, keepdims=True); e = np.exp(a); return e / e.sum(-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--exp', default='six_block'); ap.add_argument('--folds', default='1,2,3,4')
    ap.add_argument('--conds', default=','.join(COND)); ap.add_argument('--batch', type=int, default=16); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    dev = torch.device('xpu' if torch.xpu.is_available() else 'cpu'); torch.manual_seed(0)
    m = manifest(); out = W / 'robustness_results/hp_inference' / a.exp; out.mkdir(parents=True, exist_ok=True)
    for fold in map(int, a.folds.split(',')):
        va = m[m.fold == fold].reset_index(drop=True)
        if a.limit: va = va.iloc[:a.limit]
        ref = np.load(HP5 / 'train' / a.exp / f'fold{fold}' / 'view_logits.npz')
        assert list(ref['ids'][:len(va)]) == list(va.id), 'view-logit id order'
        net, cpsha = None, None
        for cond in a.conds.split(','):
            f = out / f'fold{fold}_{cond}.npz'
            if f.exists() and not a.limit: continue
            if net is None: net, cpsha = build(a.exp, fold, dev)
            t = time.perf_counter(); L = np.zeros((len(va), 4, 10), np.float32)
            with torch.inference_mode():
                for j in range(0, len(va), a.batch):
                    x = torch.stack([image(i, cond) for i in va.id.iloc[j:j + a.batch]]).to(dev)
                    L[j:j + len(x)] = np.stack([net(torch.rot90(x, v, (-2, -1))).float().cpu().numpy() for v in range(4)], 1)
            sec = time.perf_counter() - t
            info = dict(exp=a.exp, fold=fold, cond=cond, n=len(va), seconds=sec, device=str(dev), checkpoint_sha256=cpsha, attention='SDPA math')
            if cond == 'identity':
                d = float(np.abs(L - ref['logits'][:len(va)]).max())
                pa = softmax(L.astype(np.float64)).mean(1); pr = softmax(ref['logits'][:len(va)].astype(np.float64)).mean(1)
                info.update(identity_max_abs_logit_delta=d, identity_argmax_agreement=float((pa.argmax(1) == pr.argmax(1)).mean()),
                            identity_max_abs_prob_delta=float(np.abs(pa - pr).max()))
                print('IDENTITY GATE', info, flush=True)
                assert info['identity_argmax_agreement'] == 1.0 and info['identity_max_abs_prob_delta'] < 1e-3, 'identity replay failed'
            if a.limit: print('SMOKE', info); continue
            np.savez(f.with_suffix('.tmp.npz'), ids=va.id.to_numpy(str), logits=L); f.with_suffix('.tmp.npz').replace(f)
            dump(f.with_suffix('.json'), info); print('DONE', fold, cond, round(sec, 1), flush=True)
        del net
        if dev.type == 'xpu': torch.xpu.empty_cache()


if __name__ == '__main__':
    main()
