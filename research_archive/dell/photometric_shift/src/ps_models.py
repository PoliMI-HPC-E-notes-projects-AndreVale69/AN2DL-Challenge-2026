"""Read-only loaders for existing fold-4 checkpoints (trained on clean folds 1-3).

All three models are evaluated on the 603 clean fold-4 development images only.
Checkpoints and source code are read, never modified.
  dell : EfficientNetV2-S (ImageNet, timm) final stage + MLP head, D4 view training (DELL-W7-003-control)
  hp   : DINOv2 ViT-B/14 (general purpose), last two blocks + linear head (HP-W3-011 b2 cls)
  x58  : from-scratch shared-C4 CNN, per-image sky/noise normalisation + asinh (X58 shared seed43)
Run with PYTHONPATH=outputs/runs/dell/direct_deps (isolated timm/torchvision used by Dell runs).
"""
import sys, json
from pathlib import Path
import numpy as np, torch
from torch import nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[5]
CONS = ROOT.parent / 'AN2DL-Challenge-2026-consolidation/src'
DEV = 'xpu' if torch.xpu.is_available() else 'cpu'
CKPT = dict(
    dell=ROOT / 'outputs/runs/dell/wave7/runs/DELL-W7-003-control_fold4_seed42/final.pt',
    hp=ROOT / 'outputs/runs/hp/received_wave3_final_20261125/train/HP-W3-011_b2_cls_fold4_seed42/final.pt',
    x58=ROOT / 'outputs/runs/x58/received_wave3_seed43_20261126/prior_fold4/seed43/last.pt')
REF = dict(
    dell=ROOT / 'outputs/runs/dell/wave7/runs/DELL-W7-003-control_fold4_seed42/predictions.csv',
    hp=ROOT / 'outputs/runs/hp/received_wave3_final_20261125/train/HP-W3-011_b2_cls_fold4_seed42/probabilities.csv',
    x58=ROOT / 'outputs/runs/x58/received_wave3_seed43_20261126/prior_fold4/seed43/fixed/ordinary.csv')

def resize224(img, mean, std):
    a = np.asarray(Image.fromarray(img).resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255.
    return torch.from_numpy(((a - mean) / std).transpose(2, 0, 1).copy())

class Dell(nn.Module):
    views = 'c4'
    def __init__(self, train_state=None, head_state=None):
        super().__init__()
        import timm
        from safetensors.torch import load_file
        W = ROOT / 'outputs/runs/dell/direct_weights'
        cfg = json.loads((W / 'tf_efficientnetv2_s.in1k.config.json').read_text())['pretrained_cfg']
        self.mean = np.array(cfg['mean'], np.float32); self.std = np.array(cfg['std'], np.float32)
        m = timm.create_model('tf_efficientnetv2_s.in1k', pretrained=False)
        m.load_state_dict(load_file(W / 'tf_efficientnetv2_s.in1k.safetensors'), strict=True); m.reset_classifier(0)
        self.m = m.eval()
        self.h = nn.Sequential(nn.Linear(1280, 128), nn.GELU(), nn.Dropout(.3), nn.Linear(128, 10))
        if train_state is None:
            ck = torch.load(CKPT['dell'], map_location='cpu', weights_only=True)
            train_state, head_state = ck['state'], ck['head']
        named = dict(self.m.named_parameters())
        with torch.no_grad():
            for k, v in train_state.items(): named[k].copy_(v)
        self.h.load_state_dict(head_state)
    def prep(self, img): return resize224(img, self.mean, self.std)
    def forward(self, x): return self.h(F.layer_norm(self.m(x), (1280,)))

class HP(nn.Module):
    views = 'c4'
    def __init__(self):
        super().__init__()
        V = ROOT / 'outputs/runs/dell/wave6/teacher_vendor/outputs/runs/hp/vendor'
        sys.path.insert(0, str(V / 'dinov2'))
        from dinov2.hub import backbones
        m = backbones.dinov2_vitb14(pretrained=False)
        m.load_state_dict(torch.load(V / 'dinov2_vitb14_pretrain.pth', map_location='cpu', weights_only=True), strict=True)
        self.model = m.eval()
        self.head = nn.Sequential(nn.LayerNorm(768, elementwise_affine=False), nn.Dropout(.1), nn.Linear(768, 10))
        st = torch.load(CKPT['hp'], map_location='cpu', weights_only=True)['state']
        named = dict(self.named_parameters())
        with torch.no_grad():
            for k, v in st.items(): named[k].copy_(v)
        self.mean = np.array([.485, .456, .406], np.float32); self.std = np.array([.229, .224, .225], np.float32)
    def prep(self, img): return resize224(img, self.mean, self.std)
    def forward(self, x):
        # The fused XPU SDPA primitive fails for this model (see wave6 teacher_fold4_failed_xpu_sdpa);
        # use the PyTorch math backend, as the Dell Wave6 teacher extraction did.
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.MATH):
            return self.head(self.model.forward_features(x)['x_norm_clstoken'])

class X58(nn.Module):
    views = 'ordinary'  # shared-C4 encoder pools the four rotations internally
    def __init__(self):
        super().__init__()
        for p in (CONS, CONS / 'x58', CONS / 'x58/architectures'):
            sys.path.insert(0, str(p))
        import galaxy_features as gf; self.gf = gf
        from run_variant import factory
        self.net = factory('multiview')
        ck = torch.load(CKPT['x58'], map_location='cpu', weights_only=False)
        self.net.load_state_dict(ck['model']); self.net.eval()
    def prep(self, img):
        z = self.gf.asinh_stretch(self.gf.normalise(img, mode='noise'), 3.).astype(np.float32)
        z = z.reshape(128, 2, 128, 2, 3).mean((1, 3))
        return torch.from_numpy(z.transpose(2, 0, 1).copy())
    def forward(self, x): return self.net(x)

def build(name):
    return {'dell': Dell, 'hp': HP, 'x58': X58}[name]().to(DEV).eval()

@torch.inference_mode()
def predict(model, imgs, views=None, bs=32):
    """imgs: list/array of uint8 256x256x3 -> probabilities (N,10), view-averaged."""
    views = views or model.views
    ks = {'ordinary': [(0, False)], 'c4': [(k, False) for k in range(4)], 'd4': [(k, f) for k in range(4) for f in (False, True)]}[views]
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.stack([model.prep(np.asarray(im)) for im in imgs[i:i + bs]]).to(DEV)
        p = 0
        for k, f in ks:
            z = torch.rot90(x, k, (2, 3)); z = torch.flip(z, (3,)) if f else z
            p = p + model(z).float().softmax(1)
        out.append((p / len(ks)).cpu().numpy())
    return np.concatenate(out)
