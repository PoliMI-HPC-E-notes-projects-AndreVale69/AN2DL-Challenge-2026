"""Parity: our SiglipVision port vs transformers SiglipVisionModel on 8 real training images (fp32, CPU).
Run only in the throwaway venv ~/an2dl_siglip/.parity-venv (never the locked training env)."""
import os, sys, glob, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from siglip_vit import SiglipVision, load_vision_state
from transformers import SiglipVisionModel, AutoImageProcessor

V = os.path.expanduser("~/an2dl_siglip/vendor")
ours = SiglipVision().eval(); print(ours.load_state_dict(load_vision_state(f"{V}/model.safetensors"), strict=True))
ref = SiglipVisionModel.from_pretrained(V, torch_dtype=torch.float32).eval()
proc = AutoImageProcessor.from_pretrained(V)
files = sorted(glob.glob(os.path.expanduser("~/hp6dell/data/train/*.png")))[:8]
ims = [Image.open(f).convert("RGB") for f in files]
x = proc(images=ims, return_tensors="pt")["pixel_values"]
# our own preprocessing (bilinear 224, (x/255-.5)/.5) must match the processor too
mine = torch.from_numpy(np.stack([(np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR), np.float32) / 255 - .5) / .5 for im in ims]).transpose(0, 3, 1, 2))
print("preproc max abs", float((mine - x).abs().max()))
with torch.no_grad():
    a = ours(x); b = ref(pixel_values=x).pooler_output; t = ref(pixel_values=x).last_hidden_state
    zt = ours.post_layernorm(ours.tokens(x))
print("pooled max abs", float((a - b).abs().max()), "scale", float(b.abs().mean()))
print("tokens max abs", float((zt - t).abs().max()))
assert float((a - b).abs().max()) < 1e-3 and float((zt - t).abs().max()) < 1e-3
print("PARITY OK")
