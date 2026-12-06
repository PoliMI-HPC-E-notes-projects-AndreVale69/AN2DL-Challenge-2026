"""Parity: test-inference path (test_infer_lp.Net/d4/batching) reproduces saved OOF fold1 probabilities for a run dir."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("LPT_TEST", "/nonexistent")
import test_infer_lp as T
from dms_train import k11_view
rd = Path(sys.argv[1]); IMG = Path(os.environ["DMS_IMG"])
oof = pd.read_csv(rd / "fold1.csv").head(96)
X = np.stack([k11_view(np.asarray(Image.open(IMG / f"{i}.png").convert("RGB"))) for i in oof.id])
DEV = torch.device("xpu" if torch.xpu.is_available() else "cuda"); AC = dict(device_type=DEV.type, dtype=torch.bfloat16 if DEV.type == "xpu" else torch.float16)
sys.path.insert(0, os.environ["LPT_BUNDLE"]); from hp_convnext import ConvNeXtTiny
from torch import nn
class Net(nn.Module):
    def __init__(self):
        super().__init__(); b = ConvNeXtTiny((3, 3, 9, 3), (96, 192, 384, 768)); self.stem, self.stages, self.head_norm = b.stem, b.stages, b.head.norm
        self.head = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 10))
    def forward(self, x):
        x = self.stages[3](self.stages[2](self.stages[1](self.stages[0](self.stem(x))))); return self.head(self.head_norm(x.mean((2, 3), keepdim=True)).flatten(1))
net = Net(); print(net.load_state_dict(torch.load(rd / "fold1_model.pt", map_location="cpu"), strict=False)); net.to(DEV).eval()
MEAN = torch.tensor((0.485, 0.456, 0.406), device=DEV)[None, :, None, None]; STD = torch.tensor((0.229, 0.224, 0.225), device=DEV)[None, :, None, None]
P = np.zeros((len(X), 10))
with torch.inference_mode(), torch.autocast(**AC):
    for j in range(0, len(X), 32):
        x = (torch.from_numpy(X[j:j + 32]).to(DEV).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
        for v in range(8): sh, fl = (v % 4) * 56, v >= 4; z = torch.roll(x, sh, 3); z = torch.flip(z, (3,)) if fl else z; P[j:j + len(x)] += F.softmax(net(z).float(), 1).cpu().numpy() / 8
Q = oof[[f"p{i}" for i in range(10)]].to_numpy()
print("max abs diff", np.abs(P - Q).max(), "argmax agree", (P.argmax(1) == Q.argmax(1)).mean())
