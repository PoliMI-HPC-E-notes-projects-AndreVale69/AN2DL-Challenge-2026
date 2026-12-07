"""Fixed ImageNet ResNet-18 feature and HP6 error-complementarity screen."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from hp_foundation import load_image, sha
from hp_wave5_audit import W5, load_strict
from hp6_diagnostic_summary import compare


class BasicBlock(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs,outputs,3,stride,1,bias=False)
        self.bn1 = nn.BatchNorm2d(outputs)
        self.conv2 = nn.Conv2d(outputs,outputs,3,1,1,bias=False)
        self.bn2 = nn.BatchNorm2d(outputs)
        self.downsample = nn.Identity() if stride==1 else nn.Sequential(
            nn.Conv2d(inputs,outputs,1,stride,bias=False),nn.BatchNorm2d(outputs))

    def forward(self,x):
        z = self.bn1(self.conv1(x)).relu()
        return (self.bn2(self.conv2(z))+self.downsample(x)).relu()


def main():
    torch.set_num_threads(3)
    out = W5.parent/"hp6_architecture_diagnostic"
    # Official torchvision ImageNet-1K V1 weights, resnet18-f37072fd.pth.
    weights = out/"resnet18.pth"
    assert sha(weights)=="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    net = nn.Sequential()
    net.add_module("conv1",nn.Conv2d(3,64,7,2,3,bias=False))
    net.add_module("bn1",nn.BatchNorm2d(64))
    net.add_module("relu",nn.ReLU())
    net.add_module("maxpool",nn.MaxPool2d(3,2,1))
    inputs = 64
    for level,outputs in enumerate([64,128,256,512],1):
        stride = 1 if level==1 else 2
        net.add_module(f"layer{level}",nn.Sequential(BasicBlock(inputs,outputs,stride),BasicBlock(outputs,outputs,1)))
        inputs = outputs
    net.add_module("avgpool",nn.AdaptiveAvgPool2d(1))
    net.add_module("flatten",nn.Flatten())
    net.add_module("fc",nn.Linear(512,1000))
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
    net.fc = nn.Identity()
    net.eval()
    d = load_strict()
    embeddings = []
    with torch.inference_mode():
        for start in range(0,len(d),8):
            imgs = torch.stack([load_image(i,224) for i in d.id.iloc[start:start+8]])
            embeddings.append(torch.stack([net(imgs.rot90(v,(-2,-1))) for v in range(4)],1).numpy())
    x = np.concatenate(embeddings)
    hp = pd.read_csv(W5/"oof/six_block/probabilities.csv").set_index("id").loc[d.id]
    ref = hp[[f"p{i}" for i in range(10)]].to_numpy()
    assert np.array_equal(d.label,hp.label)
    p = np.zeros_like(ref)
    for fold in range(1,5):
        tr = d.fold.ne(fold)
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
        model.fit(x[tr].reshape(-1,512),d.label[tr].to_numpy().repeat(4))
        p[~tr] = model.predict_proba(x[~tr].reshape(-1,512)).reshape(-1,4,10).mean(1)
    np.save(out/"probabilities.npy",p)
    print("ResNet18",f1_score(d.label,p.argmax(1),average="weighted"))
    print("25% ResNet18",compare(d,.75*ref+.25*p,ref))


if __name__ == "__main__":
    main()
