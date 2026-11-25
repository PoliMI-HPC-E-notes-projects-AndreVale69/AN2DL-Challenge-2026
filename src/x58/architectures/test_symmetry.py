"""Numerical C4 action checks on synthetic inputs, including internal features."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models import SmallCNN
from symmetry import C4CNN,SharedViewCNN,ResidualCNN

def main():
    torch.manual_seed(42); torch.set_num_threads(2); x=torch.randn(2,3,32,32)
    models={'residual':ResidualCNN(),'shared_c4':SharedViewCNN(SmallCNN().features),'shared_d4':SharedViewCNN(SmallCNN().features,views=8),'group_c4':C4CNN()}
    for name,m in models.items():
        m.eval()
        with torch.no_grad():
            ref=m(x); diffs=[(m(torch.rot90(x,r,(-2,-1)))-ref).abs().max().item() for r in range(4)]
            refl=(m(x.flip(-1))-ref).abs().max().item(); print(name,sum(p.numel() for p in m.parameters()),'rotation_max_abs',max(diffs),'reflection_max_abs',refl)
            if name!='residual': assert max(diffs)<1e-5
            if name=='shared_d4': assert refl<1e-5
            if name=='group_c4':
                f=m.features(x)
                for r in range(4):
                    exp=torch.rot90(torch.roll(f,r,dims=1),r,(-2,-1)); got=m.features(torch.rot90(x,r,(-2,-1))); err=(exp-got).abs().max().item(); print('feature_equivariance',r,err); assert err<1e-5
        m.train(); loss=m(x).square().mean(); loss.backward(); assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
if __name__=='__main__': main()
