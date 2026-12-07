"""Original lightweight architectures. All weights are randomly initialized.
C4 group action convention: T_r f[g,u] = f[g-r,R_-r u].
The C4 kernels use W[g,h] = R_g W_base[h-g].
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

class ResidualBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1=nn.Conv2d(cin,cout,3,padding=1,bias=False); self.bn1=nn.BatchNorm2d(cout)
        self.conv2=nn.Conv2d(cout,cout,3,padding=1,bias=False); self.bn2=nn.BatchNorm2d(cout)
        self.skip=nn.Identity() if cin==cout else nn.Sequential(nn.Conv2d(cin,cout,1,bias=False),nn.BatchNorm2d(cout))
    def forward(self,x): return F.max_pool2d(F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))+self.skip(x)),2)

class ResidualCNN(nn.Module):
    """Baseline-sized residual blocks with unchanged spatial downsampling."""
    def __init__(self,widths=(32,64,128,128)):
        super().__init__(); self.encoder=nn.Sequential(*(ResidualBlock(a,b) for a,b in zip((3,*widths[:-1]),widths))); self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(widths[-1],10))
    def forward(self,x): return self.head(self.encoder(x).mean((-2,-1)))

class SharedViewCNN(nn.Module):
    """C4 orbit pooling: each rotation is processed by the same baseline encoder.
    Pooling is over the orbit before the nonlinear classification head.
    Exact rotation invariance in eval mode, up to floating-point reduction order.
    """
    def __init__(self,encoder,channels=128,views=4):
        super().__init__(); assert views in (4,8); self.encoder=encoder; self.views=views; self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(channels,10))
    def forward(self,x):
        orbit=[torch.rot90(x,k,(-2,-1)) for k in range(4)]
        if self.views==8: orbit += [z.flip(-1) for z in orbit]
        # Batch all views so BN sees the complete orbit; memory scales with number of views.
        z=self.encoder(torch.cat(orbit,dim=0)).mean((-2,-1)).reshape(self.views,len(x),-1)
        return self.head(z.mean(0))

class LiftC4(nn.Module):
    """Z² -> Z²×C4: rotate a single learnable spatial filter into four orientations."""
    def __init__(self,cin,cout):
        super().__init__(); self.weight=nn.Parameter(torch.empty(cout,cin,3,3)); nn.init.kaiming_uniform_(self.weight,a=math.sqrt(5))
    def forward(self,x):
        w=torch.cat([torch.rot90(self.weight,g,(-2,-1)) for g in range(4)],dim=0)
        y=F.conv2d(x,w,padding=1); return y.reshape(len(x),4,self.weight.shape[0],*y.shape[-2:])

class GroupConvC4(nn.Module):
    """G -> G cross-correlation; learned filters indexed by relative orientation.
    Input and output are B×4×C×H×W. Weight expansion has no independent
    parameters for absolute orientation. One dense conv implements all pairs.
    """
    def __init__(self,cin,cout):
        super().__init__(); self.weight=nn.Parameter(torch.empty(cout,4,cin,3,3)); nn.init.kaiming_uniform_(self.weight,a=math.sqrt(5))
    def forward(self,x):
        b,_,c,h,w=x.shape; kernels=[]
        for g in range(4):
            # h' index is (h'-g) mod 4; spatial kernel is rotated by g.
            wg=torch.cat([torch.rot90(self.weight[:,(j-g)%4],g,(-2,-1)) for j in range(4)],dim=1)
            kernels.append(wg)
        y=F.conv2d(x.reshape(b,4*c,h,w),torch.cat(kernels,dim=0),padding=1)
        return y.reshape(b,4,self.weight.shape[0],h,w)

class GroupBN(nn.Module):
    """One shared BN per feature channel, treating orientation as a batch axis."""
    def __init__(self,c): super().__init__(); self.bn=nn.BatchNorm2d(c)
    def forward(self,x):
        b,g,c,h,w=x.shape; return self.bn(x.reshape(b*g,c,h,w)).reshape(b,g,c,h,w)

def group_pool(x):
    b,g,c,h,w=x.shape; y=F.max_pool2d(x.reshape(b*g,c,h,w),2); return y.reshape(b,g,c,*y.shape[-2:])

class C4CNN(nn.Module):
    """C4-equivariant features then invariant orientation/spatial pooling.
    Even feature-map widths and symmetric zero padding preserve quarter turns.
    Widths chosen to keep the expanded activations tractable on Pascal.
    """
    def __init__(self,widths=(12,24,48,64)):
        super().__init__(); self.lift=LiftC4(3,widths[0]); self.bn=GroupBN(widths[0]); self.blocks=nn.ModuleList()
        prev=widths[0]
        for i,c in enumerate(widths):
            layers=[]
            if i: layers.extend([GroupConvC4(prev,c),GroupBN(c),nn.ReLU()])
            layers.extend([GroupConvC4(c,c),GroupBN(c),nn.ReLU()]); self.blocks.append(nn.Sequential(*layers)); prev=c
        self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(prev,10))
    def features(self,x):
        x=F.relu(self.bn(self.lift(x)))
        for block in self.blocks: x=group_pool(block(x))
        return x
    def forward(self,x): return self.head(self.features(x).mean((1,3,4)))
