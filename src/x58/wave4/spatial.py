"""Preserve four spatial regions in the final CNN map. C4 pooling is unchanged."""
import torch,math
from torch import nn
from torch.nn import functional as F

def radial(z):
 n=z.shape[-1];assert z.shape[-2]==n;x=torch.arange(n,device=z.device,dtype=z.dtype)-(n-1)/2;yy,xx=torch.meshgrid(x,x,indexing='ij');r=torch.hypot(yy,xx)/((n-1)/2*math.sqrt(2));bins=torch.clamp((r*4).long(),max=3);m=F.one_hot(bins,4).permute(2,0,1).to(z.dtype);m=m/m.sum((-2,-1),keepdim=True).clamp_min(1);return torch.einsum('bchw,rhw->bcr',z,m).flatten(1)
def quadrant(z):return F.adaptive_avg_pool2d(z,(2,2)).flatten(1)
class SpatialResidual(nn.Module):
 def __init__(self,base,kind):
  super().__init__();self.encoder=base.encoder;self.head=base.head;self.kind=kind;state=torch.get_rng_state();self.extra=nn.Linear(128*4,10,bias=False);nn.init.zeros_(self.extra.weight);torch.set_rng_state(state)
 def forward(self,x):
  n=len(x);z=self.encoder(torch.cat([torch.rot90(x,k,(-2,-1)) for k in range(4)],0));base=z.mean((-2,-1)).reshape(4,n,-1).mean(0);s=(radial(z) if self.kind=='radial_residual' else quadrant(z)).reshape(4,n,-1).mean(0);return self.head(base)+self.extra(s)
