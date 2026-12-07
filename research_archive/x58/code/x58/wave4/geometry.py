"""Small deterministic log-polar transform and parameter-matched residual structural branch.
No deprojection, fitted centering, or external data. Angular axis is last.
"""
import math,torch
from torch import nn
from torch.nn import functional as F

def polar(x,log=True,center='centroid',offset=(0.,0.),radial=32,angular=64):
    assert x.ndim==4 and x.shape[-1]==x.shape[-2]
    n=x.shape[-1];scale=n/128.;device=x.device;dtype=x.dtype
    axis=torch.arange(n,device=device,dtype=dtype)-(n-1)/2; yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    g=x.mean(1,keepdim=True);k=int(4*scale)+1
    if center=='centroid':
        # Fixed foreground rule in noise-normalised/asinh units. Smooth before positive thresholding.
        w=(F.avg_pool2d(g,k,1,k//2)-.35).clamp_min(0)[:,0]*(xx.square()+yy.square()<=(55*scale)**2)
        den=w.sum((-1,-2)).clamp_min(1e-6);cx=(w*xx).sum((-1,-2))/den;cy=(w*yy).sum((-1,-2))/den
        cx=cx.clamp(-16*scale,16*scale);cy=cy.clamp(-16*scale,16*scale)
    elif center=='image':cx=torch.zeros(len(x),device=device,dtype=dtype);cy=cx.clone()
    else:raise ValueError(center)
    r=(torch.logspace(math.log10(1.5),math.log10(60),radial,device=device,dtype=dtype) if log else torch.linspace(1.5,60,radial,device=device,dtype=dtype))*scale
    theta=torch.arange(angular,device=device,dtype=dtype)*(2*math.pi/angular);u=r[:,None]*theta.cos()[None];v=r[:,None]*theta.sin()[None]
    gx=(u[None]+cx[:,None,None]+offset[0]*scale)*2/(n-1);gy=(v[None]+cy[:,None,None]+offset[1]*scale)*2/(n-1)
    grid=torch.stack([gx,gy],dim=-1);z=F.grid_sample(g,grid,mode='bilinear',padding_mode='zeros',align_corners=True)
    return z,torch.stack([cx,cy],dim=1)

class AngularConv(nn.Module):
    def __init__(self,ci,co,circular):
        super().__init__();self.circular=circular;self.conv=nn.Conv2d(ci,co,3,bias=False);self.bn=nn.BatchNorm2d(co)
    def forward(self,x):
        x=F.pad(x,(1,1,0,0),mode='circular' if self.circular else 'constant');x=F.pad(x,(0,0,1,1));return F.relu(self.bn(self.conv(x)))

class StructuralResidual(nn.Module):
    """Same Shared C4 encoder/head. An additive linear logit head is equivalent to linear concatenation.
    The matched Cartesian arm has identical parameter count, branch widths and pooling.
    Both arms operate on the augmented image, not stale precomputed original views.
    """
    def __init__(self,base,kind):
        super().__init__();assert kind in ('logpolar','cart_control');self.encoder=base.encoder;self.head=base.head;self.kind=kind
        state=torch.get_rng_state();self.struct=nn.Sequential(AngularConv(1,8,kind=='logpolar'),nn.MaxPool2d(2),AngularConv(8,16,kind=='logpolar'),nn.MaxPool2d(2),AngularConv(16,24,kind=='logpolar'),nn.AdaptiveAvgPool2d((4,1)),nn.Flatten());self.struct_head=nn.Linear(96,10,bias=False);nn.init.zeros_(self.struct_head.weight);torch.set_rng_state(state)
    def forward(self,x):
        v=torch.cat([torch.rot90(x,k,(-2,-1)) for k in range(4)],dim=0);n=len(x)
        z=self.encoder(v).mean((-2,-1)).reshape(4,n,-1).mean(0)
        # Transform has no learned parameters and need not retain an autograd graph.
        with torch.no_grad():
            p=polar(v)[0] if self.kind=='logpolar' else F.interpolate(v.mean(1,keepdim=True),size=(32,64),mode='area')
        s=self.struct(p).reshape(4,n,-1).mean(0);return self.head(z)+self.struct_head(s)
