"""Spatial readouts for DINOv2. Final 8x8 patch-region grid, no astronomy labels."""
import math
import torch
from torch import nn
from torch.nn import functional as F
D=768;H=64
ARMS=['cls','mean','cls_mean','concat','mlp','fusion','attention','cls_attention','gated','proto2','proto4','matched2','matched4','spiral_aux']
SPATIAL={'fusion','attention','cls_attention','gated','spiral_aux'}
class Head(nn.Module):
    def __init__(self,kind):
        super().__init__();assert kind in ARMS;self.kind=kind
        self.drop=nn.Dropout(.1)
        if kind in ('cls','mean','cls_mean','concat'):
            self.read=nn.Linear({'cls':D,'mean':D,'cls_mean':2*D,'concat':6*D}[kind],10)
        elif kind in ('proto2','proto4'):
            self.k=int(kind[-1]);self.read=nn.Linear(D,10*self.k)
        elif kind in ('mlp','matched2','matched4'):
            width={'mlp':64,'matched2':20,'matched4':40}[kind]
            self.read=nn.Sequential(nn.Linear(D,width),nn.GELU(),nn.Dropout(.1),nn.Linear(width,10))
        else:
            self.proj=nn.Linear(D,H);self.query=nn.Parameter(torch.randn(H)/math.sqrt(H));self.classifier=nn.Linear(H if kind=='attention' else 2*H,10)
            if kind=='fusion':self.layer_logits=nn.Parameter(torch.zeros(6))
            if kind in ('gated','spiral_aux'):self.gate=nn.Linear(2*H,H)
            if kind=='spiral_aux':self.aux=nn.Sequential(nn.Linear(4*H,H),nn.GELU(),nn.Dropout(.1),nn.Linear(H,10))
    def forward(self,g,t,diagnostics=False):
        # g = CLS6,CLS9,CLS12,mean6,mean9,mean12; t = 64 local means.
        assert g.ndim==3 and g.shape[1:]==(6,D) and t.ndim==3 and t.shape[-1]==D
        k=self.kind;aux=None;att=None
        def ln(x):return F.layer_norm(x,(x.shape[-1],))
        if k in ('cls','mean','cls_mean','concat','mlp','matched2','matched4','proto2','proto4'):
            x=g[:,2] if k not in ('mean','cls_mean','concat') else (g[:,5] if k=='mean' else (g[:,[2,5]].flatten(1) if k=='cls_mean' else g.flatten(1)))
            y=self.read(self.drop(ln(x)))
            if k.startswith('proto'):
                logits=y.reshape(-1,10,self.k);y=torch.logsumexp(logits,dim=-1)-math.log(self.k)
                if diagnostics:return y,aux,dict(prototype=logits.softmax(-1))
            return y,aux,{}
        v=self.proj(ln(t));glob=self.proj(ln(g[:,2]));att=(v@self.query/math.sqrt(H)).softmax(1);loc=(v*att.unsqueeze(-1)).sum(1)
        if k=='attention':x=loc
        elif k=='fusion':
            layers=self.proj(ln(g));mix=(layers*self.layer_logits.softmax(0)[None,:,None]).sum(1);x=torch.cat([mix,loc],-1)
        elif k in ('gated','spiral_aux'):
            gate=self.gate(torch.cat([glob,loc],-1)).sigmoid();x=torch.cat([gate*glob+(1-gate)*loc,glob-loc],-1)
            if k=='spiral_aux':
                # Local texture/continuity, multiscale contrast and 180-degree asymmetry.
                n=math.isqrt(v.shape[1]);assert n*n==v.shape[1] and n%2==0
                z=v.reshape(-1,n,n,H);h=(z[:,1:]-z[:,:-1]).abs().mean((1,2));w=(z[:,:,1:]-z[:,:,:-1]).abs().mean((1,2))
                coarse=F.avg_pool2d(z.permute(0,3,1,2),2).repeat_interleave(2,2).repeat_interleave(2,3).permute(0,2,3,1)
                mult=(z-coarse).abs().mean((1,2));asym=(z-z.flip((1,2))).abs().mean((1,2))
                aux=self.aux(torch.cat([h,w,mult,asym],-1))
        else:x=torch.cat([glob,loc],-1)
        return self.classifier(self.drop(ln(x))),aux,dict(attention=att) if diagnostics else {}
def objective(head,g,t,y):
    p,a,_=head(g,t);ce=F.cross_entropy(p,y);aux=F.cross_entropy(a,y) if a is not None else ce*0
    return ce+.2*aux,ce,aux
def features(zs,norm):
    """Apply original fixed final LayerNorm to blocks 6,9,12; exact means.
    Use 2x2 mean pooling (64 regional patch tokens), no CLS in spatial grid.
    """
    assert len(zs)==3
    z=[norm(x) for x in zs];g=torch.stack([x[:,0] for x in z]+[x[:,1:].mean(1) for x in z],1)
    p=z[-1][:,1:];assert p.shape[1:]==(256,D)
    t=F.avg_pool2d(p.transpose(1,2).reshape(-1,D,16,16),2).flatten(2).transpose(1,2)
    return g,t
def correctness():
    torch.manual_seed(42);g=torch.randn(12,6,D);t=torch.randn(12,64,D);y=torch.arange(12)%10;r={}
    for k in ARMS:
        m=Head(k);m.eval();loss,_,_=objective(m,g,t,y);loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()),k
        p,a,d=m(g,t,True);assert p.shape==(12,10) and torch.isfinite(p).all();assert torch.allclose(p.softmax(-1).sum(1),torch.ones(12),atol=1e-6)
        if 'attention' in d:assert torch.allclose(d['attention'].sum(1),torch.ones(12),atol=1e-6)
        if k.startswith('proto'):
            # Equal prototype logits reduce to ordinary class logits, independent of K.
            x=torch.randn(12,10);q=x[...,None].expand(-1,-1,m.k);assert torch.allclose(torch.logsumexp(q,-1)-math.log(m.k),x,atol=1e-6)
        r[k]=sum(p.numel() for p in m.parameters())
    return r
