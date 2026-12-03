"""Compact scratch geometric models. Group convention r^k s^b; s is horizontal reflection.
Group action: T_a f[g,u] = f[a^-1 g, a^-1 u]. Exact lattice transforms for C4/D4;
non-lattice rotations use bilinear kernel resampling and are explicitly approximate.
All learned readouts aggregate with shared scores, invariant relative orientation
statistics, or spatial statistics. No absolute-angle-specific classifier weights.
"""
from pathlib import Path
import sys,math
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).parent))
import gcnn
from gcnn import ResGC4Net,ResGC4Block,GroupBN,GroupConvC4,LiftC4,GroupConv1x1C4

def spatial(x,angle,reflection=False):
    if reflection:x=x.flip(-1)
    if abs(angle/90-round(angle/90))<1e-9:return torch.rot90(x,round(angle/90)%4,(-2,-1))
    a=math.radians(angle);h,w=x.shape[-2:];z=x.reshape(-1,1,h,w)
    theta=x.new_tensor([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0]]).expand(len(z),-1,-1)
    return F.grid_sample(z,F.affine_grid(theta,z.shape,align_corners=False),align_corners=False,mode='bilinear',padding_mode='zeros').reshape_as(x)
class Group:
    def __init__(self,n=4,reflection=False):
        self.n=n;self.reflection=reflection;self.el=[(k,b) for b in range(2 if reflection else 1) for k in range(n)]
        self.index={a:i for i,a in enumerate(self.el)};self.G=len(self.el)
    def mul(self,a,b):
        k,e=a;l,f=b
        return ((k+(-1)**e*l)%self.n,e^f)
    def inv(self,a):
        k,e=a;return ((-(-1)**e*k)%self.n,e)
    def apply(self,x,i):
        k,b=self.el[i];return spatial(x,360*k/self.n,bool(b))
    def action(self,x,i):
        a=self.inv(self.el[i]);ix=[self.index[self.mul(a,g)] for g in self.el]
        return self.apply(x[:,ix],i)
class Lift(nn.Module):
    def __init__(self,cin,cout,group,k=3):
        super().__init__();self.group=group;self.k=k
        self.weight=nn.Parameter(torch.empty(cout,cin,k,k));nn.init.kaiming_uniform_(self.weight,a=5**.5)
    def forward(self,x):
        w=torch.cat([self.group.apply(self.weight,i) for i in range(self.group.G)],0)
        y=F.conv2d(x,w,padding=self.k//2)
        return y.reshape(len(x),self.group.G,self.weight.shape[0],*y.shape[-2:])
class GConv(nn.Module):
    def __init__(self,cin,cout,group,k=3,dilation=1):
        super().__init__();self.group=group;self.k=k;self.dilation=dilation
        self.weight=nn.Parameter(torch.empty(cout,group.G,cin,k,k))
        nn.init.kaiming_uniform_(self.weight.view(cout,group.G*cin,k,k),a=5**.5)
        self.rel=[[group.index[group.mul(group.inv(a),b)] for b in group.el] for a in group.el]
    def forward(self,x):
        b,g,c,h,w=x.shape;assert g==self.group.G
        # Transform a complete relative-orientation bank at once; no independent absolute-angle weights.
        kernels=[]
        for i,idx in enumerate(self.rel):
            q=self.weight[:,idx].reshape(self.weight.shape[0],g*c,self.k,self.k)
            kernels.append(q if self.k==1 else self.group.apply(q,i))
        y=F.conv2d(x.reshape(b,g*c,h,w),torch.cat(kernels),padding=(self.k//2)*self.dilation,dilation=self.dilation)
        return y.reshape(b,g,self.weight.shape[0],*y.shape[-2:])
class Down(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        v=torch.tensor([1.,3.,3.,1.]);self.register_buffer('kernel',(torch.outer(v,v)/v.sum()**2)[None,None],persistent=False)
    def forward(self,x):
        b,g,c,h,w=x.shape;assert h==w and h%2==0
        q=x.reshape(b*g*c,1,h,w)
        if self.mode=='max':q=F.max_pool2d(q,2)
        elif self.mode=='avg':q=F.avg_pool2d(q,2)
        elif self.mode in ('blur','maxblur','avgblur'):
            if self.mode=='maxblur':q=F.max_pool2d(q,3,1,1)
            elif self.mode=='avgblur':q=F.avg_pool2d(q,3,1,1,count_include_pad=True)
            q=F.conv2d(q,self.kernel,stride=2,padding=1)
        else:raise ValueError(self.mode)
        return q.reshape(b,g,c,*q.shape[-2:])
class MultiConv(nn.Module):
    def __init__(self,cin,cout,group):
        super().__init__();a=cout//2
        self.a=GConv(cin,a,group,3);self.b=GConv(cin,cout-a,group,5)
    def forward(self,x):return torch.cat((self.a(x),self.b(x)),dim=2)
class Block(nn.Module):
    def __init__(self,cin,cout,group,down='maxblur',k=3,style='ordinary'):
        super().__init__()
        self.style=style
        if style=='bottleneck':
            mid=max(4,cout//2)
            self.path=nn.Sequential(GConv(cin,mid,group,1),GroupBN(mid),nn.ReLU(),GConv(mid,mid,group,k),GroupBN(mid),nn.ReLU(),GConv(mid,cout,group,1),GroupBN(cout))
        else:
            c2=MultiConv(cout,cout,group) if style=='multikernel' else GConv(cout,cout,group,k,dilation=2 if style=='dilated' else 1)
            self.path=nn.Sequential(GConv(cin,cout,group,k),GroupBN(cout),nn.ReLU(),c2,GroupBN(cout))
        self.skip=nn.Identity() if cin==cout else nn.Sequential(GConv(cin,cout,group,1),GroupBN(cout))
        self.down=nn.Identity() if down is None else Down(down)
    def forward(self,x):return self.down(F.relu(self.path(x)+self.skip(x)))
def haar(x):
    # Orthonormal 2x2 Haar lowpass and aggregate squared detail norm.
    # For quarter turns / reflections, the three details are permuted/sign-flipped,
    # hence their summed energy is invariant in the orientation basis and spatially equivariant.
    b,c,h,w=x.shape;assert h%2==0 and w%2==0
    z=x.reshape(b,c,h//2,2,w//2,2);m=z.mean((3,5),keepdim=True)
    # Mean squared deviations proportional to orthonormal Haar detail energy.
    e=((z-m)**2).mean((3,5)).add(1e-8).sqrt()
    return m.squeeze(5).squeeze(3),e
def up(x,size):return F.interpolate(x,size=size,mode='nearest')
def avg(x):return x.mean((1,3,4))
def localmax(x):return x.amax((1,3,4))
def opposite(x):return (x-torch.rot90(x,2,(-2,-1))).abs().mean((1,3,4))
def orient(x):
    # C4 relative orientation, cyclic shift commutes with the regular action.
    v=x.mean((-2,-1));d=(v-v.roll(1,1)).abs().mean(1)
    return d
class Net(nn.Module):
    def __init__(self,kind='mean',widths=(16,32,64,64),group=None,k=3,style='ordinary',wave=None,deep=False):
        super().__init__();self.group=group or Group();self.kind=kind;self.wave=wave
        self.last_aux=None;self.aux_enabled=kind=='aux'
        self.exact_lattice=self.group.n==4
        if self.group.G==4 and k==3 and style=='ordinary':
            self.lift=LiftC4(6 if wave=='haar' else 3,widths[0]);self.bn=GroupBN(widths[0])
            stages=[];prev=widths[0]
            for i,c in enumerate(widths):
                stages.append(ResGC4Block(prev,c,'maxblur'));prev=c
            self.blocks=nn.ModuleList(stages)
        else:
            self.lift=Lift(3,widths[0],self.group,k);self.bn=GroupBN(widths[0]);stages=[];prev=widths[0]
            for i,c in enumerate(widths):
                if deep and i in (2,3):
                    stages.append(nn.Sequential(Block(prev,c,self.group,None,k,style),Block(c,c,self.group,'maxblur',k,style)))
                else:stages.append(Block(prev,c,self.group,'maxblur',k,style))
                prev=c
            self.blocks=nn.ModuleList(stages)
        # Deep variant uses generic block even with ordinary style.
        if deep and self.group.G==4 and k==3 and style=='ordinary':
            stages=[];prev=widths[0]
            for i,c in enumerate(widths):
                stages.append(nn.Sequential(Block(prev,c,self.group,None,3),Block(c,c,self.group,'maxblur',3)) if i in (2,3) else Block(prev,c,self.group,'maxblur',3));prev=c
            self.blocks=nn.ModuleList(stages)
        if wave in ('haarres','haarmulti','frequency'):
            self.detail_lift=LiftC4(6 if wave=='haarmulti' else 3,widths[0])
        c=widths[-1];d=c
        if kind in ('localglobal','orientation'):d=2*c
        if kind=='asym':d=3*c
        if kind=='stagefusion':d=c+widths[1]
        if kind=='pyramid':d=sum(widths)
        if kind=='multiorient':d=c+sum(widths[1:])
        if kind=='grouplearn':self.score=nn.Linear(c,1)
        if kind=='channelattn':self.gate=nn.Sequential(nn.Linear(c,max(4,c//8)),nn.ReLU(),nn.Linear(max(4,c//8),c),nn.Sigmoid())
        if kind=='spatialattn':self.score=nn.Linear(c,1)
        if kind=='aux':self.aux=nn.Linear(widths[1],4)
        self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(d,10))
    def stages(self,x):
        size=x.shape[-2:]
        if self.wave=='haar':
            l,e=haar(x);z=self.lift(torch.cat([up(l,size),up(e,size)],1))
        else:
            z=self.lift(x)
            if self.wave=='frequency':
                hi=x-F.avg_pool2d(x,3,1,1,count_include_pad=True);z=(z+self.detail_lift(hi))/math.sqrt(2)
            elif self.wave in ('haarres','haarmulti'):
                l,e=haar(x);d=up(e,size)
                if self.wave=='haarmulti':
                    _,e2=haar(l);d=torch.cat([d,up(e2,size)],1)
                z=(z+self.detail_lift(d))/math.sqrt(2)
        z=F.relu(self.bn(z));out=[]
        for block in self.blocks:z=block(z);out.append(z)
        return out
    def features(self,x):return self.stages(x)[-1]
    def forward(self,x):
        s=self.stages(x);z=s[-1];v=avg(z);k=self.kind
        if k=='localglobal':v=torch.cat((v,localmax(z)),1)
        elif k=='asym':v=torch.cat((v,opposite(z),orient(z)),1)
        elif k=='orientation':v=torch.cat((v,orient(z)),1)
        elif k=='stagefusion':v=torch.cat((v,avg(s[1])),1)
        elif k=='pyramid':v=torch.cat([avg(t) for t in s],1)
        elif k=='multiorient':v=torch.cat([v]+[orient(t) for t in s[1:]],1)
        elif k=='groupmax':v=z.amax(1).mean((-2,-1))
        elif k=='grouplearn':
            u=z.mean((-2,-1));w=self.score(u).softmax(1);v=(u*w).sum(1)
        elif k=='channelattn':v=v*self.gate(v)
        elif k=='spatialattn':
            u=z.mean(1).flatten(2).transpose(1,2);v=(u*self.score(u).softmax(1)).sum(1)
        elif k=='aux':self.last_aux=self.aux(avg(s[1])) if self.training else None
        return self.head(v)
def group_for(arch):
    if arch.startswith('resgd') and arch[5:].isdigit():return Group(int(arch[5:]),True)
    if arch.startswith('resgc') and arch[5:].isdigit():return Group(int(arch[5:]),False)
    return Group()
def params(m):return sum(p.numel() for p in m.parameters())
def matched_widths(group,k,style='ordinary',deep=False):
    # Parameter-only sizing, no outcomes. Choose nearest fixed target over integer proportional widths.
    best=None
    for n in range(4,29):
        w=(n,2*n,4*n,4*n)
        # Analytic count for group residual blocks (bias-free conv, shared BN, final head).
        G=group.G;prev=w[0];total=3*w[0]*k*k+2*w[0]+10*w[-1]+10
        for i,c in enumerate(w):
            for ix in range(2 if deep and i in (2,3) else 1):
                if style=='bottleneck':
                    mid=max(4,c//2);total+=G*(prev*mid+mid*mid*k*k+mid*c)+4*mid+2*c
                else:
                    q=(c//2*9+(c-c//2)*25) if style=='multikernel' else c*k*k
                    total+=G*(prev*c*k*k+c*q)+4*c
                if prev!=c:total+=G*prev*c+2*c
                prev=c
        score=abs(total-602074)
        if best is None or score<best[0]:best=(score,w)
    return best[1]
def make(arch):
    if arch in ('resgc4','resgc4_max'):return gcnn.make(arch)
    assert arch.startswith('resgc4_') or arch in ('resgd4','resgc8','resgd8','resgc16','resgd16')
    if arch in ('resgc4_avg','resgc4_blur','resgc4_avgblur'):
        m=ResGC4Net()
        for b in m.blocks:b.down=Down(arch.split('_')[-1])
        return m
    if arch in ('resgd4','resgc8','resgd8','resgc16','resgd16'):
        g=group_for(arch);k=3 if g.n==4 else 5
        return Net(widths=matched_widths(g,k),group=g,k=k)
    v=arch.removeprefix('resgc4_')
    if v in ('localglobal','asym','orientation','stagefusion','pyramid','groupmax','grouplearn','channelattn','spatialattn','multiorient','aux'):
        return Net(kind=v)
    if v in ('frequency','haar','haarres','haarmulti'):return Net(wave=v)
    if v in ('multikernel','dilated','bottleneck'):
        return Net(widths=matched_widths(Group(),3,v),style=v)
    if v=='deep':return Net(widths=matched_widths(Group(),3,deep=True),deep=True)
    if v=='narrow':return ResGC4Net(widths=(12,24,48,48))
    if v=='wide':return ResGC4Net(widths=(20,40,80,80))
    if v=='stageconfig':return ResGC4Net(widths=(16,32,48,76))
    raise ValueError(arch)
