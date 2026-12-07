"""Qualify one architecture after the preceding GPU run ends; no real data."""
import sys,json,time,gc
from pathlib import Path
import torch
from run_variant import factory
from torch.nn import functional as F

def probe(arch,size,batch):
    m=factory(arch).cuda(); opt=torch.optim.AdamW(m.parameters(),lr=.002); x=torch.randn(batch,3,size,size,device='cuda'); y=torch.arange(batch,device='cuda')%10
    def step():
        opt.zero_grad(); z=F.cross_entropy(m(x),y,label_smoothing=.1); z.backward(); opt.step(); return z
    step(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t=time.perf_counter()
    for _ in range(3): z=step()
    torch.cuda.synchronize(); elapsed=time.perf_counter()-t; assert torch.isfinite(z)
    return dict(arch=arch,size=size,batch=batch,parameters=sum(p.numel() for p in m.parameters()),train_images_s=3*batch/elapsed,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)

if __name__=='__main__':
    arch,size,out=sys.argv[1:]; size=int(size); out=Path(out); out.parent.mkdir(parents=True,exist_ok=True); candidates=[64,32,16,8] if arch not in ('multiview','c4') else [16,8,4]; results=[]
    for b in candidates:
        try:
            r=probe(arch,size,b); results.append(r); print(json.dumps(r),flush=True)
            if r['peak_reserved_mib']<=3500 and r['train_images_s']>=25: out.write_text(json.dumps(dict(selected=b,results=results),indent=2)); sys.exit(0)
        except torch.cuda.OutOfMemoryError: results.append(dict(batch=b,error='CUDA OOM'))
        gc.collect(); torch.cuda.empty_cache()
    out.write_text(json.dumps(dict(selected=None,results=results),indent=2)); sys.exit(2)
