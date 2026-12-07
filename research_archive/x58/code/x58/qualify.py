"""Synthetic CUDA qualification; no competition images or labels are accessed."""
import json, time, platform, subprocess
from pathlib import Path
import torch
from models import SmallCNN

def benchmark(size, batch, amp):
    torch.manual_seed(42)
    m=SmallCNN().cuda(); opt=torch.optim.AdamW(m.parameters(),lr=.002)
    x=torch.randn(batch,3,size,size,device='cuda'); y=torch.arange(batch,device='cuda')%10
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
            loss=torch.nn.functional.cross_entropy(m(x),y,label_smoothing=.1)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        return loss
    step(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    for _ in range(3): loss=step()
    torch.cuda.synchronize(); train=3*batch/(time.perf_counter()-t); peak=torch.cuda.max_memory_allocated()/2**20; reserved=torch.cuda.max_memory_reserved()/2**20
    m.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16,enabled=amp):
        m(x); torch.cuda.synchronize(); t=time.perf_counter()
        for _ in range(5): m(x)
        torch.cuda.synchronize(); infer=5*batch/(time.perf_counter()-t)
    return dict(size=size,batch=batch,amp=amp,parameters=sum(p.numel() for p in m.parameters()),train_images_s=train,infer_images_s=infer,peak_allocated_mib=peak,peak_reserved_mib=reserved,loss=loss.item())

if __name__=='__main__':
    out=Path('outputs/runs/x58/X58-000_qualification'); out.mkdir(parents=True,exist_ok=True)
    result=dict(torch=torch.__version__,python=platform.python_version(),gpu=torch.cuda.get_device_name(),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),runs=[])
    for size,batch,amp in [(128,32,False),(128,32,True),(128,64,False),(192,16,False),(192,16,True),(256,8,False),(256,8,True)]:
        try: row=benchmark(size,batch,amp)
        except torch.cuda.OutOfMemoryError: row=dict(size=size,batch=batch,amp=amp,error='CUDA OOM')
        result['runs'].append(row); print(json.dumps(row),flush=True); (out/'results.json').write_text(json.dumps(result,indent=2)); torch.cuda.empty_cache()
