"""Post-update rotation invariance and compute accounting, before expensive candidate fits."""
from train_strict import *
from train_spatial import model as spatial_model
from torch import nn

def get(n):return spatial_model(n) if n in ('radial_residual','quadrant_control') else model(n)
def macs(m,x):
 count=[0];hooks=[]
 def conv(layer,i,o):count[0]+=int(o.numel()*layer.kernel_size[0]*layer.kernel_size[1]*(layer.in_channels//layer.groups))
 def linear(layer,i,o):count[0]+=int(o.numel()*layer.in_features)
 for layer in m.modules():
  if isinstance(layer,nn.Conv2d):hooks.append(layer.register_forward_hook(conv))
  if isinstance(layer,nn.Linear):hooks.append(layer.register_forward_hook(linear))
 with torch.no_grad():m(x)
 for h in hooks:h.remove()
 return count[0]//len(x)
def run(arches,device):
 torch.set_num_threads(4 if device=='cuda' else 2);dev=torch.device(device);tr,_=members(4);x,ix=cache();z=train.batch(x,ix.get_indexer(tr.id.iloc[:64]));y=torch.tensor(tr.label.iloc[:64].to_numpy());res={}
 for arch in arches:
  torch.manual_seed(43);net=get(arch).to(dev);net.eval();a=z[:2].to(dev);cost=macs(net,a);net.train();opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001);before={n:p.detach().cpu().clone() for n,p in net.named_parameters()};t=time.perf_counter()
  if device=='cuda':torch.cuda.reset_peak_memory_stats()
  opt.zero_grad()
  for k in range(0,64,16):
   u=net(z[k:k+16].to(dev));loss=F.cross_entropy(u,y[k:k+16].to(dev),label_smoothing=.1);(loss/4).backward();assert torch.isfinite(loss)
  assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None);opt.step();train.sync(dev);elapsed=time.perf_counter()-t;assert any(not torch.equal(p.detach().cpu(),before[n]) for n,p in net.named_parameters());net.eval();a=z[:8].to(dev)
  with torch.no_grad():p=net(a).softmax(1);delta=max(float((net(torch.rot90(a,k,(-2,-1))).softmax(1)-p).abs().max()) for k in range(4))
  assert delta<1e-5;extra=[p for n,p in net.named_parameters() if n in ('struct_head.weight','extra.weight')];assert not extra or all(float(p.detach().abs().max())>0 for p in extra)
  res[arch]=dict(parameters=sum(p.numel() for p in net.parameters()),conv_linear_macs_per_image=cost,post_update_rotation_max_abs=delta,realistic_64_sample_optimizer_step_s=elapsed,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if device=='cuda' else None,finite_gradients=True,nonzero_structural_head=bool(extra));del net,opt,a,p
  if device=='cuda':torch.cuda.empty_cache()
 assert len(arches)==3 and res[arches[1]]['parameters']==res[arches[2]]['parameters'];dump(O/f'{device}_model_qualification.json',dict(status='PASS',arms=res,scope='Conv/linear MAC estimates exclude BN, pool, grid construction and sampling; measured step includes optimizer.'));print('MODEL QUALIFICATION',device,res,flush=True)
if __name__=='__main__':run(sys.argv[2:],sys.argv[1])
