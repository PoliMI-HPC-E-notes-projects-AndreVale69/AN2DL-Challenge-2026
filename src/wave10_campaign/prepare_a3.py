"""Prepare independent A3 snapshot. Does not touch historical results or data."""
import json, hashlib, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
D=(ROOT/'outputs/runs/dell').resolve()
C=D/'wave10_autonomous_campaign_20261128'
W=D/'wave12_adaptation_integration_20261128'
A=C/'A3_channel_permutation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replace(s,old,new):
    if s.count(old)!=1:raise ValueError(f"Expected exactly one occurrence: {old[:80]}")
    return s.replace(old,new)
def main():
    assert not A.exists()
    A.mkdir();(A/'src').mkdir();(A/'runs').mkdir()
    p=json.loads((W/'protocol.json').read_text())
    p.update(scope='strict development only, folds 1–4; no fold0/test read',augmentation='historical D4 plus independently sampled 50% identity, otherwise uniform nonidentity RGB permutation applied before normalization; separate augmentation RNG',campaign='A3',permutation_probability=.5,source_baseline_sha256=sha(W/'src/adaptation.py'))
    (A/'protocol.json').write_text(json.dumps(p,indent=2)+'\n')
    s=(W/'src/adaptation.py').read_text()
    s=replace(s,"W=O.with_name('wave11_multiscale_foundation_20261127')","W=O.parent.parent/'wave11_multiscale_foundation_20261127'")
    s=replace(s,"def make_input(a,views,info):","""def augment(a,rng):
 # Preserve clean fraction; raw RGB ordering changes before pretrained normalization.
 a=a.copy()
 for i in range(len(a)):
  if rng.random()<P['permutation_probability']:
   a[i]=T.permute(a[i],C.PERMS[int(rng.integers(len(C.PERMS)))])
 return a
def make_input(a,views,info):""")
    s=replace(s,"assert not out.exists(),'no overwrite';out.mkdir()","out.mkdir(exist_ok=True);assert not (out/'completion.json').exists(),'completed run is immutable'")
    s=replace(s,"m.iloc[tr].to_csv(out/'training_membership.csv',index=False);m.iloc[ev].to_csv(out/'evaluation_membership.csv',index=False);dump(out/'config.json',config)","""if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==config,'resume configuration mismatch'
 else:
  m.iloc[tr].to_csv(out/'training_membership.csv',index=False);m.iloc[ev].to_csv(out/'evaluation_membership.csv',index=False);dump(out/'config.json',config)""")
    s=replace(s,"hist=[];updates=0;seen=0;torch.xpu.reset_peak_memory_stats();t=time.perf_counter()\n for ep in range(12):","""hist=[];updates=0;seen=0;start_epoch=0;aug_rng=np.random.default_rng(P['seed']+10000)
 if (out/'last.pt').exists():
  ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
  assert ck['config']==config
  net.load_state_dict(ck['trainable'],strict=False);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler'])
  rng.bit_generator.state=ck['rng'];aug_rng.bit_generator.state=ck['aug_rng']
  torch.set_rng_state(ck['torch_rng']);torch.xpu.set_rng_state(ck['xpu_rng'])
  hist=ck['history'];updates=ck['updates'];seen=ck['seen'];start_epoch=ck['epoch'];del ck
 torch.xpu.reset_peak_memory_stats();t=time.perf_counter()
 for ep in range(start_epoch,12):""")
    s=replace(s,"x=make_input(pixels[[idx[r] for r in rows]],vsel,net.info)","x=make_input(augment(pixels[[idx[r] for r in rows]],aug_rng),vsel,net.info)")
    s=replace(s,"dump(out/'history.json',hist);print('EPOCH',fold,hist[-1],flush=True)","""torch.save(dict(epoch=ep+1,config=config,trainable={k:v.detach().cpu() for k,v in net.trainable().items()},optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=rng.bit_generator.state,aug_rng=aug_rng.bit_generator.state,torch_rng=torch.get_rng_state(),xpu_rng=torch.xpu.get_rng_state(),history=hist,updates=updates,seen=seen),out/'last.tmp')
  (out/'last.tmp').replace(out/'last.pt')
  dump(out/'history.json',hist);print('EPOCH',fold,hist[-1],flush=True)""")
    s=replace(s,"train_s=time.perf_counter()-t;del pixels","train_s=sum(h['seconds'] for h in hist);del pixels")
    # Record augmentation semantics and test before real qualification.
    s=replace(s,"check_resources();torch.manual_seed(42);m=dataset();tr=np.flatnonzero(m.fold.to_numpy()!=4)[:32]","""check_resources();torch.manual_seed(42);m=dataset();tr=np.flatnonzero(m.fold.to_numpy()!=4)[:32]
 probe=np.broadcast_to(np.array([7,33,91],np.uint8),(128,4,4,3)).copy()
 a=augment(probe,np.random.default_rng(12));b=augment(probe,np.random.default_rng(12))
 assert np.array_equal(a,b) and np.array_equal(probe[0,0,0],[7,33,91])
 assert np.all(np.sort(a,axis=-1)==np.sort(probe,axis=-1)) and 30<np.sum(np.all(a==probe,axis=(1,2,3)))<100""")
    (A/'src/adaptation.py').write_text(s)
    compile(s,str(A/'src/adaptation.py'),'exec')
    print(A,sha(A/'protocol.json'),sha(A/'src/adaptation.py'),flush=True)
if __name__=='__main__':main()
