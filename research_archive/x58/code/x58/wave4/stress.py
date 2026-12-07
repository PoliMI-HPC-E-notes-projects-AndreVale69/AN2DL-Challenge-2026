"""Fixed synthetic stress suite on strict fold4 only, never competition examples."""
from train_strict import *
from train_spatial import model as spatial_model
from diagnose import normalized

def main(arches):
 torch.set_num_threads(4);_,va=members(4);x,ix=cache();a=x[ix.get_indexer(va.id)];dev=torch.device('cuda');rng=np.random.default_rng(20261126);o=O/'stress';o.mkdir(exist_ok=False);result={};mods={}
 for n in arches:
  d=W/f'{n}_seed43_fold4';m=j(d/'metadata.json');assert sha(d/'last.pt')==m['checkpoint_sha256'];net=(spatial_model(n) if n in ('radial_residual','quadrant_control') else model(n)).to(dev);ck=torch.load(d/'last.pt',map_location='cpu',weights_only=True);net.load_state_dict(ck['model']);net.eval();mods[n]=net
 def evaluate(tag,b):
  for n,net in mods.items():
   p,t=train.predict(net,b,dev,16,False);clean=pd.read_csv(W/f'{n}_seed43_fold4'/'ordinary.csv')[PC].to_numpy();q=va[C].copy();q[PC]=p;q.to_csv(o/f'{n}_{tag}.csv',index=False);m=extra_metrics(va.label.to_numpy(),p);m.update(agreement_with_clean=float((p.argmax(1)==clean.argmax(1)).mean()),max_probability_delta=float(abs(p-clean).max()),inference_s=t,images_s=len(b)/t);result.setdefault(n,{})[tag]=m
   if tag in ('rotation90','rotation180','rotation270'):assert m['max_probability_delta']<1e-5
 for k in (1,2,3):evaluate(f'rotation{k*90}',np.rot90(a,k,axes=(-2,-1)).copy())
 evaluate('rotation37',nd.rotate(a,37,axes=(-2,-1),reshape=False,order=1,mode='constant'));evaluate('shift2',nd.shift(a,(0,0,2,2),order=0,mode='constant'))
 for tag in ['BGR','blur_sigma1_5','noise_sd5']:
  b=[]
  for id in va.id:
   im=np.asarray(Image.open(ROOT/'data/train'/f'{id}.png').convert('RGB'));z=im[...,::-1].copy() if tag=='BGR' else nd.gaussian_filter(im.astype(float),(1.5,1.5,0)).astype(np.uint8) if tag=='blur_sigma1_5' else np.clip(im.astype(float)+rng.normal(0,5,im.shape),0,255).astype(np.uint8);b.append(normalized(z,128)[0].numpy())
  evaluate(tag,np.stack(b))
 dump(O/'stress_results.json',result);print('STRESS COMPLETE',{n:{k:round(v['weighted_f1'],5) for k,v in m.items()} for n,m in result.items()},flush=True)
if __name__=='__main__':main(sys.argv[1:])
