"""Batched inference and guarded submission CSV creation, not run on competition test data.
Development checkpoint export is handled by export_fixed.py.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.nn import functional as F
from export_fixed import train,make,ROOT
from fit_release import approved_paths

def preprocess(image):
    """Frozen Wave 1 128px noise normalization, asinh stretch, 2x box mean."""
    x=np.asarray(image.convert('RGB')); assert x.shape==(256,256,3)
    z=train.gf.asinh_stretch(train.gf.normalise(x,mode='noise'),3.)
    return z.reshape(128,2,128,2,3).mean((1,3)).transpose(2,0,1).astype(np.float32)

@torch.inference_mode()
def predict_batch(m,x,policy,shared):
    if policy=='ordinary': views=[(0,False)]
    elif policy=='c4': views=[(0,False)] if shared else [(k,False) for k in range(4)]
    elif policy=='d4': views=[(0,False),(0,True)] if shared else [(k,f) for k in range(4) for f in (False,True)]
    else: raise ValueError(policy)
    return torch.stack([F.softmax(m(train.dihedral(x,k,f)).float(),1) for k,f in views]).mean(0)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,nargs='+',required=True); p.add_argument('--policy',choices=['ordinary','c4','d4'],default='ordinary')
    p.add_argument('--manifest',type=Path,required=True); p.add_argument('--split',type=Path,required=True)
    p.add_argument('--sample-submission',type=Path,required=True); p.add_argument('--image-dir',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch',type=int,default=16); p.add_argument('--authorize-test-inference',action='store_true')
    a=p.parse_args()
    if not a.authorize_test_inference: p.error('Test inference explicitly locked; require user authorization')
    if a.batch<=0: p.error('Positive batch required')
    approved_paths(a.manifest,a.split)
    # No directory or image access occurs before authorization and manifest checks.
    if a.out.exists(): raise FileExistsError(a.out)
    sample=pd.read_csv(a.sample_submission); assert list(sample.columns)==['id','label'] and sample.id.is_unique
    device=torch.device('cuda'); models=[]; identities=[]
    for d in a.run:
        cfg=json.loads((d/'config.json').read_text()); cp=d/'last.pt'; ck=torch.load(cp,map_location='cpu',weights_only=False)
        assert cfg['size']==128 and cfg['manifest_hashes']==train.HASHES and ck['epoch']==80
        m=make(cfg['arch']).to(device); m.load_state_dict(ck['model']); m.eval()
        models.append((m,cfg['arch'] in ['multiview','small_shared'])); identities.append(dict(config=cfg,checkpoint_sha256=train.digest(cp)))
    probs=[]; t0=time.perf_counter()
    for j in range(0,len(sample),a.batch):
        imgs=[]
        for i in sample.id.iloc[j:j+a.batch]:
            with Image.open(a.image_dir/f'{i}.png') as im: imgs.append(preprocess(im))
        x=torch.from_numpy(np.stack(imgs)).to(device)
        p=torch.stack([predict_batch(m,x,a.policy,s) for m,s in models]).mean(0)
        probs.append(p.cpu().numpy())
    prob=np.concatenate(probs); assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=1e-5)
    a.out.mkdir(parents=True)
    frame=sample[['id']].copy()
    for i in range(10): frame[f'p{i}']=prob[:,i]
    frame.to_csv(a.out/'probabilities.csv',index=False)
    sample['label']=prob.argmax(1); sample.to_csv(a.out/'submission.csv',index=False)
    train.dump(a.out/'metadata.json',dict(checkpoints=identities,policy=a.policy,elapsed_s=time.perf_counter()-t0,manifest_hashes=train.HASHES,probabilities_sha256=train.digest(a.out/'probabilities.csv'),submission_sha256=train.digest(a.out/'submission.csv'),source_sha256=train.digest(Path(__file__))))
    # No Kaggle submission action is implemented.
if __name__=='__main__': main()
