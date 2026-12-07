"""Portable batched inference and Kaggle-format export. Test path is explicitly gated.
No Kaggle API submission functionality. Default is a development-only replay.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from hp_foundation import ROOT,MEAN,STD,sha,load_image
from hp_wave2 import DEVICE,W2,dev,backbone,sync,reset,hardware,atomic_json,WEIGHT_HASH
from hp_wave3 import W3,aggregate,save,PC
from hp_wave3_train import AdaptedClassifier

def load_checkpoint(path):
    state=torch.load(path,map_location="cpu",weights_only=True)
    if "config" in state:cfg=state["config"]
    else:
        cfg=json.loads((Path(path).parent/"config.json").read_text())
    assert state["epoch"]==cfg["epochs"]==20
    assert cfg["model"]["checkpoint_sha256"]==WEIGHT_HASH["base"]
    m,_=backbone("base"); net=AdaptedClassifier(m,cfg["pooling"],cfg.get("blocks",cfg.get("trainable_blocks"))).to(DEVICE)
    net.restore(state["state"]);net.eval()
    return net,cfg

def image_from_path(path):
    with Image.open(path) as im:
        a=np.asarray(im.convert("RGB").resize((224,224),Image.Resampling.BICUBIC),np.float32)/255.
    return torch.from_numpy(((a-MEAN)/STD).transpose(2,0,1).copy())

def predict(net,ids,loader,views,mode,batch):
    pp=[];reset();sync();t=time.perf_counter()
    with torch.inference_mode():
        for i in range(0,len(ids),batch):
            x=torch.stack([loader(j) for j in ids[i:i+batch]]).to(DEVICE);ls=[]
            for v in range(views):
                y=torch.rot90(x,v%4,(-2,-1));y=y.flip(-1) if v>=4 else y
                ls.append(net.images(y).cpu().numpy())
            pp.append(aggregate(np.stack(ls,1),mode))
    sync();dt=time.perf_counter()-t
    return np.concatenate(pp),dict(seconds=dt,images_per_second=len(ids)/dt,views=views,aggregation=mode,hardware=hardware())

def submission(ids,probs):
    assert len(ids)==len(set(ids))==len(probs) and probs.shape[1]==10
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-5)
    return pd.DataFrame(dict(id=ids,label=probs.argmax(1).astype(int)))

def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",nargs="+",required=True);p.add_argument("--scope",choices=["development","test"],default="development");p.add_argument("--authorize-test-inference",action="store_true");p.add_argument("--views",type=int,choices=[1,4,8],default=4);p.add_argument("--aggregation",choices=["prob","logit"],default="prob");p.add_argument("--batch",type=int,default=16);p.add_argument("--limit",type=int,default=16);p.add_argument("--output",required=True);a=p.parse_args();torch.set_num_threads(4)
    out=Path(a.output).resolve();assert out.is_relative_to(W3.resolve());assert not out.exists()
    configs=[];prob=[];runtime=[];ids=None;d=None
    if a.scope=="test":
        assert a.authorize_test_inference,"Team approval required; do not run during Wave 3"
        template=pd.read_csv(ROOT/"data/sample_submission.csv")
        assert list(template.columns)==["id","label"] and len(template)==14736 and template.id.is_unique
        ids=template.id.tolist();loader=lambda id:image_from_path(ROOT/"data/test"/f"{id}.png")
    else:
        loader=lambda id:load_image(id,224)
    for path in a.checkpoint:
        net,cfg=load_checkpoint(path)
        if a.scope=="development":
            assert cfg["fold"] in (1,2,3,4)
            candidate=dev();candidate=candidate[candidate.fold.eq(cfg["fold"])].iloc[:a.limit].reset_index(drop=True)
            if ids is None:d=candidate;ids=d.id.tolist()
            else:assert ids==candidate.id.tolist(),"Development ensemble requires the same held-out fold"
        x,rt=predict(net,ids,loader,a.views,a.aggregation,a.batch);prob.append(x);runtime.append(rt);configs.append(dict(checkpoint_sha256=sha(Path(path)),config=cfg));del net
        if DEVICE.type=="cuda":torch.cuda.empty_cache()
    probs=np.mean(prob,0);out.mkdir(parents=True)
    if a.scope=="development":
        save(out,d,probs,dict(checkpoints=configs,runtime=runtime))
        sub=submission([f"synthetic_{i:05d}" for i in range(len(ids))],probs);sub.to_csv(out/"submission_format_smoke.csv",index=False)
    else:
        frame=pd.DataFrame(probs,columns=PC);frame.insert(0,"id",ids);frame.to_csv(out/"probabilities.csv",index=False)
        sub=submission(ids,probs);assert sub.id.equals(template.id);sub.to_csv(out/"submission.csv",index=False)
    atomic_json(out/"provenance.json",dict(scope=a.scope,checkpoints=configs,runtime=runtime,views=a.views,aggregation=a.aggregation,submission_created=a.scope=="test",uploaded=False));print("INFERENCE COMPLETE",a.scope,len(ids),runtime,flush=True)
if __name__=="__main__":main()
