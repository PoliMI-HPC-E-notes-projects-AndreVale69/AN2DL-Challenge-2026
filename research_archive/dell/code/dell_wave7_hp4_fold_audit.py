"""Extra native HP4 membership and per-view replay audit."""
import hashlib
import numpy as np,pandas as pd,torch
from dell_wave4_contract import MAN,SPL,COLS,PC,clean,checked_probs,require,sha,write_json
from dell_wave7_analysis import H,O
from dell_wave7_release import read
def main():
    d=clean().query('fold != 0').reset_index(drop=True);parts=[];report={}
    for f in (1,2,3,4):
        r=H/f'train/HP-W4-001_b4_cls_fold{f}_seed42';c=read(r/'config.json');m=read(r/'metrics.json');tr=d[d.fold!=f];va=d[d.fold==f].reset_index(drop=True)
        require(c['manifest_sha256']==MAN and c['split_sha256']==SPL and c['pooling']=='cls' and c['blocks']==4 and c['seed']==42 and c['fold']==f and c['epochs']==20 and c['inference']=='C4 probability','HP4 recipe')
        require(c['train_count']==len(tr) and c['val_count']==len(va) and set(tr.group).isdisjoint(va.group),'group separation')
        for a,k in [(tr,'train_ids_sha256'),(va,'validation_ids_sha256')]:require(hashlib.sha256('\n'.join(a.id).encode()).hexdigest()==c[k],'membership')
        require(sha(H/'reproduction/hp_wave4_train.py')==c['script_sha256'],'source')
        ck=torch.load(r/'final.pt',map_location='cpu',weights_only=True);require(ck['epoch']==20 and ck['config']==c and sha(r/'final.pt')==m['checkpoint_sha256'],'checkpoint')
        require(len(read(r/'history.json'))==20,'fixed epoch history')
        p=checked_probs(r/'probabilities.csv',va.id,va)
        with np.load(r/'logits.npz',allow_pickle=False) as a:
            require(np.array_equal(a['ids'],va.id.to_numpy(dtype=str)),'view IDs')
            l=a['c4'];require(l.shape==(len(va),4,10) and np.isfinite(l).all(),'logits')
            q=torch.from_numpy(l).softmax(-1).mean(1).numpy();require(np.allclose(q,p,atol=1e-6,rtol=0),'view replay')
        report[str(f)]=dict(train=len(tr),eval=len(va),groups_disjoint=True,checkpoint_sha256=sha(r/'final.pt'),max_replay_delta=float(np.max(abs(p-q))))
        parts.append(pd.read_csv(r/'probabilities.csv'))
    pooled=pd.concat(parts).set_index('id').loc[d.id,PC].to_numpy();require(np.allclose(pooled,checked_probs(O/'hp4_development/hp4.csv',d.id,d),atol=1e-9),'pooled replay')
    write_json(O/'hp4_development/fold_provenance_audit.json',report);print('HP4 ALL FOLDS VERIFIED',report)
if __name__=='__main__':main()
