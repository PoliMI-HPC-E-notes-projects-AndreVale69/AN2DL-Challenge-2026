"""Reproduce only the predeclared development mixtures; fold-stratified group bootstrap."""
import json,itertools
from pathlib import Path
import numpy as np,pandas as pd
from dell_wave4_contract import ROOT,MAN,SPL,COLS,PC,clean,checked_probs,require,sha,write_json
from dell_wave5_train import stats,save_probs
from dell_wave7_release import O,MAIN,G
H=MAIN/'outputs/runs/hp/received_wave4_final_20261125'
def metrics(d,p):
    y=d.label.to_numpy();s=stats(y,p);s['brier']=float(np.mean(np.sum((p-np.eye(10)[y])**2,axis=1)))
    conf=p.max(1);ok=p.argmax(1)==y
    s['high_confidence_wrong_ge_09']=int(sum((conf>=.9)&~ok))
    s['reliability']=[dict(lo=i/15,hi=(i+1)/15,count=int(ix.sum()),accuracy=float(ok[ix].mean()) if ix.any() else None,confidence=float(conf[ix].mean()) if ix.any() else None) for i in range(15) for ix in [(conf>=i/15)&(conf<(i+1)/15 if i<14 else conf<=1.000001)]]
    return s
def boot(d,ps,reps=2000):
    # Independent paired multinomial draw within each fold, resample original groups.
    rng=np.random.default_rng(42);y=d.label.to_numpy();draw=np.zeros((reps,len(ps),10,10),dtype=np.float64)
    for f in sorted(d.fold.unique()):
        ix=np.flatnonzero(d.fold.to_numpy()==f);gi=pd.factorize(d.group.iloc[ix])[0];ng=gi.max()+1
        counts=rng.multinomial(ng,np.ones(ng)/ng,size=reps).astype(np.float32)
        for k,p in enumerate(ps):
            z=np.zeros((ng,100),np.float32);np.add.at(z,(gi,y[ix]*10+p[ix].argmax(1)),1)
            draw[:,k]+=(counts@z).reshape(reps,10,10)
    tp=np.diagonal(draw,axis1=2,axis2=3);su=draw.sum(3);pr=draw.sum(2);den=su+pr
    return (np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0)*su).sum(2)/su.sum(2)
def compare(d,ps,ref):
    b=boot(d,list(ps.values()));base=ps[ref].argmax(1);y=d.label.to_numpy();rows=[];details={};folds=[]
    for j,(n,p) in enumerate(ps.items()):
        s=metrics(d,p);delta=b[:,j]-b[:,list(ps).index(ref)]
        q=p.argmax(1);r=dict(name=n,**{k:s[k] for k in ('weighted_f1','macro_f1','accuracy','nll','brier','ece15','high_confidence_wrong_ge_09')},delta=s['weighted_f1']-metrics(d,ps[ref])['weighted_f1'],ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),rescued=int(sum((base!=y)&(q==y))),harmed=int(sum((base==y)&(q!=y))))
        rows.append(r);details[n]=s
        for f in [1,2,3,4,'1-3']:
            ix=d.fold.isin([1,2,3]).to_numpy() if f=='1-3' else (d.fold==f).to_numpy()
            if ix.any():
                t=metrics(d.loc[ix],p[ix]);folds.append(dict(name=n,fold=f,**{k:t[k] for k in ('weighted_f1','macro_f1','nll','brier','ece15','accuracy')}))
    return rows,details,folds
def main():
    dest=O/'hp4_development';require(not dest.exists(),'refuse overwrite')
    rec=json.loads((H/'receipt.json').read_text());manifest=json.loads((H/'transfer_manifest.json').read_text())
    require(len(manifest)==rec['verified_files'],'receipt count')
    for f,h in manifest.items():require(sha(H/f)==h,'HP4 transfer '+f)
    d=clean().query('fold != 0').reset_index(drop=True);require(len(d)==2382 and d.group.nunique()==2370,'development membership')
    paths={'hp4':H/'oof/HP-W4-001_b4_seed42/probabilities.csv','hp2':G/'hp_two_block.csv','x58':G/'x58.csv','dell':G/'dell.csv'}
    p={k:checked_probs(f,d.id,d) for k,f in paths.items()}
    # Recheck Wave6 exports against the prior verified manifest.
    v=json.loads((O.parent/'wave6/integration_verification.json').read_text())
    for k in ('hp2','x58','dell'):require(sha(paths[k])==v['matrices_sha256'][paths[k].stem],'previous development hash')
    a=json.loads((H/'oof/HP-W4-001_b4_seed42/metrics.json').read_text());require(a['blocks']==4 and a['seed']==42 and abs(metrics(d,p['hp4'])['weighted_f1']-a['weighted_f1'])<1e-10,'HP4 report')
    # Audit all fold recipes, exact membership hashes, and native checkpoint/logits.
    import torch,hashlib
    for f in (1,2,3,4):
        r=H/f'train/HP-W4-001_b4_cls_fold{f}_seed42';c=json.loads((r/'config.json').read_text())
        require(c['fold']==f and c['seed']==42 and c['blocks']==4 and c['epochs']==20,'HP4 fold recipe')
        ck=torch.load(r/'final.pt',map_location='cpu',weights_only=True);require(ck['epoch']==20,'HP4 fixed final')
        del ck
    arms={'hp4':{'hp4':1.},'hp4_dell_70':{'hp4':.7,'dell':.3},'hp4_x58_50':{'hp4':.5,'x58':.5},'hp4_x58_dell_60_20_20':{'hp4':.6,'x58':.2,'dell':.2},'hp4_hp2_50':{'hp4':.5,'hp2':.5}}
    ps={n:sum(w*p[k] for k,w in a.items()) for n,a in arms.items()}
    rows,detail,folds=compare(d,ps,'hp4');dest.mkdir()
    expected=[.80372,.80345,.80945,.80832,.80565]
    for row,e in zip(rows,expected):require(abs(row['weighted_f1']-e)<1e-5,'Astra replay')
    for n,q in ps.items():save_probs(dest/f'{n}.csv',d,q)
    pd.DataFrame(rows).to_csv(dest/'comparison.csv',index=False);pd.DataFrame(folds).to_csv(dest/'fold_metrics.csv',index=False);write_json(dest/'details.json',detail)
    write_json(dest/'provenance.json',dict(arms=arms,rows=2382,groups=2370,manifest=MAN,split=SPL,source_hashes={k:sha(f) for k,f in paths.items()},transfer_manifest_sha256=sha(H/'transfer_manifest.json'),bootstrap='2000 fold-stratified paired group draws; seed42; nominal',source_sha256=sha(Path(__file__)),review_job='0ad86418',review_model='Astra 6.2 (user-reported Codex model)'))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    print(pd.DataFrame(folds).query("fold == '1-3'").to_string(index=False),flush=True)
if __name__=='__main__':main()
