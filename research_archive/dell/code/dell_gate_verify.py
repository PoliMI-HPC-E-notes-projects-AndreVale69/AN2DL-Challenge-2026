"""Verify native smoke outputs and synthetic submission format without any test pixels.
Only save a smoke report, not a candidate test prediction file.
"""
import tempfile,json
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from dell_wave4_contract import ROOT,PC,clean,template,checked_probs,approval,require,sha,write_json
from dell_gate_smoke_contract import smoke_rows
from submission_validation import validate
from dell_gate_audit import verify_bundle
from dell_wave4_physical import features,predict,F
W=ROOT/'outputs/runs/dell/wave4';G=W/'final_gate'
def validate_optimizer(path,model_key):
    s=torch.load(path,map_location='cpu',weights_only=True)
    require(s['epoch']==1 and s['config']['smoke_only'],'not smoke checkpoint')
    opt=s['optimizer'];require(len(opt['state'])>0,'optimizer state missing')
    require(all(int(v['step'].item())==1 for v in opt['state'].values() if 'step' in v),'optimizer step counter')
    require(all(torch.isfinite(x).all().item() for x in s[model_key].values()),'nonfinite checkpoint')
    # Restore optimizer state on a tiny same-shape group of real checkpoint parameter tensors.
    # The native model restore was separately tested; this checks serialized Adam moments and steps.
    groups=[];idx=opt['state'];entries=[]
    for g in opt['param_groups']:
        ps=[]
        for i in g['params']:
            st=idx.get(i)
            if st is None:ps.append(torch.nn.Parameter(torch.zeros(1)))
            else:ps.append(torch.nn.Parameter(torch.zeros_like(st['exp_avg'])))
        groups.append(dict(params=ps,lr=g['lr']))
        entries.extend(ps)
    o=torch.optim.AdamW(groups);o.load_state_dict(opt)
    require(len(o.state)==len(idx),'optimizer restore state count')
    require(all(int(v['step'].item())==1 for v in o.state.values() if 'step' in v),'restored optimizer step')
    return dict(checkpoint_sha256=sha(path),optimizer_states=len(idx),optimizer_restored=True,step=1)
def main():
    torch.set_num_threads(2)
    tr,va=smoke_rows();p=G/'hp_native_smoke_verified';x=G/'x58_native_smoke_verified';op=G/'hp_native_smoke_optimizer'
    for r in (p,x,op):verify_bundle(r)
    paths={'dell':G/'dell_smoke','hp':p/'outputs/runs/hp/final_gate/hp_smoke','x58':x/'outputs/runs/x58/final_gate/x58_smoke_v2'}
    ps={};report={}
    for k,r in paths.items():
        s=json.loads((r/'smoke_result.json').read_text());require(s['smoke_only'] and s['actual_optimizer_updates']==1 and s['restoration_max_delta']==0,'native smoke status')
        require(sha(r/'probabilities.csv')==s['probabilities_sha256'],'smoke probability hash')
        require(pd.read_csv(r/'train_ids.csv').equals(tr),'smoke training IDs')
        ps[k]=checked_probs(r/'probabilities.csv',va.id,va);report[k]=s
    report['dell']['optimizer']=validate_optimizer(paths['dell']/'last.pt','model')
    report['hp']['optimizer']=validate_optimizer(op/'outputs/runs/hp/final_gate/hp_smoke/last.pt','state')
    report['x58']['optimizer']=validate_optimizer(paths['x58']/'last.pt','model')
    old=ROOT.parent/'AN2DL-Challenge-2026/outputs/runs/x58/received_wave1_fixed_schedule_20261125/fold4/X58-010_shared_c4_128_seed42/ordinary.csv'
    oo=pd.read_csv(old).set_index('id').loc[va.id,PC].to_numpy();rr=checked_probs(paths['x58']/'original_replay.csv',va.id,va)
    dd=float(np.max(abs(rr-oo)));require(dd<2e-4,'X58 native replay mismatch');report['x58']['legacy_replay_max_delta']=dd
    # Physical: train-only standardization and 20 examples (two per class), heldout smoke ids.
    d=clean().query('fold == 1').groupby('label',group_keys=False).head(2).sort_values('id');require(len(d)==20 and d.label.nunique()==10 and not set(d.group)&set(va.group),'physical smoke rows')
    cols=json.loads((F/'config.json').read_text())['scalar_columns'];xx=features(d.id,'train',cols);xt=features(va.id,'development',cols);sc=StandardScaler().fit(xx);lr=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,random_state=42).fit(sc.transform(xx),d.label)
    with tempfile.TemporaryDirectory() as td:
        td=Path(td);cp=td/'physical.npz';np.savez(cp,coef=lr.coef_,intercept=lr.intercept_,mean=sc.mean_,scale=sc.scale_,classes=lr.classes_)
        q=predict(xt,np.load(cp,allow_pickle=False));delta=float(np.max(abs(q-lr.predict_proba(sc.transform(xt)))));require(delta<1e-12,'physical restore')
        report['physical']=dict(train_rows=len(d),eval_rows=len(va),restoration_max_delta=delta,fit_iterations=int(lr.n_iter_[0]))
        # Real model smoke outputs: strict IDs and class order already checked, average probabilities.
        mix=(ps['hp']+ps['dell']+ps['x58'])/3;frame=va.copy();frame[PC]=mix;frame['pred']=mix.argmax(1);frame.to_csv(td/'native_smoke.csv',index=False)
        require(np.allclose(checked_probs(td/'native_smoke.csv',va.id,va),mix,atol=1e-12),'cross machine merge')
        report['native_cross_machine_merge']=dict(rows=len(va),members=list(ps),normalized=True,verified=True)
        # Synthetic fixture intentionally uses official IDs but fabricated probability vectors,
        # never image-derived predictions; temporary files removed automatically.
        t=template();rng=np.random.default_rng(42);prob=rng.random((len(t),10));prob/=prob.sum(1,keepdims=True)
        f=t[['id']].copy();f[PC]=prob;f.to_csv(td/'synthetic_probabilities.csv',index=False);sub=t[['id']].copy();sub['label']=prob.argmax(1);sub.to_csv(td/'synthetic_submission.csv',index=False)
        result=validate(td/'synthetic_submission.csv',td/'synthetic_probabilities.csv')
        require(result['valid'] and result['rows']==14736,'synthetic validator')
        rejects={}
        for name,bad in [('duplicate_id',pd.concat([sub.iloc[:-1],sub.iloc[:1]],ignore_index=True)),('missing_id',sub.iloc[:-1]),('wrong_order',sub.iloc[::-1]),('invalid_label',sub.assign(label=10)),('argmax_disagreement',sub.assign(label=(sub.label+1)%10))]:
            bad.to_csv(td/'bad.csv',index=False)
            try:validate(td/'bad.csv',td/'synthetic_probabilities.csv')
            except (ValueError,KeyError):rejects[name]=True
            else:raise AssertionError(name)
        report['synthetic_submission']=dict(synthetic_only=True,official_schema=True,rows=result['rows'],valid=True,rejections=rejects,temporary_fixture_deleted=True)
    cfg=G/'smoke_config.json'
    for scope in ('outer','final','test'):
        try:approval(cfg,sha(cfg),scope)
        except ValueError:report['blocked_'+scope]=True
        else:raise AssertionError('smoke granted authorization')
    # Paired comparison against new HP two-seed reference (same predefined weights, no search).
    d=clean().query('fold != 0').reset_index(drop=True);path=G/'hp_incremental_oof'
    base=checked_probs(path/'hp2seed.csv',d.id,d).argmax(1);y=d.label.to_numpy();gi=pd.factorize(d.group)[0];ng=len(set(gi));rng=np.random.default_rng(42);draw=rng.multinomial(ng,np.ones(ng)/ng,size=2000).astype(np.float32)
    def boot(pred):
        c=np.zeros((ng,100),np.float32);np.add.at(c,(gi,y*10+pred),1)
        z=(draw@c).reshape(-1,10,10);tp=np.diagonal(z,axis1=1,axis2=2);sup=z.sum(2);den=sup+z.sum(1)
        return (np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0)*sup).sum(1)/sup.sum(1)
    b=boot(base);comp=[]
    for name in ('hp2seed_dell70','hp2seed_dell_physical80'):
        pred=checked_probs(path/f'{name}.csv',d.id,d).argmax(1);diff=boot(pred)-b
        comp.append(dict(candidate=name,reference='hp2seed',delta=f1_score(y,pred,average='weighted')-f1_score(y,base,average='weighted'),ci95=np.quantile(diff,[.025,.975]).tolist(),rescued=int(sum((base!=y)&(pred==y))),harmed=int(sum((base==y)&(pred!=y)))))
    write_json(G/'paired_vs_hp2seed.json',comp)
    report['scope']='development-only smoke; no competition pixels, outer evaluation or actual submission predictions'
    write_json(G/'end_to_end_smoke_report.json',report);print(json.dumps({k:v for k,v in report.items() if k not in paths},indent=2));print(comp)
if __name__=='__main__':main()
