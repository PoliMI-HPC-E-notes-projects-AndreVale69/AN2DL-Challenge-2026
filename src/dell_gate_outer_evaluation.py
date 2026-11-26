"""One consolidated outer comparison after explicit authorization.
No training or image reading. Requires fresh, approved all-development-fit exports.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,classification_report,confusion_matrix
from dell_wave4_contract import clean,approval,checked_probs,require,sha,write_json
def main():
    p=argparse.ArgumentParser();p.add_argument('--approval',required=True);p.add_argument('--approval-sha256',required=True);p.add_argument('--member',action='append',nargs=3,metavar=('NAME','CSV','PROVENANCE'),required=True);p.add_argument('--output',required=True);a=p.parse_args()
    c=approval(a.approval,a.approval_sha256,'outer');out=Path(a.output);require(not out.exists(),'refuse overwrite; one consolidated evaluation')
    candidates=c['outer_candidates'];require('hp_only' in candidates and len(candidates)<=3,'approved candidates')
    names=set().union(*(set(w) for w in candidates.values()));require(len(a.member)==len(names) and set(v[0] for v in a.member)==names,'member exports mismatch')
    d=clean().query('fold == 0').reset_index(drop=True);y=d.label.to_numpy();probs={};sources={}
    for name,path,meta in a.member:
        m=json.loads(Path(meta).read_text());require(m.get('scope')=='outer' and m.get('member')==name and m.get('approval_sha256')==a.approval_sha256 and m.get('training_manifest_sha256')==c['training_manifest_sha256']['outer'] and m.get('probabilities_sha256')==sha(path) and bool(m.get('checkpoint_sha256s')),'outer export provenance')
        probs[name]=checked_probs(path,d.id,d);sources[name]=m
    allp={};rows=[];detail={}
    for name,w in candidates.items():
        require(all(v>=0 for v in w.values()) and np.isclose(sum(w.values()),1),'candidate weights')
        q=sum(v*probs[k] for k,v in w.items());z=q.argmax(1);allp[name]=q
        rows.append(dict(name=name,weighted_f1=f1_score(y,z,average='weighted'),macro_f1=f1_score(y,z,average='macro')))
        detail[name]=dict(per_class=classification_report(y,z,labels=np.arange(10),output_dict=True,zero_division=0),confusion=confusion_matrix(y,z,labels=np.arange(10)).tolist())
    rng=np.random.default_rng(42);g=[np.flatnonzero(d.group.to_numpy()==k) for k in d.group.unique()];bs={k:[] for k in allp};base=allp['hp_only'].argmax(1)
    for _ in range(2000):
        ix=np.concatenate([g[j] for j in rng.integers(len(g),size=len(g))]);b=f1_score(y[ix],base[ix],average='weighted')
        for k,q in allp.items():bs[k].append(f1_score(y[ix],q.argmax(1)[ix],average='weighted')-b)
    baseline=next(r for r in rows if r['name']=='hp_only');rule=c['decision_rule'];eligible=[];review=[]
    for r in rows:
        k=r['name'];r.update(delta=r['weighted_f1']-baseline['weighted_f1'],low=float(np.quantile(bs[k],.025)),high=float(np.quantile(bs[k],.975)))
        if k!='hp_only' and r['delta']>=rule['min_weighted_gain'] and r['macro_f1']>=baseline['macro_f1']:
            if r['low']>0:eligible.append(r)
            else:review.append(r)
    cost=c.get('estimated_inference_minutes',{})
    if eligible:
        best=max(r['weighted_f1'] for r in eligible);close=[r for r in eligible if best-r['weighted_f1']<=rule.get('practical_tie_margin',.002)]
        chosen=min(close,key=lambda r:(cost.get(r['name'],float('inf')),len(candidates[r['name']]),-r['weighted_f1']))['name']
    else:chosen='hp_only'
    out.mkdir(parents=True);pd.DataFrame(rows).to_csv(out/'outer_metrics.csv',index=False);write_json(out/'details.json',detail);write_json(out/'decision.json',dict(recommended=chosen,review_if_ci_crosses_zero=review,requires_team_final_selection=True,weights=candidates[chosen],approval_sha256=a.approval_sha256,sources=sources,limitation='fold0 previously used for historical assessments; not pristine; no further tuning',decision_rule=rule))
    print(pd.DataFrame(rows).to_string(index=False));print('conservative recommendation',chosen,'; team authorization required')
if __name__=='__main__':main()
