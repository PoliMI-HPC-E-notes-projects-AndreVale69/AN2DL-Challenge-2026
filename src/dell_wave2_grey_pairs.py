"""Strict direct development-only grey pair eligibility; no transitive-only correction.
Thresholds fixed before scoring; based on prior corruption physics, not classifier F1.
No certainty claim: clean label and noise process remain hypotheses.
"""
import hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/runs/dell/wave2/grey_pair_audit_v2'
MAN='99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9'
SPL='bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db'
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def img(i):
    with Image.open(ROOT/'data/train'/f'{i}.png') as p:return np.array(p.convert('RGB'),dtype=np.float32)
def corr(a,b):
    a=a.ravel()-a.mean();b=b.ravel()-b.mean();return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12))
def sm(a):return gaussian_filter(a.mean(2),2)[::4,::4]
def fit(x,y):
    gains=[];offsets=[];noise=[]
    for c in range(3):
        u=x[::2,::2,c].ravel();v=y[::2,::2,c].ravel();ok=(u<110)&(v>4)&(v<245)
        if ok.sum()<500:return None
        u=u[ok];v=v[ok];a=float(np.mean((u-u.mean())*(v-v.mean()))/(np.var(u)+1e-10));b=float(v.mean()-a*u.mean())
        gains.append(a);offsets.append(b);noise.append(float(np.std(v-a*u-b)))
    pred=np.clip(x*np.array(gains,np.float32)+np.array(offsets,np.float32),0,255)
    a,b=sm(pred),sm(y)
    rmse=float(np.sqrt(np.mean((pred-y)**2)))
    cs=corr(a,b)
    # Test all D4 alignments against identical photometric prediction.
    alt=max(corr(np.rot90(a,k),b) for k in (1,2,3))
    alt=max(alt,max(corr(np.rot90(a[:,::-1],k),b) for k in range(4)))
    checks=dict(corr=cs>=.985,rmse=rmse<=12,photometry=min(gains)>=1.45 and max(gains)<=2.7 and np.ptp(gains)<=.35 and min(offsets)>=-15 and max(offsets)<=22,noise=min(noise)>=3 and max(noise)<=12,identity=cs>=alt-1e-5)
    return dict(gain_r=gains[0],gain_g=gains[1],gain_b=gains[2],offset_r=offsets[0],offset_g=offsets[1],offset_b=offsets[2],noise_r=noise[0],noise_g=noise[1],noise_b=noise[2],rmse=rmse,aligned_clipped_smoothed_corr=cs,best_nonidentity_corr=alt,passes=all(checks.values()),failure=';'.join(k for k,v in checks.items() if not v))
def main():
    OUT.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    mp=ROOT/'outputs/manifests/data_manifest_v1.csv';sp=ROOT/'outputs/splits/split_v1.csv'; cp=ROOT/'outputs/runs/dell/manifest_audit_direct_v1/grey_label_corrections_candidates_v1.csv'
    assert sha(mp)==MAN and sha(sp)==SPL
    m=pd.read_csv(mp).set_index('id');assert m.groupby('group').fold.nunique().max()==1
    c=pd.read_csv(cp);assert len(c)==721 and c.id.is_unique and (c.fold!=0).all()
    rows=[];pairs=[]
    for i,r in enumerate(c.itertuples(index=False)):
        y=img(r.id);assert m.loc[r.id,'grey'] and m.loc[r.id,'fold']==r.fold
        normals=r.normal_ids.split(';')
        assert all(m.loc[j,'fold']==r.fold and m.loc[j,'group']==r.group and m.loc[j,'label']==r.proposed_label and not m.loc[j,'grey'] and m.loc[j,'overlay_decision']=='clean' and not m.loc[j,'blank'] for j in normals)
        assert {2:3,3:2,5:6,6:5}[r.original_label]==r.proposed_label
        evidence=[]
        for j in normals:
            x=img(j); q=fit(x,y)
            if q is not None:
                q.update(grey_id=r.id,clean_id=j,fold=int(r.fold),group=int(r.group));evidence.append(q);pairs.append(q)
        best=min(evidence,key=lambda z:(not z['passes'],z['rmse'])) if evidence else {}
        accept=bool(best.get('passes',False))
        row=dict(grey_id=r.id,fold=int(r.fold),group=int(r.group),original_label=int(r.original_label),proposed_label=int(r.proposed_label),normal_ids=r.normal_ids,accepted=accept,reason='direct_aligned_gain_noise_match' if accept else best.get('failure','insufficient_unsaturated_pixels'),eligible_clean_ids=';'.join(q['clean_id'] for q in evidence if q['passes']))
        row.update({k:v for k,v in best.items() if k not in ('grey_id','fold','group','passes','failure')})
        rows.append(row)
        if (i+1)%100==0:print(i+1,'/',len(c),'accepted',sum(q['accepted'] for q in rows),flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'grey_corrections_v2.csv',index=False);pd.DataFrame(pairs).to_csv(OUT/'direct_pair_evidence.csv',index=False)
    result=dict(candidates=len(frame),accepted=int(frame.accepted.sum()),rejected=int((~frame.accepted).sum()),by_fold=frame.groupby('fold').accepted.agg(['sum','count']).to_dict('index'),seconds=time.perf_counter()-start,manifest_sha256=MAN,split_sha256=SPL,input_candidate_sha256=sha(cp),correction_sha256=sha(OUT/'grey_corrections_v2.csv'),thresholds={'smoothed_clipped_corr_min':.985,'raw_clipped_rmse_max':12,'gain_range':[1.45,2.7],'gain_channel_spread_max':.35,'offset_range':[-15,22],'noise_std_range':[3,12],'identity_best_d4_tolerance':1e-5},limitations='Probabilistic direct evidence; thresholds derived from previous development research, not independently validated. No outer images opened. Labels unchanged in original files.')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
