"""Paired fold4 screening comparisons, no promotion or training."""
import json,time,argparse
import numpy as np,pandas as pd
from dell_wave3_ensemble import W,ref,align,score,write,save
from sklearn.metrics import f1_score
def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');a=p.parse_args()
    d=ref();d=d[d.fold==4].reset_index(drop=True);y=d.label.to_numpy();t=time.perf_counter()
    rot=W/'rotation_inference';base=W/'ensemble_reference_v1'
    path=W/('screen_analysis_partial' if a.partial else 'screen_analysis');path.mkdir(exist_ok=True)
    def foldprob(p):return align(pd.read_csv(p).query('fold == 4'),d)
    hp=foldprob(base/'hp_oof.csv');physical=foldprob(base/'physical_oof.csv')
    clean={};synthetic={};grey={};summary=[];pairs=[]
    for arm in ('011','012','013','020','021','022','023'):
        r=W/f'DELL-W3-{arm}_fold4_seed42_ep12';mp=r/'metrics.json'
        if not mp.exists():
            if a.partial:continue
            raise RuntimeError('missing '+arm)
        m=json.loads(mp.read_text());c=m['config'];assert c['fold']==4 and c['seed']==42
        tr=pd.read_csv(r/'train_ids.csv');assert set(tr.group).isdisjoint(set(d.group)) and np.isclose(tr.sampling_probability.sum(),1)
        if arm.startswith('02'):assert np.allclose(tr.groupby('group').sampling_probability.sum(),1/tr.group.nunique())
        for view in ('single','c4','d4'):
            if view not in m:continue
            q=align(pd.read_csv(r/f'{view}_predictions.csv'),d);assert np.isclose(score(y,q)['weighted_f1'],m[view]['weighted_f1'])
            clean[(arm,view)]=q
        if arm.startswith('02'):
            synthetic[arm]=align(pd.read_csv(r/'synthetic_predictions.csv'),d)
            g=pd.read_csv(r/'grey_predictions.csv').sort_values('id').reset_index(drop=True);grey[arm]=g
        view='d4' if 'd4' in m else 'single';q=clean[arm,view];ens=(hp+q+physical)/3
        e1=hp.argmax(1)!=y;e2=q.argmax(1)!=y
        summary.append(dict(arm=arm,train_count=c['train_count'],train_groups=c['groups'],trainable=c['trainable'],seconds=m['seconds'],single_f1=m['single']['weighted_f1'],single_macro=m['single']['macro_f1'],c4_f1=m['c4']['weighted_f1'],d4_f1=m.get('d4',{}).get('weighted_f1'),synthetic_f1=m.get('synthetic',{}).get('weighted_f1'),grey_diagnostic_f1=m.get('real_grey_diagnostic',{}).get('weighted_f1'),ensemble_view=view,ensemble_fold4_f1=score(y,ens)['weighted_f1'],hp_error_corr=float(np.corrcoef(e1,e2)[0,1]),hp_errors_rescued=int(sum(e1&~e2)),dell_errors_rescued_by_hp=int(sum(e2&~e1))))
        save(path/f'{arm}_ensemble_fold4.csv',d,ens)
        if arm.startswith('01'):
            for v in ('single','c4','d4'):
                if (arm,v) in clean:pairs.append((arm+' '+v+' vs wave2 hybrid',d,foldprob(rot/f'hybrid_{v}_oof.csv'),clean[arm,v]))
        elif arm!='020' and ('020','single') in clean:
            for v in ('single','c4'):pairs.append((arm+' '+v+' vs 020',d,clean['020',v],clean[arm,v]))
            pairs.append((arm+' synthetic vs 020',d,synthetic['020'],synthetic[arm]))
            g0=grey['020'];gg=grey[arm];assert g0[['id','label','group','fold']].equals(gg[['id','label','group','fold']])
            cols=[f'p{i}' for i in range(10)];pairs.append((arm+' real-grey diagnostic vs 020',g0,g0[cols].to_numpy(),gg[cols].to_numpy()))
    pd.DataFrame(summary).to_csv(path/'summary.csv',index=False)
    out=[]
    for name,dd,p0,p1 in pairs:
        yy=dd.label.to_numpy();g=dd.group.to_numpy();gs=[np.flatnonzero(g==i) for i in np.unique(g)];pred0=p0.argmax(1);pred1=p1.argmax(1)
        f=lambda z,p:f1_score(z,p,average='weighted',zero_division=0)
        rg=np.random.default_rng(42);bs=[]
        for _ in range(1000):
            ix=np.concatenate([gs[j] for j in rg.integers(len(gs),size=len(gs))]);bs.append(f(yy[ix],pred1[ix])-f(yy[ix],pred0[ix]))
        out.append(dict(comparison=name,delta=f(yy,pred1)-f(yy,pred0),low=float(np.quantile(bs,.025)),high=float(np.quantile(bs,.975))))
    pd.DataFrame(out).to_csv(path/'bootstrap.csv',index=False)
    write(path/'config.json',dict(scope='fold4 exploratory screen, fixed schedules, real grey diagnostic labels not ground truth',nboot=1000,seconds=time.perf_counter()-t,partial=a.partial))
    print(pd.DataFrame(summary).to_string(index=False),pd.DataFrame(out).to_string(index=False),sep='\n',flush=True)
if __name__=='__main__':main()
