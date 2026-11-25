"""D4 consistency, per-class changes, calibration diagnostics; no fitting."""
import json,time
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,log_loss
from dell_wave3_ensemble import W,ref,align,sha,score,write
def main():
    t=time.perf_counter();d=ref();y=d.label.to_numpy();p=W/'rotation_inference';out=W/'rotation_diagnostics';out.mkdir(exist_ok=False);rows=[];cls=[];cals=[]
    for name in ('image','hybrid'):
        with np.load(p/f'{name}_views.npz',allow_pickle=False) as z:
            assert np.array_equal(z['ids'],d.id.to_numpy(dtype=str));v=z['probabilities']
        c4=v[:4].mean(0);reflect=v[4:].mean(0);d4=v.mean(0)
        rows.append(dict(model=name,rotation_single_view_label_agreement=float(np.mean(v[1:4].argmax(2)==v[0].argmax(1))),rotation_single_view_mean_abs_delta=float(np.mean(abs(v[1:4]-v[0]))),reflection_paired_view_label_agreement=float(np.mean(v[4:].argmax(2)==v[:4].argmax(2))),reflection_paired_mean_abs_delta=float(np.mean(abs(v[4:]-v[:4]))),c4_vs_reflected_c4_agreement=float(np.mean(c4.argmax(1)==reflect.argmax(1))),c4_vs_reflected_c4_mean_abs_delta=float(np.mean(abs(c4-reflect))),d4_permutation_max_abs=float(np.max(abs(d4-v[[4,5,6,7,0,1,2,3]].mean(0))))))
        for label in range(10):
            vals={nm:f1_score(y,q.argmax(1),labels=[label],average='macro',zero_division=0) for nm,q in [('single',v[0]),('c4',c4),('d4',d4)]}
            cls.append(dict(model=name,label=label,support=int(sum(y==label)),**vals,c4_delta=vals['c4']-vals['single'],d4_delta=vals['d4']-vals['single']))
    def cal(name,q):
        pred=q.argmax(1);conf=q.max(1);correct=pred==y;edges=np.linspace(0,1,16);ece=0.
        for j in range(15):
            ix=(conf>=edges[j])&(conf<(edges[j+1]) if j<14 else conf<=1)
            if ix.any():ece+=ix.mean()*abs(conf[ix].mean()-correct[ix].mean())
        return dict(name=name,weighted_f1=score(y,q)['weighted_f1'],nll=log_loss(y,q,labels=np.arange(10)),brier=float(np.mean(np.sum((q-np.eye(10)[y])**2,axis=1))),ece_15_equal_width=float(ece),mean_confidence=float(conf.mean()),accuracy=float(correct.mean()))
    for name in ('image_single','image_c4','image_d4','hybrid_single','hybrid_c4','hybrid_d4','hp','physical','reference','ensemble_image_d4','ensemble_hybrid_c4','ensemble_hybrid_d4'):
        q=align(pd.read_csv(p/f'{name}_oof.csv'),d);cals.append(cal(name,q))
    pd.DataFrame(rows).to_csv(out/'consistency.csv',index=False);pd.DataFrame(cls).to_csv(out/'per_class_deltas.csv',index=False);pd.DataFrame(cals).to_csv(out/'calibration_diagnostics.csv',index=False)
    write(out/'config.json',dict(method='actual D4 view probabilities, orbit permutation invariance algebraic not an independent extra inference test; fixed no fitted calibration',source=sha(p/'config.json'),seconds=time.perf_counter()-t))
    print(pd.DataFrame(rows).to_string(index=False),pd.DataFrame(cls).to_string(index=False),pd.DataFrame(cals).to_string(index=False),sep='\n',flush=True)
if __name__=='__main__':main()
