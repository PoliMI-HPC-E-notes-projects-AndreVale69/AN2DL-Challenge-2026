"""Deterministic checks of metric/bootstrap parity, strict protocol and gate logic without GPU."""
from bench import *
from gates import decision,confirm
from sklearn.metrics import f1_score,log_loss
def main():
 verify_input();a=strict().iloc[:40].copy();y=a.label.to_numpy();rng=np.random.default_rng(1);p=rng.random((len(a),10));p/=p.sum(1,keepdims=True);m=extra_metrics(y,p);assert abs(m['weighted_f1']-f1_score(y,p.argmax(1),average='weighted'))<1e-12 and abs(m['macro_f1']-f1_score(y,p.argmax(1),labels=list(range(10)),average='macro',zero_division=0))<1e-12 and abs(m['nll']-log_loss(y,p,labels=list(range(10))))<1e-12 and abs(m['brier']-np.square(p-np.eye(10)[y]).sum(1).mean())<1e-12
 b,c=bootstrap(a,{'x':p,'y':p},with_classes=True);assert np.array_equal(b['x'],b['y']) and np.array_equal(c['x'],c['y']);assert b['x'].shape==(2000,) and c['x'].shape==(2000,10)
 base=dict(clean=.75,macro=.73,perm_mean=.55,perm_worst=.5,mild_blur=.6,strong_blur=.35,mix=.6,nll=.8,brier=.35,ece=.04,per_class_f1=[.7]*10,support=[30]*10)
 perm={**base,'clean':.751,'perm_mean':.65,'mix':.65,'strong_blur':.4};blur={**perm,'strong_blur':.5}
 r={'policies':{k:dict(summary=v,train_runtime_s=1800) for k,v in [('baseline',base),('perm',perm),('permblur',blur)]}};d=decision(r);assert d['selected']=='permblur' and d['arms']['perm']['promote'];r['policies']['permblur']['summary']['clean']=.70;d=decision(r);assert d['selected']=='perm' and d['mild_trigger']
 dump(O/'qualification/static.json',dict(status='PASS',metric_parity=True,paired_bootstrap_identity=True,gate_fixture_tests=True,scope='synthetic probabilities and official strict metadata only'))
 print('STATIC CHECKS PASS')
if __name__=='__main__':main()
