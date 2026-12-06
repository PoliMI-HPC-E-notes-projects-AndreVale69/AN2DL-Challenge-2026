"""Manual fallback queue if Codex's continuation is unavailable.
Uses the pinned A3 snapshot and independent frozen A4/A5 variants. No leaderboard or test data in development.
"""
from pathlib import Path
import datetime, fcntl, hashlib, json, os, subprocess, sys, time, traceback
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
D=(ROOT/'outputs/runs/dell').resolve()
O=D/'wave10_autonomous_campaign_20261128'
W=D/'wave12_adaptation_integration_20261128'
sys.path.insert(0,str(W/'src'))
import audit as A
M=A.M; FO=A.FO; Y=A.Y
A3=O/'A3_channel_permutation'
REG=O/'EXPERIMENT_REGISTRY.json'
DEADLINE=datetime.datetime.fromisoformat((O/'started_at.txt').read_text().strip()).timestamp()+16*3600
CONDS=['clean_d4','identity']+A.COND
PERM=[k for k in A.COND if k.startswith('perm_')]

def atomic(p,value):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def record(name,**kw):
    d=json.loads(REG.read_text());d[name]={**d.get(name,{}),**kw};atomic(REG,d)
def status(stage,**kw):
    atomic(O/'status.json',dict(stage=stage,time=datetime.datetime.now().astimezone().isoformat(),deadline=DEADLINE,fold0_accessed=False,kaggle_uploaded=False,**kw))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as fh:
        for x in iter(lambda:fh.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def replace(s,old,new):
    assert s.count(old)==1,old[:100]
    return s.replace(old,new)
def variant(name):
    if name=='A3':return A3
    dest=O/({'A4':'A4_full_photometric','A5':'A5_channel_symmetric'}[name])
    if dest.exists():
        assert (dest/'protocol.json').is_file() and (dest/'src/adaptation.py').is_file()
        return dest
    dest.mkdir();(dest/'src').mkdir();(dest/'runs').mkdir()
    p=json.loads((A3/'protocol.json').read_text());s=(A3/'src/adaptation.py').read_text()
    p['campaign']=name;p['source_A3_sha256']=sha(A3/'src/adaptation.py')
    a=s.index('def augment(');b=s.index('def make_input(',a)
    if name=='A4':
        p['augmentation']='D4 matched; 50% clean; on remaining independent perm .5, blur .3 sigma .5–1.5, brightness .5 gain .6–1.5, contrast .3 .6–1.5, gamma .3 .5–2, sky noise .3 std 2–8 raw levels; at least one transform. Training-only RNG. Sky mask independently designed using image edge median and soft luminosity mask. Existing matched evaluation unchanged.'
        s=s[:a]+'''def augment(a,rng):
 from scipy.ndimage import gaussian_filter
 a=a.copy()
 for i in range(len(a)):
  if rng.random()>=.5:continue
  z=a[i];changed=False
  if rng.random()<.5:z=T.permute(z,C.PERMS[int(rng.integers(5))]);changed=True
  if rng.random()<.3:z=T.blur(z,float(rng.uniform(.5,1.5)));changed=True
  if rng.random()<.5:z=T.brightness(z,float(rng.uniform(.6,1.5)));changed=True
  if rng.random()<.3:z=T.contrast(z,float(rng.uniform(.6,1.5)));changed=True
  if rng.random()<.3:z=T.gamma(z,float(np.exp(rng.uniform(np.log(.5),np.log(2)))));changed=True
  if rng.random()<.3:
   lum=z.astype(np.float32).mean(2)
   edge=np.concatenate([lum[:12].ravel(),lum[-12:].ravel(),lum[:,:12].ravel(),lum[:,-12:].ravel()])
   sky=np.median(edge);sigma=max(1.,1.4826*np.median(np.abs(edge-sky)))
   mask=np.clip(1-(gaussian_filter(lum,2)-sky)/(4*sigma),0,1)
   noise=rng.normal(0,float(rng.uniform(2,8)),z.shape)
   z=np.clip(np.rint(z.astype(np.float32)+noise*mask[...,None]),0,255).astype(np.uint8);changed=True
  if not changed:z=T.brightness(z,float(rng.uniform(.8,1.2)))
  a[i]=z
 return a
'''+s[b:]
    else:
        p['augmentation']='D4 matched; equal-weight mean of three raw channels replicated to RGB before pretrained normalization, in training and inference; no photometric training augmentation'
        s=s[:a]+'''def augment(a,rng):
 return a
'''+s[b:]
        s=replace(s,"x=torch.from_numpy(a.astype(np.float32)/255.).permute(0,3,1,2)","a=np.repeat(a.astype(np.float32).mean(axis=-1,keepdims=True),3,axis=-1)\n x=torch.from_numpy(a/255.).permute(0,3,1,2)")
        x=s.index(' cache=F.load_cache(');z=s.index(' err=float(',x)
        end=s.index('\n',z)
        s=s[:x]+''' with torch.no_grad():
  z=net.stage2(net.prefix(x)).float().cpu().numpy()
  expected=net.stage2(net.prefix(make_input(a[...,::-1].copy(),np.arange(len(tr))%8,net.info))).float().cpu().numpy()
 err=float(np.linalg.norm(z-expected)/max(np.linalg.norm(expected),1e-12));assert err<1e-6,err'''+s[end:]
    start=s.index(' probe=np.broadcast_to');end=s.index(' net=D2()',start)
    s=s[:start]+''' probe=np.broadcast_to(np.array([7,33,91],np.uint8),(128,16,16,3)).copy()
 a=augment(probe,np.random.default_rng(12));b=augment(probe,np.random.default_rng(12))
 assert np.array_equal(a,b) and a.dtype==np.uint8 and a.shape==probe.shape
 assert np.array_equal(probe[0,0,0],[7,33,91])
'''+s[end:]
    (dest/'protocol.json').write_text(json.dumps(p,indent=2)+'\n');(dest/'src/adaptation.py').write_text(s)
    compile(s,str(dest/'src/adaptation.py'),'exec')
    atomic(dest/'frozen.json',dict(protocol_sha256=sha(dest/'protocol.json'),source_sha256=sha(dest/'src/adaptation.py')))
    return dest

def valid(dest,fold):
    q=dest/'runs'/f'D2_fold{fold}';p=q/'completion.json'
    if not p.exists():return False
    c=json.loads(p.read_text());cfg=json.loads((q/'config.json').read_text())
    assert c['status']=='complete' and cfg['protocol_sha256']==sha(dest/'protocol.json') and cfg['source_sha256']==sha(dest/'src/adaptation.py')
    assert all(sha(q/name)==h for name,h in c['files'].items())
    train=pd.read_csv(q/'training_membership.csv');val=pd.read_csv(q/'evaluation_membership.csv')
    assert set(train.id)==set(M.loc[FO!=fold,'id']) and set(val.id)==set(M.loc[FO==fold,'id'])
    assert set(train.group).isdisjoint(val.group)
    return True
def invoke(dest,args,estimate):
    if DEADLINE-time.time()<estimate+300:return False
    logs=dest/'logs';logs.mkdir(exist_ok=True)
    log=logs/(f'{"_".join(map(str,args))}_{time.time_ns()}.log')
    cmd=[sys.executable,'-u',str(dest/'src/adaptation.py'),*map(str,args)]
    with log.open('w') as fh:
        try:r=subprocess.run(cmd,stdout=fh,stderr=subprocess.STDOUT,timeout=max(1,DEADLINE-time.time()-300))
        except subprocess.TimeoutExpired:return False
    print('RUN',args,'exit',r.returncode,'log',log,flush=True)
    return r.returncode==0
def qualify(dest):
    p=dest/'qualification.json'
    if p.exists():
        d=json.loads(p.read_text());return d['status']=='passed' and d['protocol_sha256']==sha(dest/'protocol.json') and d['source_sha256']==sha(dest/'src/adaptation.py')
    return invoke(dest,['qualify'],120) and p.exists()
def run_fold(name,dest,f):
    if valid(dest,f):return True
    status('training',candidate=name,fold=f);record(name,state='running',fold=f)
    return invoke(dest,['train',f],900) and valid(dest,f)

def archive(name):return A.probs(W/'oof'/f'{name}.csv')
def evaluate(name,dest,folds):
    ix=np.isin(FO,folds);base=archive('D2__1234');h=archive('HP6');r=archive('ResN2')
    rr=.5*h+.25*r+.25*base
    out=dest/'metrics'/('_'.join(map(str,folds)));out.mkdir(parents=True,exist_ok=True)
    def load(c):
        p=np.zeros((len(M),10))
        for f in folds:p[FO==f]=A.probs(dest/'runs'/f'D2_fold{f}'/f'{c}.csv',M[FO==f])
        A.C.save_probs(out/f'{c}.csv',M[ix],p[ix])
        return p
    p=load('clean_d4');ens=.5*h+.25*r+.25*p
    mc=A.met(p,ix);mb=A.met(base,ix);me=A.met(ens,ix);mr=A.met(rr,ix)
    cor={}
    for c in A.COND:
        z=load(c);b=archive('D2__'+c+'__1234');cor[c]=dict(candidate=A.met(z,ix),control=A.met(b,ix))
    robust=[*PERM,'mixture_A'];delta=float(np.mean([cor[c]['candidate']['weighted_f1']-cor[c]['control']['weighted_f1'] for c in robust]))
    clean=mc['weighted_f1']-mb['weighted_f1'];ensemble=me['weighted_f1']-mr['weighted_f1']
    before=mr['targeted_confusions']['total'];after=me['targeted_confusions']['total']
    gate=dict(ensemble=ensemble>=.003,standalone=clean>=.010,robustness=delta>=.015 and clean>=-.005,morphology=before>0 and after<=.9*before and ensemble>=-.002 and me['macro_f1']-mr['macro_f1']>=-.005)
    rescued=(ens.argmax(1)==Y)&(rr.argmax(1)!=Y)&ix;broken=(ens.argmax(1)!=Y)&(rr.argmax(1)==Y)&ix
    df=M.loc[ix,['id','label','fold','group']].copy();df['reference_pred']=rr[ix].argmax(1);df['candidate_pred']=ens[ix].argmax(1);df['rescued']=rescued[ix];df['broken']=broken[ix];df.to_csv(out/'rescues_breaks.csv',index=False)
    result=dict(candidate=name,folds=folds,standalone=mc,architecture_control=mb,ensemble=me,reference=mr,delta_clean=clean,delta_ensemble=ensemble,delta_robustness=delta,gate=gate,passed=any(gate.values()),corruptions=cor,paired_clean=A.boot(p,base,ix),paired_ensemble=A.boot(ens,rr,ix))
    atomic(out/'metrics.json',result)
    print('DECISION',name,folds,clean,ensemble,delta,gate,flush=True)
    return result
def report(name,screen,pooled=None,confirm=None):
    with (O/'REPORT.md').open('a') as f:
        f.write(f"\n### Manual fallback {name}\nScreen: {screen['standalone']['weighted_f1']:.6f}, ensemble delta {screen['delta_ensemble']:+.6f}, gates {screen['gate']}.\n")
        if pooled:f.write(f"Pooled: {pooled['standalone']['weighted_f1']:.6f}; ensemble {pooled['ensemble']['weighted_f1']:.6f}; independent gates {confirm['gate']}.\n")
    # Preserve earlier rows; append only summary records, not images.
    with (O/'summary.csv').open('a') as f:
        f.write(f"{name},4,screen,{screen['standalone']['weighted_f1']:.6f}\n")
        if pooled:f.write(f"{name},pooled,confirmed_eval,{pooled['standalone']['weighted_f1']:.6f}\n")

def final_candidate(name,dest):
    """Refit only after an independent promotion; reuse the previously approved final population."""
    out=dest/'competition_final'
    if (out/'completion_report.json').exists():
        r=json.loads((out/'completion_report.json').read_text())
        assert r['standalone']['valid'] and r['standalone']['rows']==14736 and not r['uploaded']
        return 'validated'
    if out.exists():return 'blocked: incomplete final preserved'
    if DEADLINE-time.time()<2700:return 'deferred: final budget'
    orig=D/'independent_submission_v3_dinov3_d2_20261128/final_d2.py'
    s=orig.read_text()
    s=replace(s,"W=O.with_name('wave12_adaptation_integration_20261128')","W=O.parent")
    s=replace(s,"hist=[];seen=updates=0;t=time.perf_counter();torch.xpu.reset_peak_memory_stats()","hist=[];seen=updates=0;t=time.perf_counter();torch.xpu.reset_peak_memory_stats();aug_rng=np.random.default_rng(P['seed']+10000)")
    s=replace(s,"x=A.make_input(pixels[rows],vsel,net.info)","x=A.make_input(A.augment(pixels[rows],aug_rng),vsel,net.info)")
    s=replace(s,"xpu_rng=torch.xpu.get_rng_state()),O/'last.tmp'","xpu_rng=torch.xpu.get_rng_state(),aug_rng=aug_rng.bit_generator.state),O/'last.tmp'")
    s=replace(s,"context='explicit user authorization following proposal for D2 seed42 full-clean fit and competition inference; manual submission only'","context='Wave10 campaign explicit authorization to create CSVs for independently promoted candidates; existing approved final membership; no automatic Kaggle upload'")
    s=replace(s,"model='DINOv3 D2'","model="+repr(name+' DINOv3 D2 variant'))
    s=replace(s,"out={}\n for name,weights,pr in","(O/'prepared_candidates').mkdir(exist_ok=True);out={}\n for name,weights,pr in")
    s=replace(s,"subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=W,check=True)","require(sha(W/'src/adaptation.py')==read(W/'qualification.json')['source_sha256'],'variant source hash')")
    out.mkdir();script=out/'final_variant.py';script.write_text(s);compile(s,str(script),'exec')
    status('final_fit_inference',candidate=name)
    with (out/'pipeline.log').open('w') as log:
        try:r=subprocess.run([sys.executable,'-u',str(script)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,DEADLINE-time.time()-300))
        except subprocess.TimeoutExpired:return 'partial: budget expired'
    if r.returncode or not (out/'completion_report.json').exists():return 'failed: final logs preserved'
    return 'validated'

def main():
    lock=(O/'accelerator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    for name in ('A3','A4','A5'):
        try:
            dest=variant(name)
            if not qualify(dest):record(name,state='blocked',reason='qualification or budget');continue
            if not run_fold(name,dest,4):record(name,state='failed',reason='screen failed or budget');continue
            screen=evaluate(name,dest,[4])
            if not screen['passed']:
                record(name,state='rejected',reason='frozen screen gate',gate=screen['gate']);report(name,screen);continue
            if not all(run_fold(name,dest,f) for f in (1,2,3)):
                record(name,state='partial',reason='confirmation failure or budget');report(name,screen);continue
            pooled=evaluate(name,dest,[1,2,3,4]);ind=evaluate(name,dest,[1,2,3])
            promoted=pooled['passed'] and ind['passed']
            record(name,state='promoted' if promoted else 'rejected',screen=screen['gate'],pooled=pooled['gate'],independent=ind['gate'],final_submission='pending qualified continuation' if promoted else 'not eligible')
            report(name,screen,pooled,ind)
            if promoted:record(name,final_submission=final_candidate(name,dest))
        except Exception:
            record(name,state='failed',reason=traceback.format_exc());print(traceback.format_exc(),flush=True)
    status('manual_A_phase_complete',reason='full continuation not available; preserve B–G pending unless separately implemented')
if __name__=='__main__':main()
