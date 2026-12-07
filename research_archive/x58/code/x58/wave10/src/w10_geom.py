"""Geometric diagnostics and uniform TTA. Never opens fold0/test."""
from w10_analysis import *
import w10_models as M
from torch.nn import functional as F
DEV=torch.device('cuda')
def network(arm,seed,f):
    d,_=paths(arm,seed,f);m=j(d/'metadata.json');assert sha(d/'last.pt')==m['checkpoint_sha256']
    arch=m['config']['arch'];net=fit9.build(arch) if arm in ARMS else M.make(arch)
    ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False);assert ck['epoch']==80
    net.load_state_dict(ck['model']);return net.to(DEV).eval(),m
def shifted(x,dx,dy):
    z=torch.roll(x,(dy,dx),(-2,-1))
    if dx>0:z[...,:dx]=0
    elif dx<0:z[...,dx:]=0
    if dy>0:z[...,:dy,:]=0
    elif dy<0:z[...,dy:,:]=0
    return z
@torch.no_grad()
def predict(net,x,fn=lambda z:z):
    out=[]
    for i in range(0,len(x),16):
        a=torch.from_numpy(np.array(x[i:i+16],copy=True)).to(DEV);p=net(fn(a)).softmax(1);out.append(p.cpu().numpy())
    return np.concatenate(out).astype(np.float64)
def tta(net,x,identity,allow_exact=True,allow_reflection=False):
    # On 16 real images verify invariance before replacing exact transforms with equivalent probabilities.
    n=min(16,len(x));q=predict(net,x[:n]);rot=max(float(np.max(abs(predict(net,x[:n],lambda z,k=k:torch.rot90(z,k,(-2,-1)))-q))) for k in (1,2,3))
    ref=float(np.max(abs(predict(net,x[:n],lambda z:z.flip(-1))-q)));exact=allow_exact and rot<1e-5;reflect_exact=allow_reflection and ref<1e-5
    p={}
    for i in range(16):
        base=i%4;k=i//4
        if exact and i>=4:p[i]=p[base];continue
        if i==0:p[i]=identity;continue
        p[i]=predict(net,x,lambda z,base=base,k=k:torch.rot90(M.spatial(z,22.5*base),k,(-2,-1)))
    if reflect_exact and exact:flips=[identity]*4
    else:
        flips=[]
        for k in range(4):
            if exact and k:flips.append(flips[0]);continue
            flips.append(predict(net,x,lambda z,k=k:torch.rot90(z.flip(-1),k,(-2,-1))))
    c4=np.mean([p[i] for i in (0,4,8,12)],0);c8=np.mean([p[i] for i in range(0,16,2)],0);c16=np.mean(list(p.values()),0);d4=np.mean([p[i] for i in (0,4,8,12)]+flips,0)
    lp=np.mean([np.log(np.maximum(p[i],1e-12)) for i in range(0,16,2)],0);g=np.exp(lp-lp.max(1,keepdims=True));g/=g.sum(1,keepdims=True)
    return p,dict(ordinary=identity,C4_arithmetic=c4,D4_arithmetic=d4,C8_arithmetic=c8,C8_geometric=g,C16_arithmetic=c16),dict(quarter_turn_sample_max_abs=rot,reflection_sample_max_abs=ref,exact_c4_reused=exact,reflection_reused=bool(reflect_exact and exact))
def evaluate(arm,seed,f,full=False):
    net,m=network(arm,seed,f);_,v=members(f);norm=m['config']['norm'];dest=O/'metrics/geometry'/f'{arm}_{seed}_fold{f}';dest.mkdir(parents=True,exist_ok=True)
    result={'arm':arm,'seed':seed,'fold':f,'checkpoint_sha256':m['checkpoint_sha256'],'contract_sha256':sha(O/'configs/geometric_contract.json'),'conditions':{},'translation':{}}
    existing=dest/'geometry.json'
    if existing.exists():
        q=j(existing)
        if q['checkpoint_sha256']==m['checkpoint_sha256'] and q.get('full')==True:return q
        if q['checkpoint_sha256']==m['checkpoint_sha256'] and not full:return q
    for cond in BENCH if full else ['identity']:
        fit9.thermal_ok();x=rendered(norm,f,cond);p=predict(net,x);arch=m['config']['arch'];ref=load(arm,seed,(f,))[cond];assert np.max(abs(ref-p))<1e-4, ('geometry identity replay',arch,cond);angles,z,checks=tta(net,x,p,allow_exact=arch not in ('resgc8','resgd8','resgc16','resgd16'),allow_reflection=arch=='resgd4');entry={'checks':checks,'angles':{},'tta':{}}
        for k,q in angles.items():
            if cond=='identity':entry['angles'][str(22.5*k)]={'metrics':profile(v,q),'mean_abs_prob_delta':float(np.abs(q-p).mean())}
        for k,q in z.items():
            save_probs(dest/f'{cond}__{k}.csv',v,q);entry['tta'][k]=profile(v,q)
        result['conditions'][cond]=entry
        if cond=='identity':
            for n in (2,4,8):
                for dx,dy in ((n,0),(-n,0),(0,n),(0,-n)):
                    q=predict(net,x,lambda a,dx=dx,dy=dy:shifted(a,dx,dy));key=f'{dx},{dy}';result['translation'][key]={'metrics':profile(v,q),'mean_abs_prob_delta':float(np.abs(q-p).mean())}
            result['angle_disagreement']={'mean_std_prob':float(np.std(np.stack(list(angles.values())),axis=0).mean()),'argmax_disagreement_fraction':float(np.any(np.stack([q.argmax(1) for q in angles.values()])!=p.argmax(1),axis=0).mean())}
    result['full']=bool(full);write(existing,result);del net;torch.cuda.empty_cache();return result
def aggregate(arm):
    a=rows(FOLDS);r=refs();d=draw(a);names=('ordinary','C4_arithmetic','D4_arithmetic','C8_arithmetic','C8_geometric','C16_arithmetic');models={}
    for s in (42,44):
        models[str(s)]={}
        for n in names:
            z={}
            for cond in BENCH:
                fs=[O/'metrics/geometry'/f'{arm}_{s}_fold{f}'/f'{cond}__{n}.csv' for f in FOLDS]
                if not all(p.exists() for p in fs):continue
                z[cond]=np.concatenate([wc.check_probs(pd.read_csv(p),members(f)[1]) for f,p in zip(FOLDS,fs)])
            models[str(s)][n]=z
    models['mean']={n:meanp(models['42'][n],models['44'][n]) for n in names}
    result={}
    for s,z in models.items():
        result[s]={}
        for n,p in z.items():
            if n=='ordinary':continue
            q={'standalone':compare(a,z['ordinary'],p,d),'HP6':compare(a,blend(r['HP6'],z['ordinary']),blend(r['HP6'],p),d)}
            for k in ('D2','corrected'):
                if k in r:q[k]=compare(a,triple(r['HP6'],r[k],z['ordinary']),triple(r['HP6'],r[k],p),d)
            result[s][n]=q
    out={'arm':arm,'comparisons':result,'status':'exploratory fixed TTA; ordinary remains canonical unless separately qualified','scope':'same explored strict folds; no weight or angle search'};write(O/'metrics/geometry'/f'{arm}_OOF_TTA.json',out);return out
def supported_arms():
    return sorted(set(ARMS)|{v['arch'] for v in P['architecture_queue']}|{v['arch'] for v in j(O/'configs/architecture_addendum.json')['extra_arms']})
def parse_cli(argv):
    # The controller's historical direct invocation and the explicit evaluate
    # subcommand are both supported. Norm is bound to the verified checkpoint.
    import argparse
    args=list(argv)
    if args and args[0] not in ('evaluate','aggregate','-h','--help'):args.insert(0,'evaluate')
    p=argparse.ArgumentParser(prog='w10_geom.py');sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('evaluate');q.add_argument('arm',choices=supported_arms());q.add_argument('seed',type=int,choices=(42,44));q.add_argument('fold',type=int,choices=FOLDS);q.add_argument('mode',nargs='?',choices=('clean','full'),default='clean')
    q=sub.add_parser('aggregate');q.add_argument('arm',choices=supported_arms())
    return p.parse_args(args)
def main(argv=None):
    q=parse_cli(sys.argv[1:] if argv is None else argv)
    if q.command=='aggregate':return aggregate(q.arm)
    return evaluate(q.arm,q.seed,q.fold,q.mode=='full')
if __name__=='__main__':main()
