"""Synthetic group-law/feature/gradient qualification; then train-only tiny overfit and real CUDA step."""
from w10_core import *
import w10_models as M
from torch import nn
from torch.nn import functional as F
Q=P['qualification']
def relative(a,b):return float((a-b).norm()/(b.norm()+1e-12))
def group_tests():
    from gcnn import GroupConvC4,LiftC4
    for n,reflect in ((4,False),(4,True),(8,False),(8,True),(16,False),(16,True)):
        g=M.Group(n,reflect)
        for a in g.el:
            assert g.mul(a,g.inv(a))==g.mul(g.inv(a),a)==(0,0)
            for b in g.el:
                for c in g.el:assert g.mul(g.mul(a,b),c)==g.mul(a,g.mul(b,c))
        # Differentiability of the interpolated filter expansion, not an exact rotation claim.
        conv=M.GConv(1,1,g,3).double();x=torch.randn(1,g.G,1,3,3,dtype=torch.double,requires_grad=True)
        assert torch.autograd.gradcheck(conv,(x,),fast_mode=True,eps=1e-6,atol=1e-5,rtol=1e-3)
        w=conv.weight.detach().clone().requires_grad_(True);assert torch.autograd.gradcheck(lambda v:torch.func.functional_call(conv,{'weight':v},(x.detach(),)),(w,),fast_mode=True,eps=1e-6,atol=1e-5,rtol=1e-3)
    g=M.Group();a=GroupConvC4(2,3).double();b=M.GConv(2,3,g).double()
    with torch.no_grad():b.weight.copy_(a.weight)
    x=torch.randn(2,4,2,8,8,dtype=torch.double);assert torch.allclose(a(x),b(x),atol=1e-12,rtol=0)
    a=LiftC4(2,3).double();b=M.Lift(2,3,g).double()
    with torch.no_grad():b.weight.copy_(a.weight)
    x=torch.randn(2,2,8,8,dtype=torch.double);assert torch.allclose(a(x),b(x),atol=1e-12,rtol=0)
    print('GROUP LAW / GRADCHECK / C4 KERNEL PARITY PASS',flush=True)
def cpu_check(arch):
    torch.manual_seed(42);torch.set_num_threads(1);g=M.group_for(arch);m=M.make(arch).double().eval()
    assert M.params(m)>0
    x=torch.randn(1,3,32 if g.n==4 else 64,32 if g.n==4 else 64,dtype=torch.double)
    if g.n!=4:x=F.avg_pool2d(x,5,1,2)  # predeclared smooth synthetic input
    with torch.no_grad():
        z=m.features(x);p=m(x).softmax(1);out=[]
        for i,(k,b) in enumerate(g.el):
            tx=g.apply(x,i);q=m.features(tx);r=g.action(z,i);y=m(tx).softmax(1)
            lattice=(k*4)%g.n==0
            # Also report full-map error; central crop avoids artificial border disagreement for non-lattice angles.
            crop=lambda t:t[...,1:-1,1:-1] if t.shape[-1]>=4 and not lattice else t
            out.append(dict(element=[k,b],angle=360*k/g.n,lattice=lattice,feature_abs=float((q-r).abs().max()),feature_rel=relative(crop(q),crop(r)),full_feature_rel=relative(q,r),prob_abs=float((y-p).abs().max())))
        reflection_delta=float((m(x.flip(-1)).softmax(1)-p).abs().max())
        # Raw random non-lattice input: descriptive discretisation error, not qualification input.
        raw=None
        if g.n!=4:
            r=torch.randn_like(x);raw=float((m(g.apply(r,1)).softmax(1)-m(r).softmax(1)).abs().max())
    m.train();m.zero_grad();y=m(x);loss=y.square().mean()
    if getattr(m,'aux_enabled',False):loss=loss+m.last_aux.square().mean()
    loss.backward();grads=all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    # The direct C4/D4 lattice hypotheses must be exact. Higher-order implementations must
    # satisfy approximate bounds for all actions, including quarter turns (reported separately).
    if g.n==4:
        exact=max(q['feature_abs'] for q in out)<Q['exact_max_abs_fp64'] and max(q['prob_abs'] for q in out)<Q['exact_prob_max_abs_fp32']
    else:
        exact=max(q['feature_rel'] for q in out)<=Q['approximate_feature_relative_l2_max'] and max(q['prob_abs'] for q in out)<=Q['approximate_prob_max_abs']
    n=M.params(m);size_ok=arch in ('resgc4_narrow','resgc4_wide') or abs(n/602074-1)<=Q['parameter_match_tolerance']
    return dict(arch=arch,params=n,group_order=g.G,rotations=g.n,reflection_group=g.reflection,actions=out,reflection_prob_delta=reflection_delta,raw_random_nonlattice_prob_delta=raw,all_gradients_finite=bool(grads),parameter_match=bool(size_ok),pass_cpu=bool(exact and grads and size_ok),claim='exact lattice C4/D4' if g.n==4 else 'approximate interpolated rotation, numerical bounds only')
def loss_for(m,x,y,smoothing=.1):
    z=m(x);v=F.cross_entropy(z,y,label_smoothing=smoothing)
    if getattr(m,'aux_enabled',False):
        q=torch.full_like(y,3);q[y==0]=0;q[y==6]=1;q[y==7]=2;v=v+.15*F.cross_entropy(m.last_aux,q)
    return v,z
def hardware(arch):
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);dev=torch.device('cuda');assert torch.cuda.is_available()
    if arch=='ordinary':
        sys.path.insert(0,str(ROOT/'src/x58'));from models import SmallCNN;m=SmallCNN()
    else:m=M.make(arch)
    m=m.to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001)
    x=torch.randn(64,3,128,128);y=torch.arange(64)%10;torch.cuda.reset_peak_memory_stats()
    ts=[]
    for i in range(3):
        fit9.thermal_ok();torch.cuda.synchronize();t=time.perf_counter();opt.zero_grad()
        for k in range(0,64,16):
            l,_=loss_for(m,x[k:k+16].to(dev),y[k:k+16].to(dev));assert torch.isfinite(l);(l/4).backward()
        opt.step();torch.cuda.synchronize();ts.append(time.perf_counter()-t)
    peak=float(torch.cuda.max_memory_reserved()/2**20);allocated=float(torch.cuda.max_memory_allocated()/2**20)
    m.eval();a=x[:16].to(dev)
    with torch.no_grad():
        q=m(a).softmax(1);p=m(a).softmax(1);repeat=float((q-p).abs().max());rotation=max(float((m(torch.rot90(a,k,(-2,-1))).softmax(1)-q).abs().max()) for k in range(4));torch.cuda.synchronize();t=time.perf_counter()
        for k in range(8):m(a)
        torch.cuda.synchronize();inf=128/(time.perf_counter()-t)
    return dict(params=M.params(m),train_img_s=64/float(np.median(ts[1:])),infer_img_s=inf,peak_allocated_mib=allocated,peak_reserved_mib=peak,repeat_prob_delta=repeat,quarter_turn_prob_delta=rotation,pass_memory=peak<=Q['peak_reserved_mib_max'])
def tiny(arch):
    # Train-only qualification on a fixed 8-image class-diverse subset; no checkpoint reused.
    torch.manual_seed(20261128);torch.cuda.manual_seed_all(20261128)
    tr,_=members(1);x,ix=train_cache('N2',1);chosen=[]
    for k in (0,6,7,1,2,3,4,5):
        q=tr[tr.label.eq(k)].sort_values('id').iloc[0];chosen.append(q)
    a=pd.DataFrame(chosen).reset_index(drop=True);assert a.safety_guard.nunique()==8
    xb=torch.from_numpy(np.array(x[ix.get_indexer(a.id)],copy=True)).cuda();yb=torch.tensor(a.label.to_numpy(),device='cuda')
    m=M.make(arch).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001);best=0.;history=[]
    for i in range(Q['tiny_steps_max']):
        if i%20==0:fit9.thermal_ok()
        m.train();opt.zero_grad();l,_=loss_for(m,xb,yb,smoothing=0.);assert torch.isfinite(l);l.backward();opt.step()
        if (i+1)%10==0:
            m.eval()
            with torch.no_grad():acc=float((m(xb).argmax(1)==yb).float().mean())
            best=max(best,acc);history.append(dict(step=i+1,acc=acc,loss=float(l.detach())))
            if acc>=Q['tiny_train_accuracy_min']:break
    return dict(ids=a.id.tolist(),folds=a.fold.tolist(),steps=i+1,best_accuracy=best,history=history,pass_tiny=best>=Q['tiny_train_accuracy_min'],training_side_only=True)
def qualify(arch):
    d=O/'qualification'/f'{arch}.json';cpu=cpu_check(arch);out={'cpu':cpu,'status':'rejected' if not cpu['pass_cpu'] else 'cpu_pass'}
    write(d,out)
    if not cpu['pass_cpu']:return out
    try:
        out['gpu']=hardware(arch);torch.cuda.empty_cache()
        if not out['gpu']['pass_memory']:out['status']='rejected';out['reason']='memory limit'
        elif cpu['rotations']==4 and out['gpu']['quarter_turn_prob_delta']>=Q['exact_prob_max_abs_fp32']:out['status']='rejected';out['reason']='GPU exact rotation error'
        else:
            out['tiny']=tiny(arch);out['status']='passed' if out['tiny']['pass_tiny'] else 'rejected'
            if out['status']=='rejected':out['reason']='tiny train-only overfit failed'
    except torch.cuda.OutOfMemoryError as e:
        out['status']='rejected';out['reason']='GPU out of memory';out['error']=str(e)
    finally:torch.cuda.empty_cache()
    out['source_sha256']=sha(HERE/'w10_models.py');out['protocol_sha256']=sha(O/'configs/protocol.json');write(d,out);print(arch,out['status'],flush=True);return out
if __name__=='__main__':
    if sys.argv[1]=='group':group_tests()
    elif sys.argv[1]=='ordinary':write(O/'qualification/ordinary_cnn.json',hardware('ordinary'))
    elif sys.argv[1]=='cpu':
        z=cpu_check(sys.argv[2]);write(O/'qualification'/f'{sys.argv[2]}_cpu.json',z);print(z['arch'],z['params'],z['pass_cpu'],flush=True)
    else:qualify(sys.argv[1])
