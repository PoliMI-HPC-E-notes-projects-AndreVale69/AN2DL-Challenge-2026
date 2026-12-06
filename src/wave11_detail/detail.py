"""Phase 10: frozen D2 detail/context, train-fold-only strata, grouped evaluation."""
import os,sys,time,fcntl,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'wave11_bootstrap'))
import robust_dev as B
import numpy as np,pandas as pd,torch
from PIL import Image,ImageDraw
from scipy import ndimage as ndi
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,confusion_matrix
W,K,ROOT,BASE=B.W,B.K,B.ROOT,B.BASE
RUN=B.OUT
OUT=RUN/'detail_context'
PROTOCOL='6e1313cdfed5dc209b762524cb8895a62592f558ea09cab8897acfc60a6d1883'
GEO=('down128','down64','native224','zoom128')
MODES=('original_d4','hard_d4','soft_d4')
CONDS=('clean_d4',*('perm_'+k for k in B.ORD[1:]),'mixture_A','blur_1.5')
FG=W.X.FG
YY,XX=np.indices((256,256))
BORDER=(YY<16)|(YY>=240)|(XX<16)|(XX>=240)
CENTRAL=(YY>=96)&(YY<160)&(XX>=96)&(XX<160)
def geom(im,g,center=None):
    if g=='full':return FG.crop_resize(im,None)
    if g.startswith('down'):
        n=int(g[4:]);return np.asarray(Image.fromarray(im).resize((n,n),Image.Resampling.BOX).resize((224,224),Image.Resampling.BICUBIC))
    if center is None:
        a=FG.analyse(im);center=(127.5,127.5) if a['fallback'] else (a['cy'],a['cx'])
    n=224 if g=='native224' else 128
    y,x=[int(np.clip(round(c-n/2),0,256-n)) for c in center]
    crop=im[y:y+n,x:x+n]
    return crop.copy() if n==224 else np.asarray(Image.fromarray(crop).resize((224,224),Image.Resampling.BICUBIC))
def image_info(im):
    lum=im.astype(np.float64).mean(2);sm=ndi.gaussian_filter(lum,1.)
    bg=sm[BORDER];sky=np.median(bg);noise=1.4826*np.median(np.abs(bg-sky))+.001
    signal=np.maximum(sm-sky,0);labels,n=ndi.label(sm>sky+3*noise,structure=np.ones((3,3)))
    areas=np.bincount(labels.ravel(),minlength=n+1);flux=np.bincount(labels.ravel(),weights=signal.ravel(),minlength=n+1)
    candidates=np.unique(labels[CENTRAL]);candidates=candidates[candidates!=0]
    target=int(candidates[np.argmax(flux[candidates])]) if len(candidates) else 0
    a=FG.analyse(im);cy,cx=(127.5,127.5) if a['fallback'] else (float(a['cy']),float(a['cx']))
    rad=np.hypot(YY-cy,XX-cx)
    area=int(areas[target]) if target else 0
    size=2*np.sqrt(area/np.pi)/256 if target else None
    crop=lum[64:192,64:192]
    blur=float(np.mean(ndi.laplace(crop)**2)/(np.var(crop)+1e-6))
    # Acquisition proxies: no labels or catalog metadata, fold-trained cluster.
    col=im[BORDER].astype(np.float64)/255
    cov=np.cov(col.T);s=np.sqrt(np.maximum(np.diag(cov),0));den=np.outer(s,s)
    corr=np.divide(cov,den,out=np.zeros_like(cov),where=den>1e-12)
    f=np.r_[col.mean(0),col.std(0),corr[np.triu_indices(3,1)],np.quantile(col,.9,axis=0)-np.quantile(col,.1,axis=0)]
    neighbors=[]
    if target:
        for i in range(1,n+1):
            if i==target or areas[i]<8 or flux[i]<.1*flux[target]:continue
            ij=np.argwhere(labels==i);y,x=ij.mean(0)
            if np.hypot(y-cy,x-cx)<=96:neighbors.append(i)
    outer=(rad>=max(12.,np.sqrt(area/np.pi)))&(rad<=96)
    faint=float(signal[outer].sum()/(signal[rad<=96].sum()+1e-9))
    highpass=float(np.abs(lum-sm)[outer].mean()) if outer.any() else 0.
    return dict(cy=cy,cx=cx,size=size,blur_proxy=blur,nearby_count=len(neighbors),outer_signal_fraction=faint,outer_highpass=highpass,center_fallback=a['fallback'],acquisition_features=f.tolist()),labels,neighbors,rad,sky
def size_bin(x):
    return 'unknown' if x is None else 'small' if x<.2 else 'medium' if x<.4 else 'large'
def metadata(m):
    p=OUT/'image_proxies.json'
    if p.exists():
        z=K.read(p);K.require(z['manifest_sha']==K.STRICT_SHA and z['source_sha']==K.sha(Path(__file__)) and list(z['ids'])==m.id.tolist(),'proxy provenance');return z['rows']
    rows={}
    for j in range(0,len(m),32):
        ids=m.id.iloc[j:j+32]
        for id_,im in zip(ids,W.images(ids,W.C.TRAIN_DIR),strict=True):rows[id_]=image_info(im)[0]
        if j%256==0:print('PROXIES',j,len(m),flush=True)
    K.write(p,dict(manifest_sha=K.STRICT_SHA,source_sha=K.sha(Path(__file__)),ids=m.id.tolist(),rows=rows));return rows
def strata(train,val,meta):
    a=np.array([meta[i]['acquisition_features'] for i in train.id]);b=np.array([meta[i]['acquisition_features'] for i in val.id])
    scaler=StandardScaler().fit(a)
    km=KMeans(n_clusters=3,n_init=10,random_state=42).fit(scaler.transform(a))
    # Stable descriptive ordering by centroid average sky brightness, then original cluster index.
    means=scaler.inverse_transform(km.cluster_centers_)[:,:3].mean(1)
    order={int(k):int(i) for i,k in enumerate(np.argsort(means,kind='stable'))}
    blur=np.array([meta[i]['blur_proxy'] for i in train.id]);bq=np.quantile(blur,[1/3,2/3])
    faint=np.quantile([meta[i]['outer_signal_fraction'] for i in train.id],[1/3,2/3])
    out=[]
    for id_,cl in zip(val.id,km.predict(scaler.transform(b)),strict=True):
        row=meta[id_].copy();row.pop('acquisition_features')
        row.update(id=id_,size_bin=size_bin(row['size']),blur_bin=['low_sharpness','mid_sharpness','high_sharpness'][np.searchsorted(bq,row['blur_proxy'],side='right')],acquisition_proxy=f'mode_{order[int(cl)]}',nearby_bin='nearby_bright' if row['nearby_count'] else 'none_detected',faint_bin=['low_outer','mid_outer','high_outer'][np.searchsorted(faint,row['outer_signal_fraction'],side='right')])
        out.append(row)
    return pd.DataFrame(out),dict(blur_tertiles=bq.tolist(),outer_signal_tertiles=faint.tolist(),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),centroids=km.cluster_centers_.tolist(),label_order=order,fit_rows=len(train))
def read_probs(path,ids):
    d=pd.read_csv(path);K.require(d.id.is_unique and set(d.id)==set(ids) and [k for k in d if k.startswith('p') and k[1:].isdigit()]==K.PC,'probability ID/class order')
    p=d.set_index('id').loc[list(ids),K.PC].to_numpy(float);K.require(np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5),'invalid probabilities')
    return p/p.sum(1,keepdims=True)
def bank(net,pixels):
    result=[]
    with torch.inference_mode():
        for order in B.ORD:
            a=np.stack([W.T.permute(im,order) for im in pixels]);z=[]
            for v in range(8):
                x=W.input_tensor(a,np.full(len(a),v),net)
                q=W.forward(net,x,True);W.finite(q);z.append(q.cpu().numpy())
            result.append(np.stack(z,axis=1))
    return B.softmax(np.stack(result,axis=1).astype(np.float64))
def occlusions(im,inf):
    row,labels,neighbors,rad,sky=inf
    if not neighbors:return None
    # Remove significant neighbor pixels; same number of central and far-sky pixels as controls.
    target=np.isin(labels,neighbors);n=int(target.sum())
    central=np.flatnonzero(~target.ravel() & (rad.ravel()<=64));empty=np.flatnonzero((labels.ravel()==0)&(rad.ravel()>=96))
    if n>len(central) or n>len(empty):return None
    center=central[np.argsort(rad.ravel()[central],kind='stable')[:n]]
    far=empty[np.argsort(rad.ravel()[empty],kind='stable')[-n:]]
    bg=np.median(im[BORDER],axis=0).astype(np.uint8)
    out=[]
    for ix in (np.flatnonzero(target.ravel()),center,far):
        a=im.copy();a.reshape(-1,3)[ix]=bg;out.append(FG.crop_resize(a,None))
    return out
def occlusion_pred(net,a):
    allp=[]
    with torch.inference_mode():
        for j in range(0,len(a),32):
            x=a[j:j+32];z=[W.forward(net,W.input_tensor(x,np.full(len(x),v),net),True).cpu().numpy() for v in range(8)]
            allp.append(W.average(np.stack(z,axis=1)))
    return np.concatenate(allp)
def synthetic():
    B.synthetic()
    rng=np.random.default_rng(7);im=rng.integers(0,256,(256,256,3),dtype=np.uint8)
    for g in ('full',*GEO):
        a=geom(im,g,(127.5,127.5));assert a.shape==(224,224,3) and a.dtype==np.uint8
    assert np.array_equal(geom(im,'native224',(128,128)),im[16:240,16:240])
    assert not np.array_equal(geom(im,'down64'),geom(im,'full'))
    blank=np.zeros((256,256,3),np.uint8);row,*_=image_info(blank);assert row['size'] is None and row['nearby_count']==0
    a=np.zeros((256,256,3),np.uint8);a[115:142,115:142]=130;a[70:90,130:150]=180
    row,*_=image_info(a);assert row['size'] is not None and row['nearby_count']>=1
    assert occlusions(a,image_info(a)) is not None
    print('Detail geometry/proxy/occlusion synthetic tests passed',flush=True)
def fold(f,m,meta):
    train=m[m.fold!=f].reset_index(drop=True);val=m[m.fold==f].reset_index(drop=True)
    W.assert_group_split(train,val)
    p=OUT/f'fold{f}';p.mkdir(exist_ok=True)
    q=B.BOOT/f'fold{f}'
    required=['permutation_model.json','training_membership.csv','evaluation_membership.csv']+[f'{c}__{mode}.csv' for c in CONDS for mode in MODES]
    K.validate_completion(q,required)
    K.require(pd.read_csv(q/'training_membership.csv').equals(train) and pd.read_csv(q/'evaluation_membership.csv').equals(val),'F membership mismatch')
    cfg=dict(fold=f,protocol=PROTOCOL,source=K.sha(Path(__file__)),bootstrap_completion=K.sha(q/'completion.json'),strict=K.STRICT_SHA,geometries=GEO,conditions=CONDS,modes=MODES)
    cfg=json.loads(json.dumps(cfg))
    if (p/'config.json').exists():K.require(K.read(p/'config.json')==cfg,'resume config changed')
    else:K.write(p/'config.json',cfg)
    if (p/'completion.json').exists():
        K.validate_completion(p,['config.json','strata.csv','geometry_metrics.json','occlusion.csv']);return
    st,modelinfo=strata(train,val,meta)
    K.atomic(p/'strata.csv',st.to_csv(index=False));K.write(p/'strata_fit.json',modelinfo)
    K.atomic(p/'training_membership.csv',train.to_csv(index=False));K.atomic(p/'evaluation_membership.csv',val.to_csv(index=False))
    helper=K.read(q/'permutation_model.json')
    net,basehash=W.frozen_d2(f);K.require(helper['base_sha256']==basehash,'F helper/base mismatch')
    cache=p/'batches';cache.mkdir(exist_ok=True);banks={};occs=[];elapsed=0.
    for j in range(0,len(val),32):
        W.guard();ids=val.id.iloc[j:j+32].to_numpy(dtype=str);npz=cache/f'{j:05d}.npz';js=cache/f'{j:05d}.json'
        if npz.exists() and js.exists():
            K.verify(npz,K.read(js)['sha256'])
            with np.load(npz,allow_pickle=False) as a:
                K.require(np.array_equal(a['id'],ids),'cached IDs mismatch');out={k:a[k] for k in a.files if k!='id'}
        else:
            start=time.perf_counter();raw=W.images(ids,W.C.TRAIN_DIR);centers=[(meta[i]['cy'],meta[i]['cx']) for i in ids];out={}
            for g in GEO:
                clean=bank(net,np.stack([geom(im,g,c) for im,c in zip(raw,centers,strict=True)]))
                for cond in ('clean_d4',*('perm_'+k for k in B.ORD[1:])):
                    order='RGB' if cond=='clean_d4' else cond[5:]
                    post=B.posterior(np.stack([W.T.permute(im,order) for im in raw]),helper)
                    scores=B.outputs(clean,post,order)
                    for mode in MODES:out[f'{g}__{cond}__{mode}']=scores[mode].astype(np.float32)
                # Mixed stress on native and zoom, blur stress native only, predeclared.
                extra=('mixture_A','blur_1.5') if g=='native224' else ('mixture_A',) if g=='zoom128' else ()
                for cond in extra:
                    obs=W.images(ids,W.C.TRAIN_DIR,cond);post=B.posterior(obs,helper)
                    b=bank(net,np.stack([geom(im,g,c) for im,c in zip(obs,centers,strict=True)]))
                    scores=B.outputs(b,post,'RGB')
                    for mode in MODES:out[f'{g}__{cond}__{mode}']=scores[mode].astype(np.float32)
            # Matched occlusion sensitivity, no automatic object exclusion.
            ii=[];oc=[]
            for k,im in enumerate(raw):
                a=occlusions(im,image_info(im))
                if a is not None:ii.append(k);oc.extend(a)
            out['occ_idx']=np.array(ii,dtype=np.int64)
            out['occ_p']=occlusion_pred(net,np.stack(oc)).reshape(len(ii),3,10) if oc else np.empty((0,3,10))
            W.np_save(npz,id=ids,**out);K.write(js,{'sha256':K.sha(npz),'seconds':time.perf_counter()-start})
        elapsed+=K.read(js)['seconds']
        for k,v in out.items():
            if not k.startswith('occ_'):banks.setdefault(k,[]).append(v)
        for k,v in zip(out['occ_idx'],out['occ_p'],strict=True):occs.append((ids[k],v))
        K.write(OUT/'status.json',dict(state='running',active=f'fold{f}',images_done=min(j+32,len(val)),images_total=len(val),seconds=elapsed,deadline=None))
        print('DETAIL',f,min(j+32,len(val)),len(val),'batch seconds',round(K.read(js)['seconds'],2),flush=True)
    pred={}
    for cond in CONDS:
        for mode in MODES:pred[f'full__{cond}__{mode}']=read_probs(q/f'{cond}__{mode}.csv',val.id)
    for k,v in banks.items():pred[k]=np.concatenate(v).astype(float)
    for k,v in list(pred.items()):
        g,cond,mode=k.split('__')
        if g in ('native224','zoom128'):
            base=pred[f'full__{cond}__{mode}']
            for name,a in [('context75',.75),('context50',.5)]:pred[f'{g}_{name}__{cond}__{mode}']=a*base+(1-a)*v
    y=val.label.to_numpy();report={}
    for k,v in pred.items():
        K.require(v.shape==(len(val),10) and np.isfinite(v).all() and np.allclose(v.sum(1),1,atol=1e-5),'output shape')
        W.C.save_probs(p/f'{k}.csv',val,v)
        report[k]=float(f1_score(y,v.argmax(1),average='weighted',zero_division=0))
    rows=[]
    for i,v in occs:
        for mode,x in zip(('neighbor','central_control','sky_control'),v,strict=True):
            rows.append(dict(id=i,mode=mode,**dict(zip(K.PC,x,strict=True))))
    K.atomic(p/'occlusion.csv',pd.DataFrame(rows,columns=['id','mode',*K.PC]).to_csv(index=False))
    K.write(p/'geometry_metrics.json',dict(scores=report,seconds=elapsed,base_sha=basehash))
    K.complete(p,seconds=elapsed)
    print('DETAIL COMPLETE',f,flush=True)
def score(y,p):
    q=p.argmax(1);c=confusion_matrix(y,q,labels=np.arange(10))
    return dict(n=len(y),weighted_f1=float(f1_score(y,q,average='weighted',zero_division=0)),macro_f1=float(f1_score(y,q,average='macro',zero_division=0)),per_class=f1_score(y,q,labels=np.arange(10),average=None,zero_division=0).tolist(),accuracy=float((q==y).mean()),confusion=c.tolist(),targeted=int(c[0,7]+c[7,0]+c[6,7]+c[7,6]),spiral_6_7=int(c[6,7]+c[7,6]))
def blind_sheet(ids,path,meta):
    # No truth, predicted labels or confidences printed on image grid.
    n=len(ids);canvas=Image.new('RGB',(3*528,((n+2)//3)*154),(22,22,22));draw=ImageDraw.Draw(canvas)
    for j,i in enumerate(ids):
        im=W.images([i],W.C.TRAIN_DIR)[0];r=meta[i];center=(r['cy'],r['cx'])
        x=(j%3)*528;y=(j//3)*154
        for k,g in enumerate(('full','down64','native224','zoom128')):
            a=im if g=='full' else geom(im,g,center)
            canvas.paste(Image.fromarray(a).resize((128,128)),(x+132*k,y));draw.text((x+132*k+2,y+129),g,fill='white')
        draw.text((x+2,y+141),f'{j+1:03d} {i}',fill='white')
    canvas.save(path)
def aggregate(m,meta):
    y=m.label.to_numpy();arc=K.hashlist(K.W12/'SHA256SUMS')
    def old(name):
        rel=f'oof/{name}.csv';K.verify(K.W12/rel,arc[rel]);return W.C.load_probs(K.W12/rel,m,'group')
    hp,res,d2=(old(k) for k in ('HP6','ResN2','D2__1234'));reference=.5*hp+.25*res+.25*d2
    wrong=(hp.argmax(1)!=y)&(res.argmax(1)!=y)&(d2.argmax(1)!=y);r=reference.argmax(1)
    folds=[OUT/f'fold{f}' for f in (1,2,3,4)]
    for f in folds:K.validate_completion(f,['geometry_metrics.json','strata.csv','occlusion.csv'])
    st=pd.concat([pd.read_csv(f/'strata.csv') for f in folds]).set_index('id').loc[m.id]
    K.atomic(OUT/'strata.csv',st.reset_index().to_csv(index=False))
    name_sets=[{p.name for p in f.glob('*__*__*.csv')} for f in folds]
    K.require(all(s==name_sets[0] for s in name_sets),'fold variant files differ')
    names=sorted(name_sets[0])
    outdir=OUT/'oof';outdir.mkdir(exist_ok=True)
    data={}
    for name in names:
        a=pd.concat([pd.read_csv(f/name) for f in folds]);K.require(a.id.is_unique and set(a.id)==set(m.id),'OOF IDs')
        a=a.set_index('id').loc[m.id]
        K.require(all(np.array_equal(a[k],m[k]) for k in ('label','fold','group')),'OOF metadata')
        p=a[K.PC].to_numpy(float);p/=p.sum(1,keepdims=True);data[name[:-4]]=p;W.C.save_probs(outdir/name,m,p)
    base={k:old(k) for k in ('HP6','ResN2','D2__1234')}
    result={};report_rows=[];strata_rows=[]
    masks={'pooled':np.ones(len(m),bool),'screen':m.fold.isin([1,4]).to_numpy(),'confirmation':m.fold.isin([2,3]).to_numpy()}
    boot={k:W.C.FamilyBootstrap(m.group.to_numpy()[m0]) for k,m0 in masks.items()}
    for key,p in data.items():
        g,cond,mode=key.split('__');entry={}
        control=data[f'full__{cond}__{mode}']
        for scope,mask in masks.items():
            e=score(y[mask],p[mask]);e['vs_full_same_policy']=e['weighted_f1']-score(y[mask],control[mask])['weighted_f1']
            if cond=='clean_d4':
                blend=.5*hp+.25*res+.25*p;bp=blend.argmax(1);refscore=score(y[mask],reference[mask]);be=score(y[mask],blend[mask]);joint=wrong&mask
                e.update(ensemble=be,ensemble_delta=be['weighted_f1']-refscore['weighted_f1'],macro_delta=be['macro_f1']-refscore['macro_f1'],joint_n=int(joint.sum()),joint_rescues=int(((bp==y)&(r!=y)&joint).sum()),joint_breaks=int(((bp!=y)&(r==y)&joint).sum()),all_rescues=int(((bp==y)&(r!=y)&mask).sum()),all_breaks=int(((bp!=y)&(r==y)&mask).sum()),targeted_reduction=(refscore['targeted']-be['targeted'])/max(1,refscore['targeted']))
                e['joint_net']=e['joint_rescues']-e['joint_breaks']
                # Grouped CI for clean candidate mixtures and fixed full reference only.
                e['paired_group_bootstrap']=boot[scope].paired_delta(y[mask],bp[mask],r[mask])
                if scope=='pooled':
                    for col in ('size_bin','blur_bin','acquisition_proxy','nearby_bin','faint_bin'):
                        for level in sorted(st[col].unique()):
                            sub=st[col].to_numpy()==level;s=score(y[sub],p[sub]);se=score(y[sub],blend[sub]);sr=score(y[sub],reference[sub]);joint2=wrong&sub
                            strata_rows.append(dict(candidate=key,stratum=col,level=level,n=int(sub.sum()),weighted_f1=s['weighted_f1'],ensemble_f1=se['weighted_f1'],reference_f1=sr['weighted_f1'],class6=s['per_class'][6],class7=s['per_class'][7],class0=s['per_class'][0],class1=s['per_class'][1],joint_n=int(joint2.sum()),joint_rescues=int(((bp==y)&(r!=y)&joint2).sum()),joint_breaks=int(((bp!=y)&(r==y)&joint2).sum()),mean_confidence=float(p[sub].max(1).mean()),descriptive_only=int(sub.sum())<30))
            if scope=='pooled' and cond!='clean_d4':
                for col in ('size_bin','blur_bin','acquisition_proxy','nearby_bin','faint_bin'):
                    for level in sorted(st[col].unique()):
                        sub=st[col].to_numpy()==level;s=score(y[sub],p[sub]);sr=score(y[sub],control[sub]);joint2=wrong&sub
                        strata_rows.append(dict(candidate=key,stratum=col,level=level,n=int(sub.sum()),weighted_f1=s['weighted_f1'],reference_f1=sr['weighted_f1'],class6=s['per_class'][6],class7=s['per_class'][7],class0=s['per_class'][0],class1=s['per_class'][1],joint_n=int(joint2.sum()),mean_confidence=float(p[sub].max(1).mean()),descriptive_only=int(sub.sum())<30))
            entry[scope]=e
        if cond=='clean_d4':
            a,b=entry['pooled'],entry['confirmation']
            gate=a['joint_net']>=5 and b['joint_net']>0 and ((a['ensemble_delta']>=.003 and b['ensemble_delta']>0) or (a['targeted_reduction']>=.1 and b['targeted_reduction']>0 and a['ensemble_delta']>=-.002 and b['ensemble_delta']>=-.002 and a['macro_delta']>=-.005 and b['macro_delta']>=-.005))
            entry['promotion']='eligible' if gate and '_context' in g else 'exploratory_or_control'
            report_rows.append(dict(candidate=key,standalone=a['weighted_f1'],ensemble=a['ensemble']['weighted_f1'],delta=a['ensemble_delta'],confirmation_delta=b['ensemble_delta'],joint_rescues=a['joint_rescues'],joint_breaks=a['joint_breaks'],joint_net=a['joint_net'],confirmation_joint_net=b['joint_net'],status=entry['promotion']))
        result[key]=entry
    K.write(OUT/'results.json',dict(reference_f1=score(y,reference)['weighted_f1'],joint_wrong=int(wrong.sum()),variants=result))
    K.atomic(OUT/'summary.csv',pd.DataFrame(report_rows).sort_values(['joint_net','ensemble'],ascending=False).to_csv(index=False))
    K.atomic(OUT/'stratified.csv',pd.DataFrame(strata_rows).to_csv(index=False))
    # Separate labels from visual-first contact sheets.
    confidence=np.minimum.reduce([hp.max(1),res.max(1),d2.max(1)])
    ranked=np.flatnonzero(wrong);ranked=ranked[np.argsort(-confidence[ranked],kind='stable')][:50]
    confident=np.flatnonzero(r!=y);confident=confident[np.argsort(-reference.max(1)[confident],kind='stable')][:50]
    for name,ii in [('joint_wrong',ranked),('confident_wrong',confident)]:
        ids=m.id.iloc[ii].tolist()
        if ids:blind_sheet(ids,OUT/f'{name}_blind.jpg',meta)
        t=m.iloc[ii].copy();t['hp6_pred']=hp.argmax(1)[ii];t['res_pred']=res.argmax(1)[ii];t['d2_pred']=d2.argmax(1)[ii];t['ensemble_pred']=r[ii];t['ensemble_confidence']=reference.max(1)[ii];t['min_member_confidence']=confidence[ii]
        for k in ('native224_context75__clean_d4__hard_d4','native224_context75__clean_d4__soft_d4','zoom128_context75__clean_d4__hard_d4'):
            if k in data:t[k+'_pred']=(.5*hp+.25*res+.25*data[k]).argmax(1)[ii]
        K.atomic(OUT/f'{name}_labels_after_visual_review.csv',t.to_csv(index=False))
    occ=pd.concat([pd.read_csv(f/'occlusion.csv') for f in folds])
    if len(occ):
        before=data['full__clean_d4__original_d4'];idx={i:j for j,i in enumerate(m.id)};oo=[]
        for mode,g in occ.groupby('mode'):
            jj=np.array([idx[i] for i in g.id]);v=g[K.PC].to_numpy();s=score(y[jj],v);b=score(y[jj],before[jj]);oo.append(dict(mode=mode,n=len(jj),f1=s['weighted_f1'],baseline=b['weighted_f1'],change=s['weighted_f1']-b['weighted_f1'],mean_true_probability_change=float((v[np.arange(len(jj)),y[jj]]-before[jj,y[jj]]).mean())))
        K.write(OUT/'occlusion_summary.json',oo)
    # No selection from the blind sheets or labels in this fixed research.
    df=pd.DataFrame(report_rows).sort_values(['joint_net','ensemble'],ascending=False)
    K.atomic(OUT/'REPORT.md','# Phase 10 results\nStrict grouped OOF, frozen D2, no final/test. Joint wrong: '+str(int(wrong.sum()))+'\nReference ensemble: '+str(score(y,reference)['weighted_f1'])+'\n\n'+df.head(12).to_csv(index=False)+'\n\nAcquisition modes are fold-trained image appearance proxies, not telescope metadata. Neighbor and faint structure proxies are not astronomical labels. Occlusion is sensitivity, not proof of attention. Visual-first contact sheets require human review. See results.json, stratified.csv and occlusion_summary.json.\n')
    K.write(OUT/'status.json',dict(state='complete',active=None,deadline=None,joint_wrong=int(wrong.sum()),completed_folds=[1,4,2,3]))
    print('DETAIL COMPLETE ALL',flush=True)
def main():
    synthetic()
    if '--synthetic' in sys.argv:return
    K.verify(OUT/'PROTOCOL.md',PROTOCOL)
    m=B.CT.preflight()
    K.require(K.read(RUN/'status.json').get('state')=='queue_processed','existing Wave11 queue not finished')
    with (B.OLD/'accelerator.lock').open('r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(4);torch.manual_seed(42);torch.xpu.manual_seed_all(42)
        K.write(OUT/'status.json',dict(state='running',active='proxy_extraction',deadline=None))
        meta=metadata(m)
        for f in (1,4,2,3):fold(f,m,meta)
        aggregate(m,meta)
if __name__=='__main__':main()
