"""Matched development comparison, stratified group bootstrap, fixed ensembles."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import json,time,math
from pathlib import Path
import numpy as np,pandas as pd
from hp_wave6_audit import R,D,X,read,checked
from hp_wave5_audit import W5,STRICT,load_strict
from hp_foundation import sha
from hp_wave2 import atomic_json
from hp_wave3 import PC,COLS,score
from hp_wave5_train import enrich
from hp_wave6_train import CONDS,PERMS
def cm_metrics(c):
    sup=c.sum(-1);pred=c.sum(-2);tp=np.diagonal(c,axis1=-2,axis2=-1);f=np.divide(2*tp,sup+pred,out=np.zeros_like(tp,dtype=float),where=sup+pred>0);return (f*sup).sum(-1)/sup.sum(-1),f
def draws(d):
    rng=np.random.default_rng(20261127);out=[]
    for f in sorted(d.fold.unique()):
        ix=np.flatnonzero(d.fold.eq(f));g,gi=np.unique(d.group.iloc[ix],return_inverse=True)
        w=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=2000).astype(np.float32)
        out.append((ix,gi,w))
    return out
def boot(d,p,weights):
    cm=np.zeros((2000,100),np.float32);y=d.label.to_numpy();pred=p.argmax(1)
    for ix,gi,w in weights:
        a=np.zeros((w.shape[1],100),np.float32);np.add.at(a,(gi,10*y[ix]+pred[ix]),1);cm+=w@a
    return cm_metrics(cm.reshape(-1,10,10))
def ci(v):return np.quantile(v,[.025,.975]).tolist()
def probability(name,folds,cond,d):
    parts=[]
    for f in folds:
        p=R/"bench"/name/f"fold{f}";m=read(p/"benchmark.json");a=m["conditions"][cond];assert sha(p/f"{cond}.csv")==a["probabilities_sha256"] and a["strict_manifest_sha256"]==sha(STRICT)
        va=d[d.fold.eq(f)].reset_index(drop=True);z=checked(p/f"{cond}.csv",va);q=va[COLS].copy();q[PC]=z;parts.append(q)
    df=pd.concat(parts).set_index("id").loc[d.id].reset_index();return df[PC].to_numpy()
def diag(d,p):
    s=enrich(score(d,p));y=d.label.to_numpy();true=p[np.arange(len(y)),y];other=p.copy();other[np.arange(len(y)),y]=-1;rank=1+(p>true[:,None]).sum(1)
    s["class_diagnostics"]={str(k):dict(support=int((y==k).sum()),mean_true_probability=float(true[y==k].mean()),mean_margin=float((true-other.max(1))[y==k].mean()),mean_true_rank=float(rank[y==k].mean()),mean_confidence=float(p[y==k].max(1).mean())) for k in range(10)}
    return s
def rescue(d,a,b):
    y=d.label.to_numpy();u=a.argmax(1);v=b.argmax(1);aa=u==y;bb=v==y
    return dict(agreement=float((u==v).mean()),rescued=int((~aa&bb).sum()),harmed=int((aa&~bb).sum()),per_class={str(k):dict(support=int((y==k).sum()),rescued=int(((y==k)&~aa&bb).sum()),harmed=int(((y==k)&aa&~bb).sum())) for k in range(10)})
def external(d,cond):
    # Dell clean uses D4, stress C4; X58 uses internal Shared C4.
    dc="clean_d4" if cond=="identity" else cond
    if dc not in ["clean_d4","perm_RBG","perm_GRB","perm_GBR","perm_BRG","perm_BGR","mixture_A","blur_1.5"]:return None
    full=load_strict();ds=[]
    for s in ["primary_oof","seed43_oof","seed44_oof"]:
        ds.append(checked(D/f"predictions/{s}_perm/{dc}.csv",full))
    x=checked(X/f"metrics/baseline_oof/baseline_{cond}.csv",full)
    ix=pd.Index(full.id).get_indexer(d.id);assert (ix>=0).all()
    return np.mean(ds,axis=0)[ix],x[ix]
def compare(name,baseline,folds,tag):
    d=load_strict();d=d[d.fold.isin(folds)].reset_index(drop=True);out=R/"comparisons"/tag;out.mkdir(parents=True,exist_ok=True)
    if (out/"analysis.json").exists():return read(out/"analysis.json")
    weights=draws(d);A={};B={};M={};boots={};effects={};ens={};perms=["perm_"+p for p in PERMS[1:]]
    for cond in CONDS:
        a=probability(baseline,folds,cond,d);b=probability(name,folds,cond,d);A[cond]=a;B[cond]=b
        ma,mb=diag(d,a),diag(d,b);wa,fa=boot(d,a,weights);wb,fb=boot(d,b,weights);boots[cond]=(wa,wb)
        M[cond]={"baseline":ma,"candidate":mb};effects[cond]=dict(weighted_delta=mb["weighted_f1"]-ma["weighted_f1"],ci95=ci(wb-wa),class_f1_delta_ci95=np.quantile(fb-fa,[.025,.975],axis=0).T.tolist(),**rescue(d,a,b))
        q=d[COLS].copy();q[PC]=b;q.to_csv(out/f"{cond}.csv",index=False)
        ex=external(d,cond)
        if ex is not None:
            dell,x=ex
            for label,pa,pb in [("hp70_dell30",.7*a+.3*dell,.7*b+.3*dell),("hp50_x58_50",.5*a+.5*x,.5*b+.5*x),("hp50_dell25_x58_25",.5*a+.25*dell+.25*x,.5*b+.25*dell+.25*x)]:
                ea,eb=diag(d,pa),diag(d,pb);ens.setdefault(label,{})[cond]=dict(baseline=ea["weighted_f1"],candidate=eb["weighted_f1"],delta=eb["weighted_f1"]-ea["weighted_f1"],nll_delta=eb["nll"]-ea["nll"],**rescue(d,pa,pb))
    def summary(side,pp):
        s=M["identity"][side];pv=[M[c][side]["weighted_f1"] for c in perms]
        y=pd.concat([d]*5,ignore_index=True);pool=score(y,np.concatenate([pp[c] for c in perms]))["weighted_f1"]
        return dict(clean=s["weighted_f1"],macro=s["macro_f1"],nll=s["nll"],ece=s["ece15"],brier=s["brier"],perm_mean=float(np.mean(pv)),perm_worst=min(pv),perm_pooled=pool,mix=M["mixture_A"][side]["weighted_f1"],strong_blur=M["blur_1.5"][side]["weighted_f1"],class0_f1=s["per_class"]["0"]["f1-score"],class0_recall=s["per_class"]["0"]["recall"],targeted_errors=sum(s["targeted_confusions"].values()))
    sa,sb=summary("baseline",A),summary("candidate",B);delta={k:sb[k]-sa[k] for k in sa};perm_ci=ci(np.mean([boots[c][1]-boots[c][0] for c in perms],axis=0))
    minority=[];collapse=[]
    for k in range(10):
        pa=M["identity"]["baseline"]["per_class"][str(k)];pb=M["identity"]["candidate"]["per_class"][str(k)]
        if pa["support"]>=15 and pb["recall"]<pa["recall"]-.15:minority.append(k)
        if pa["support"]>=15 and pa["recall"]>.15 and pb["recall"]<=.05:collapse.append(k)
    # Compare own corruptions to identity, all classes including rare support.
    consistency={side:{c:rescue(d,pp["identity"],pp[c]) for c in CONDS} for side,pp in [("baseline",A),("candidate",B)]}
    folds_metrics={}
    for f in folds:
        mask=d.fold.eq(f).to_numpy();vf=d[mask].reset_index(drop=True);folds_metrics[str(f)]={c:{"baseline":score(vf,A[c][mask])["weighted_f1"],"candidate":score(vf,B[c][mask])["weighted_f1"]} for c in ["identity","mixture_A"]}
    r=dict(experiment=name,baseline=baseline,folds=folds,complete_oof=len(folds)==4,n=len(d),groups=int(d.group.nunique()),baseline_summary=sa,candidate_summary=sb,delta=delta,conditions=M,paired=effects,perm_mean_ci95=perm_ci,minority_recall_drop_gt_15pp=minority,collapsed_classes=collapse,fold_metrics=folds_metrics,consistency=consistency,ensembles=ens,ensemble_scope="Fixed HP70/Dell30, HP50/X58-43 50, HP50/Dell25/X58-43 25; Dell three-seed permutation OOF, X58 strict original seed43 OOF. Clean Dell D4, HP C4, X58 internal C4. Mixed and blur native transforms exact; X58 perm-only after its own normalization, not asserted pixel-equivalent. Conditional fitted-model bootstrap, no seed or model-selection uncertainty.")
    atomic_json(out/"analysis.json",r)
    pd.DataFrame([{"condition":c,"baseline_f1":v["baseline"]["weighted_f1"],"candidate_f1":v["candidate"]["weighted_f1"],"delta":effects[c]["weighted_delta"],"ci_low":effects[c]["ci95"][0],"ci_high":effects[c]["ci95"][1]} for c,v in M.items()]).to_csv(out/"summary.csv",index=False)
    print("COMPARE",tag,delta,flush=True);return r
def gate(r,kind,confirm=False):
    g=read(R/"protocol.json")["gates"];d=r["delta"];base=r["baseline_summary"];can=r["candidate_summary"]
    # Practical screens, not equivalence tests. Ensemble gate uses fixed weights only.
    ensemble_ok=all(v["identity"]["delta"]>=-.005 and v["mixture_A"]["delta"]>=-.005 for v in r["ensembles"].values())
    criteria=dict(clean=d["clean"]>=(-g["perm_clean_drop"] if kind=="perm" else g["architecture_clean_gain"]),macro=d["macro"]>=-g["macro_drop"],nll=d["nll"]<=g["nll_max_increase"],ece=d["ece"]<=g["ece_max_increase"],class0_f1=d["class0_f1"]>=-g["class0_f1_drop"],class0_recall=d["class0_recall"]>=-g["class0_recall_drop"],minority=not r["minority_recall_drop_gt_15pp"],collapse=not r["collapsed_classes"],ensemble=ensemble_ok)
    if kind=="perm":criteria.update(permutation=d["perm_mean"]>=g["perm_mean_gain"],mixed=d["mix"]>=g["mixed_gain"])
    else:criteria.update(mixed=d["mix"]>=-g["architecture_mix_drop"])
    if confirm:
        f=r["fold_metrics"];criteria["complete_oof"]=r["complete_oof"]
        if kind=="perm":criteria["positive_mixed_folds"]=sum(v["mixture_A"]["candidate"]>v["mixture_A"]["baseline"] for v in f.values())>=3
        else:criteria["better_confirm_folds"]=sum(f[str(i)]["identity"]["candidate"]>f[str(i)]["identity"]["baseline"] for i in (1,2,3))>=2
    return dict(passed=bool(all(criteria.values())),criteria=criteria,scope="confirmation" if confirm else "exploratory",type=kind,delta=d,paired_clean_ci95=r["paired"]["identity"]["ci95"],paired_mix_ci95=r["paired"]["mixture_A"]["ci95"],paired_perm_mean_ci95=r["perm_mean_ci95"])
