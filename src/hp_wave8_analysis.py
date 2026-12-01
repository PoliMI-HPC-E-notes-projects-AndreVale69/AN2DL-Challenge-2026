"""HP Wave 8 analysis (CPU): standalone metrics, frozen blends with HP6/X58, paired safety-group
bootstrap, class-0 vs class-7 AUROC, error relations, robustness, Stage-C recurrence contrasts.
Gates and blend weights are read from protocol.json (frozen before any Wave8 result)."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from hp_foundation import ROOT,sha
from hp_wave5_audit import W5,STRICT,load_strict
from hp_wave2 import atomic_json
from hp_wave3 import PC,COLS,score
from hp_wave5_train import enrich
from hp_wave6_audit import checked
from hp_wave6_analysis import draws,boot,ci
from hp_wave8_features import R8,read
W7=ROOT/"outputs/runs/hp/wave7_seed_diversity_20261127";A=R8/"analysis"
def oof(root,folds,d,fname="probabilities.csv"):
    parts=[]
    for f in folds:
        va=d[d.fold.eq(f)].reset_index(drop=True);p=Path(root)/f"fold{f}"/fname;q=va[COLS].copy();q[PC]=checked(p,va);parts.append(q)
    return pd.concat(parts).set_index("id").loc[d.id][PC].to_numpy()
def complete(root,folds,fname="probabilities.csv"):return all((Path(root)/f"fold{f}"/fname).exists() for f in folds)
def refs(d,cond="identity"):
    full=load_strict();ix=pd.Index(full.id).get_indexer(d.id)
    if cond=="identity":
        hp=checked(W5/"oof/six_block/probabilities.csv",full)[ix];x=checked(W7/"external/x58/oof/baseline_identity.csv",full)[ix]
    else:
        hp=oof(W7/"bench/hp6_s42",sorted(d.fold.unique()),d,f"{cond}.csv");x=checked(W7/f"external/x58/oof/baseline_{cond}.csv",full)[ix]
    return hp,x
def auroc07(d,p):
    y=d.label.to_numpy();m=np.isin(y,[0,7]);s=p[m,0]/np.clip(p[m,0]+p[m,7],1e-12,None);return float(roc_auc_score(y[m]==0,s))
def metrics(d,p):
    s=enrich(score(d,p));y=d.label.to_numpy();c=p.max(1);ok=p.argmax(1)==y
    out=dict(weighted_f1=s["weighted_f1"],macro_f1=s["macro_f1"],accuracy=s["accuracy"],nll=s["nll"],brier=s["brier"],ece15=s["ece15"],auroc_0_vs_7=auroc07(d,p),errors=int((~ok).sum()),errors_conf_gt_0_9=int(((~ok)&(c>.9)).sum()),
             per_class={k:dict(f1=s["per_class"][str(k)]["f1-score"],recall=s["per_class"][str(k)]["recall"],support=s["per_class"][str(k)]["support"]) for k in range(10)},confusion=s["confusion"])
    return out
def paired(d,a,b,w):
    wa,fa=boot(d,a,w);wb,fb=boot(d,b,w);sa,sb=score(d,a),score(d,b)
    return dict(delta=sb["weighted_f1"]-sa["weighted_f1"],ci95=ci(wb-wa),macro_delta=sb["macro_f1"]-sa["macro_f1"],macro_ci95=ci(fb.mean(-1)-fa.mean(-1)),p_le_0=float(np.mean(wb-wa<=0)))
def relation(d,a,b):
    y=d.label.to_numpy();ea=a.argmax(1)!=y;eb=b.argmax(1)!=y
    return dict(disagreement=float((a.argmax(1)!=b.argmax(1)).mean()),error_phi=float(np.corrcoef(ea,eb)[0,1]),both_wrong=int((ea&eb).sum()),rescued_by_b=int((ea&~eb).sum()),harmed_by_b=int((~ea&eb).sum()))
def blends(hp,x,n):
    return dict(E1_hp50_x58_50=.5*hp+.5*x,B1_hp50_new50=.5*hp+.5*n,B2_third_each=(hp+x+n)/3,B3_hp40_x58_40_new20=.4*hp+.4*x+.2*n)
def candidate(label,root,folds=(1,2,3,4)):
    """Full evaluation of one candidate on the given folds (separately for 4-only, 1-3 and pooled)."""
    d0=load_strict();g=read(R8/"protocol.json")["gates"]["promotion"];res=dict(label=label,root=os.path.relpath(root,R8),folds=list(folds),scopes={})
    scopes={"pooled":list(folds)}
    if list(folds)==[1,2,3,4]:scopes.update(fold4_exploratory=[4],folds123_confirmation=[1,2,3])
    for sname,fs in scopes.items():
        d=d0[d0.fold.isin(fs)].reset_index(drop=True);w=draws(d);n=oof(root,fs,d);hp,x=refs(d);B=blends(hp,x,n)
        r=dict(n=len(d),standalone=metrics(d,n),hp6=metrics(d,hp),new_vs_hp6=paired(d,hp,n,w),relation_hp6=relation(d,hp,n),relation_x58=relation(d,x,n),
               blends={k:metrics(d,v) for k,v in B.items()},blend_vs_E1={k:paired(d,B["E1_hp50_x58_50"],v,w) for k,v in B.items() if k!="E1_hp50_x58_50"},
               per_fold={str(f):dict(new=score(d[d.fold.eq(f)],n[d.fold.eq(f).to_numpy()])["weighted_f1"],B3_minus_E1=score(d[d.fold.eq(f)],B["B3_hp40_x58_40_new20"][d.fold.eq(f).to_numpy()])["weighted_f1"]-score(d[d.fold.eq(f)],B["E1_hp50_x58_50"][d.fold.eq(f).to_numpy()])["weighted_f1"]) for f in fs})
        rob={}
        for c in ("mixture_A","blur_1.5"):
            if complete(root,fs,f"cond_{c}.csv") and all((W7/"bench/hp6_s42"/f"fold{f}"/f"{c}.csv").exists() for f in fs):
                nc=oof(root,fs,d,f"cond_{c}.csv");hc,xc=refs(d,c);Bc=blends(hc,xc,nc)
                rob[c]=dict(new=score(d,nc)["weighted_f1"],hp6=score(d,hc)["weighted_f1"],E1=score(d,Bc["E1_hp50_x58_50"])["weighted_f1"],B3=score(d,Bc["B3_hp40_x58_40_new20"])["weighted_f1"])
                rob[c]["B3_minus_E1"]=rob[c]["B3"]-rob[c]["E1"]
        r["robustness"]=rob;res["scopes"][sname]=r
    P=res["scopes"]["pooled"];b3=P["blend_vs_E1"]["B3_hp40_x58_40_new20"];e1=P["blends"]["E1_hp50_x58_50"];bb=P["blends"]["B3_hp40_x58_40_new20"]
    crit=dict(primary_B3=b3["delta"]>=g["blend_gain"],macro=b3["macro_delta"]>=-g["macro_drop"],
              focus_classes=all(bb["per_class"][k]["f1"]>=e1["per_class"][k]["f1"]-g["focus_class_f1_drop"] for k in (0,6,7)),
              minority=all(bb["per_class"][k]["recall"]>=e1["per_class"][k]["recall"]-g["class_recall_drop"] for k in range(10) if e1["per_class"][k]["support"]>=15),
              robustness=(P["robustness"]["mixture_A"]["B3_minus_E1"]>=-g["mixed_drop"]) if "mixture_A" in P["robustness"] else None)
    if "folds123_confirmation" in res["scopes"]:crit["confirmation_sign"]=res["scopes"]["folds123_confirmation"]["blend_vs_E1"]["B3_hp40_x58_40_new20"]["delta"]>0
    standalone=P["new_vs_hp6"]["delta"]>=g["standalone_gain"] and P["new_vs_hp6"]["macro_delta"]>=-g["macro_drop"]
    hetero=all(v for v in crit.values() if v is not None)
    res["gate"]=dict(heterogeneous=crit,heterogeneous_passed=bool(hetero and len(folds)==4),standalone_passed=bool(standalone and len(folds)==4),promoted=bool((hetero or standalone) and len(folds)==4),frozen=g)
    A.mkdir(parents=True,exist_ok=True);atomic_json(A/f"candidate_{label}.json",res)
    print("CANDIDATE",label,round(P["standalone"]["weighted_f1"],4),"B3-E1",round(b3["delta"],4),res["gate"]["promoted"],flush=True);return res
def screen(label,root):
    """Fold-4 exploratory screen only (no promotion claims)."""
    d0=load_strict();d=d0[d0.fold.eq(4)].reset_index(drop=True);w=draws(d);n=oof(root,[4],d);hp,x=refs(d);B=blends(hp,x,n)
    r=dict(label=label,standalone=metrics(d,n),B3_minus_E1=paired(d,B["E1_hp50_x58_50"],B["B3_hp40_x58_40_new20"],w),relation_hp6=relation(d,hp,n));A.mkdir(parents=True,exist_ok=True);atomic_json(A/f"screen_{label}.json",r);return r
def contrast(a_root,b_root,folds,tag):
    """b minus a on identical images (Stage C contrasts)."""
    d0=load_strict();out={}
    scopes={"pooled":list(folds)}
    if list(folds)==[1,2,3,4]:scopes.update(fold4_exploratory=[4],folds123_confirmation=[1,2,3])
    for s,fs in scopes.items():
        d=d0[d0.fold.isin(fs)].reset_index(drop=True);w=draws(d);a=oof(a_root,fs,d);b=oof(b_root,fs,d)
        out[s]=dict(a=metrics(d,a)["weighted_f1"],b=metrics(d,b)["weighted_f1"],**paired(d,a,b,w),relation=relation(d,a,b),per_fold={str(f):score(d[d.fold.eq(f)],b[d.fold.eq(f).to_numpy()])["weighted_f1"]-score(d[d.fold.eq(f)],a[d.fold.eq(f).to_numpy()])["weighted_f1"] for f in fs})
    A.mkdir(parents=True,exist_ok=True);atomic_json(A/f"contrast_{tag}.json",out);print("CONTRAST",tag,round(out["pooled"]["delta"],4),out["pooled"]["ci95"],flush=True);return out
def did(r1_full,r3_full,r1_half,r3_half,folds=(1,2,3,4)):
    """Difference-in-differences (R3-R1)@50% minus (R3-R1)@100% with a shared bootstrap."""
    d=load_strict();d=d[d.fold.isin(folds)].reset_index(drop=True);w=draws(d);P=[oof(r,folds,d) for r in (r1_full,r3_full,r1_half,r3_half)];B=[boot(d,p,w)[0] for p in P];S=[score(d,p)["weighted_f1"] for p in P]
    r=dict(full=dict(R1=S[0],R3=S[1],gap=S[1]-S[0]),half=dict(R1=S[2],R3=S[3],gap=S[3]-S[2]),did=(S[3]-S[2])-(S[1]-S[0]),did_ci95=ci((B[3]-B[2])-(B[1]-B[0])),half_gap_ci95=ci(B[3]-B[2]))
    atomic_json(A/"sample_efficiency.json",r);print("DID",r,flush=True);return r
if __name__=="__main__":
    c=sys.argv[1]
    if c=="candidate":candidate(sys.argv[2],R8/sys.argv[3],[int(x) for x in sys.argv[4].split(",")])
    elif c=="screen":screen(sys.argv[2],R8/sys.argv[3])
    elif c=="contrast":contrast(R8/sys.argv[2],R8/sys.argv[3],[int(x) for x in sys.argv[4].split(",")],sys.argv[5])
    elif c=="did":did(*[R8/x for x in sys.argv[2:6]])
