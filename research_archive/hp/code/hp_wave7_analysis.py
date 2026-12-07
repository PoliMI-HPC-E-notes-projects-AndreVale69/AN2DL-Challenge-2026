"""HP Wave 7 analysis: seed diversity, heterogeneous complementarity, epoch-16 budget,
label-smoothing curriculum gates. CPU only; strict development folds 1-4 only.
All comparisons and weights below were frozen in protocol.json before any Wave7 outcome.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import json
from pathlib import Path
import numpy as np,pandas as pd
from hp_foundation import ROOT,sha
from hp_wave5_audit import W5,STRICT,load_strict
from hp_wave2 import atomic_json
from hp_wave3 import PC,COLS,score
from hp_wave5_train import enrich
from hp_wave6_audit import checked
from hp_wave6_analysis import draws,boot,ci
from hp_wave7 import R,W6,ASTRA_TRAJ,ASTRA_SMOOTH,read
EX=R/"external";A=R/"analysis"
FOCUS=(0,6,7)
# ---------------------------------------------------------------- inputs
def wave7_probs(arm,epoch,folds,d):
    parts=[]
    for f in folds:
        o=R/"train"/arm/f"fold{f}";m=read(o/f"metrics_epoch{epoch}.json");p=o/f"probabilities_epoch{epoch}.csv";assert sha(p)==m["probabilities_sha256"]
        va=d[d.fold.eq(f)].reset_index(drop=True);q=va[COLS].copy();q[PC]=checked(p,va);parts.append(q)
    return pd.concat(parts).set_index("id").loc[d.id][PC].to_numpy()
def s42_probs(epoch,folds,d):
    if epoch==20:
        full=load_strict();p=checked(W5/"oof/six_block/probabilities.csv",full)
        for f in folds:   # OOF file equals the fold-specific development predictions
            va=full[full.fold.eq(f)].reset_index(drop=True);assert np.allclose(checked(W5/"train/six_block"/f"fold{f}"/"probabilities.csv",va),p[full.fold.eq(f).to_numpy()],atol=1e-7)
        return p[pd.Index(full.id).get_indexer(d.id)]
    assert list(folds)==[4],"seed-42 intermediate checkpoints exist only for fold 4 (Astra trajectory)"
    full=load_strict();va=full[full.fold.eq(4)].reset_index(drop=True);q=np.load(ASTRA_TRAJ/f"epoch{epoch}.npy")
    assert q.shape==(len(va),10);z=pd.DataFrame(q,columns=PC);z["id"]=va.id.to_numpy();return z.set_index("id").loc[d.id][PC].to_numpy()
def probs(arm,epoch,folds,d):return s42_probs(epoch,folds,d) if arm=="hp6_s42" else wave7_probs(arm,epoch,folds,d)
def externals(d):
    full=load_strict();ix=pd.Index(full.id).get_indexer(d.id);assert (ix>=0).all()
    x=checked(EX/"x58/oof/baseline_identity.csv",full);mild=checked(EX/"x58/oof/mild_identity.csv",full)
    dell=np.mean([checked(W6/"external/dell/predictions"/f"{s}_perm/clean_d4.csv",full) for s in ("primary_oof","seed43_oof","seed44_oof")],0)
    return dict(x58_original=x[ix],x58_mild=mild[ix],dell_perm=dell[ix])
def available(arm,epoch=20):
    if arm=="hp6_s42":return [1,2,3,4] if epoch==20 else [4]
    return [f for f in (1,2,3,4) if (R/"train"/arm/f"fold{f}"/f"metrics_epoch{epoch}.json").exists()]
# ---------------------------------------------------------------- metrics
def full_metrics(d,p):
    s=enrich(score(d,p));y=d.label.to_numpy();c=p.max(1);ok=p.argmax(1)==y
    s.update(mean_confidence_correct=float(c[ok].mean()),mean_confidence_incorrect=float(c[~ok].mean()),errors=int((~ok).sum()),errors_conf_gt_0_9=int(((~ok)&(c>.9)).sum()),
             confidence_quantiles=dict(correct=np.quantile(c[ok],[.1,.5,.9]).tolist(),incorrect=np.quantile(c[~ok],[.1,.5,.9]).tolist()))
    return s
def short(s):
    out=dict(weighted_f1=s["weighted_f1"],macro_f1=s["macro_f1"],accuracy=s["accuracy"],nll=s["nll"],brier=s["brier"],ece15=s["ece15"],errors=s.get("errors"),errors_conf_gt_0_9=s.get("errors_conf_gt_0_9"))
    for k in FOCUS:pc=s["per_class"][str(k)];out[f"class{k}_f1"]=pc["f1-score"];out[f"class{k}_recall"]=pc["recall"]
    return out
def paired(d,a,b,weights=None):
    """Paired source-family bootstrap (safety groups resampled within fold), b minus a."""
    w=weights or draws(d);wa,fa=boot(d,a,w);wb,fb=boot(d,b,w)
    sa,sb=score(d,a),score(d,b)
    return dict(weighted_delta=sb["weighted_f1"]-sa["weighted_f1"],weighted_ci95=ci(wb-wa),macro_delta=sb["macro_f1"]-sa["macro_f1"],macro_ci95=ci(fb.mean(-1)-fa.mean(-1)),
                p_delta_le_0=float(np.mean(wb-wa<=0)),class_f1_delta=[float(x) for x in (np.array([sb["per_class"][str(k)]["f1-score"] for k in range(10)])-np.array([sa["per_class"][str(k)]["f1-score"] for k in range(10)]))],
                class_f1_delta_ci95=np.quantile(fb-fa,[.025,.975],axis=0).T.tolist())
def relation(d,a,b):
    y=d.label.to_numpy();u=a.argmax(1);v=b.argmax(1);ea=u!=y;eb=v!=y
    phi=float(np.corrcoef(ea,eb)[0,1]);m=(a+b)/2;w=m.argmax(1)!=y
    return dict(disagreement=float((u!=v).mean()),error_correlation_phi=phi,both_wrong=int((ea&eb).sum()),only_a_wrong=int((ea&~eb).sum()),only_b_wrong=int((~ea&eb).sum()),
                mean_corrected_vs_a=int((ea&~w).sum()),mean_harmed_vs_a=int((~ea&w).sum()),mean_corrected_vs_b=int((eb&~w).sum()),mean_harmed_vs_b=int((~eb&w).sum()),
                per_class={str(k):dict(support=int((y==k).sum()),disagreement=float((u!=v)[y==k].mean()),corrected_vs_a=int(((y==k)&ea&~w).sum()),harmed_vs_a=int(((y==k)&~ea&w).sum())) for k in range(10)})
def transition(d,a,b):
    """Errors corrected and correct predictions lost going from a to b (e.g. epoch16 -> epoch20)."""
    y=d.label.to_numpy();ea=a.argmax(1)!=y;eb=b.argmax(1)!=y
    return dict(corrected=int((ea&~eb).sum()),lost=int((~ea&eb).sum()),per_class={str(k):dict(corrected=int(((y==k)&ea&~eb).sum()),lost=int(((y==k)&~ea&eb).sum())) for k in range(10)})
def per_fold(d,p):return {str(f):score(d[d.fold.eq(f)],p[d.fold.eq(f).to_numpy()])["weighted_f1"] for f in sorted(d.fold.unique())}
# ---------------------------------------------------------------- stage C
def seed_diversity():
    d=load_strict();folds=available("hp6_s43");assert folds==[1,2,3,4],folds
    g=read(R/"protocol.json")["gates"]["seed"];w=draws(d)
    a=probs("hp6_s42",20,folds,d);b=probs("hp6_s43",20,folds,d);c=.5*a+.5*b;ex=externals(d)
    models=dict(A_hp6_s42=a,B_hp6_s43=b,C_seed_mean=c)
    res=dict(n=len(d),groups=int(d.group.nunique()),folds=folds,models={k:full_metrics(d,v) for k,v in models.items()},per_fold={k:per_fold(d,v) for k,v in models.items()},
             paired=dict(B_minus_A=paired(d,a,b,w),C_minus_A=paired(d,a,c,w),C_minus_B=paired(d,b,c,w)),relation_A_B=relation(d,a,b))
    H=dict(
      ref_s42_x58_50_50=.5*a+.5*ex["x58_original"],
      ref_s42_60_x58o20_x58m20=.6*a+.2*ex["x58_original"]+.2*ex["x58_mild"],
      cand1_s42_50_x58o_50=.5*a+.5*ex["x58_original"],
      cand2_s43_50_x58o_50=.5*b+.5*ex["x58_original"],
      cand3_s42_25_s43_25_x58o_50=.25*a+.25*b+.5*ex["x58_original"],
      cand4_s42_30_s43_30_x58o_20_x58m_20=.3*a+.3*b+.2*ex["x58_original"]+.2*ex["x58_mild"],
      cand5_s42_30_s43_30_x58o_20_dellperm_20=.3*a+.3*b+.2*ex["x58_original"]+.2*ex["dell_perm"],
      ctx_s42_60_x58o20_dellperm20=.6*a+.2*ex["x58_original"]+.2*ex["dell_perm"])
    res["external_standalone"]={k:short(full_metrics(d,v)) for k,v in ex.items()}
    res["heterogeneous"]={k:dict(**short(full_metrics(d,v)),per_fold=per_fold(d,v)) for k,v in H.items()}
    res["heterogeneous_paired"]=dict(cand3_minus_cand1=paired(d,H["cand1_s42_50_x58o_50"],H["cand3_s42_25_s43_25_x58o_50"],w),
        cand4_minus_ref60_20_20=paired(d,H["ref_s42_60_x58o20_x58m20"],H["cand4_s42_30_s43_30_x58o_20_x58m_20"],w),
        cand5_minus_ctx60_20_20dell=paired(d,H["ctx_s42_60_x58o20_dellperm20"],H["cand5_s42_30_s43_30_x58o_20_dellperm_20"],w),
        cand2_minus_cand1=paired(d,H["cand1_s42_50_x58o_50"],H["cand2_s43_50_x58o_50"],w))
    # Robustness: complete benchmark coverage required
    rob={}
    from hp_wave6_train import CONDS
    if all((R/"bench"/n/f"fold{f}"/"benchmark.json").exists() for n in ("hp6_s42","hp6_s43") for f in folds):
        for cond in CONDS:
            pa=bench_probs("hp6_s42",cond,folds,d);pb=bench_probs("hp6_s43",cond,folds,d);pc=.5*pa+.5*pb
            rob[cond]=dict(A=score(d,pa)["weighted_f1"],B=score(d,pb)["weighted_f1"],C=score(d,pc)["weighted_f1"],C_minus_A=paired(d,pa,pc,w)["weighted_delta"])
        perms=[c for c in CONDS if c.startswith("perm_")];rob["perm_mean"]={k:float(np.mean([rob[c][k] for c in perms])) for k in ("A","B","C","C_minus_A")}
    res["robustness"]=rob
    # Frozen gate (protocol.json)
    mA,mC=res["models"]["A_hp6_s42"],res["models"]["C_seed_mean"];pc=res["paired"]["C_minus_A"]
    minority=[k for k in range(10) if mA["per_class"][str(k)]["support"]>=15 and mC["per_class"][str(k)]["f1-score"]<mA["per_class"][str(k)]["f1-score"]-g["class_f1_drop"]]
    crit=dict(weighted=pc["weighted_delta"]>=g["weighted_gain"],macro=pc["macro_delta"]>=-g["macro_drop"],minority=not minority,nll=mC["nll"]<=mA["nll"]+g["nll_increase"],ece=mC["ece15"]<=mA["ece15"]+g["ece_increase"],
              heterogeneous=res["heterogeneous_paired"]["cand3_minus_cand1"]["weighted_delta"]>=g["heterogeneous_min_delta"],
              robustness=(rob["mixture_A"]["C_minus_A"]>=-g["mixed_drop"]) if rob else None)
    passed=all(v for v in crit.values() if v is not None) and crit["robustness"] is not None
    res["gate"]=dict(criteria=crit,passed=bool(passed),minority_classes_failing=minority,frozen=g)
    A.mkdir(parents=True,exist_ok=True);atomic_json(A/"seed_diversity.json",res)
    q=d[COLS].copy();q[PC]=c;q.to_csv(A/"oof_seed_mean_s42_s43.csv",index=False);q[PC]=b;q.to_csv(A/"oof_hp6_s43_epoch20.csv",index=False)
    print("SEED",json.dumps(dict(A=mA["weighted_f1"],B=res["models"]["B_hp6_s43"]["weighted_f1"],C=mC["weighted_f1"],gate=res["gate"]["passed"])),flush=True);return res
def bench_probs(name,cond,folds,d):
    parts=[]
    for f in folds:
        o=R/"bench"/name/f"fold{f}";b=read(o/"benchmark.json");assert sha(o/f"{cond}.csv")==b["conditions"][cond]["probabilities_sha256"]
        va=d[d.fold.eq(f)].reset_index(drop=True);q=va[COLS].copy();q[PC]=checked(o/f"{cond}.csv",va);parts.append(q)
    return pd.concat(parts).set_index("id").loc[d.id][PC].to_numpy()
# ---------------------------------------------------------------- stage G / B
def epoch_budget(arm="hp6_s43"):
    d=load_strict();folds=available(arm,16);folds=[f for f in folds if f in available(arm,20)];assert folds
    dd=d[d.fold.isin(folds)].reset_index(drop=True);w=draws(dd);ex=externals(dd);res=dict(arm=arm,folds=folds,trajectory={})
    for f in folds:
        vf=d[d.fold.eq(f)].reset_index(drop=True);res["trajectory"][str(f)]={str(e):short(full_metrics(vf,wave7_probs(arm,e,[f],vf))) for e in (4,8,12,16,20) if (R/"train"/arm/f"fold{f}"/f"metrics_epoch{e}.json").exists()}
    p16=wave7_probs(arm,16,folds,dd);p20=wave7_probs(arm,20,folds,dd)
    res["pooled"]=dict(epoch16=short(full_metrics(dd,p16)),epoch20=short(full_metrics(dd,p20)),e20_minus_e16=paired(dd,p16,p20,w),transition_16_to_20=transition(dd,p16,p20),
        per_fold16=per_fold(dd,p16),per_fold20=per_fold(dd,p20),
        hetero_x58_50_50=dict(epoch16=score(dd,.5*p16+.5*ex["x58_original"])["weighted_f1"],epoch20=score(dd,.5*p20+.5*ex["x58_original"])["weighted_f1"]))
    # Seed ensemble at matched stage: only fold 4 has a seed-42 epoch-16 checkpoint (Astra).
    if 4 in folds:
        v4=d[d.fold.eq(4)].reset_index(drop=True);a16=s42_probs(16,[4],v4);a20=s42_probs(20,[4],v4);b16=wave7_probs(arm,16,[4],v4);b20=wave7_probs(arm,20,[4],v4)
        assert np.abs(np.load(ASTRA_TRAJ/"epoch20.npy")-a20).max()<1e-5
        res["fold4_matched_seed_ensemble"]=dict(s42_e16=score(v4,a16)["weighted_f1"],s42_e20=score(v4,a20)["weighted_f1"],s43_e16=score(v4,b16)["weighted_f1"],s43_e20=score(v4,b20)["weighted_f1"],
            mean_e16=score(v4,.5*a16+.5*b16)["weighted_f1"],mean_e20=score(v4,.5*a20+.5*b20)["weighted_f1"],transition_s42_16_to_20=transition(v4,a16,a20))
    res["missing"]="Seed-42 epoch-16 predictions on folds 1-3 do not exist (Wave5 kept only the final epoch-20 checkpoint); not fabricated."
    g=read(R/"protocol.json")["gates"]["epoch16"];pf=res["pooled"]
    res["gate"]=dict(pooled_within=pf["epoch20"]["weighted_f1"]-pf["epoch16"]["weighted_f1"]<=g["pooled_max_loss"],
        folds_within=sum(pf["per_fold20"][k]-pf["per_fold16"][k]<=g["fold_max_loss"] for k in pf["per_fold20"])>=g["min_folds_within"] if len(folds)==4 else None)
    res["gate"]["competitive"]=bool(res["gate"]["pooled_within"] and res["gate"]["folds_within"]) if len(folds)==4 else None
    atomic_json(A/f"epoch_budget_{arm}.json",res);print("EPOCH16",arm,pf["epoch16"]["weighted_f1"],pf["epoch20"]["weighted_f1"],flush=True);return res
# ---------------------------------------------------------------- stage D/E/F
def curriculum(arm,folds,tag,control="hp6_s42"):
    d=load_strict();dd=d[d.fold.isin(folds)].reset_index(drop=True);w=draws(dd);ex=externals(dd);g=read(R/"protocol.json")["gates"]["curriculum"]
    a=probs(control,20,folds,dd);b=wave7_probs(arm,20,folds,dd);ma,mb=full_metrics(dd,a),full_metrics(dd,b)
    res=dict(arm=arm,control=control,folds=folds,scope=tag,control_metrics=short(ma),candidate_metrics=short(mb),paired=paired(dd,a,b,w),relation=relation(dd,a,b),
             per_fold=dict(control=per_fold(dd,a),candidate=per_fold(dd,b)),per_class=dict(control=ma["per_class"],candidate=mb["per_class"]),confusion=dict(control=ma["confusion"],candidate=mb["confusion"]))
    res["heterogeneous"]={k:dict(control=score(dd,wa*a+wx*ex["x58_original"])["weighted_f1"],candidate=score(dd,wa*b+wx*ex["x58_original"])["weighted_f1"]) for k,(wa,wx) in dict(hp50_x58o50=(.5,.5)).items()}
    for k,v in res["heterogeneous"].items():v["delta"]=v["candidate"]-v["control"]
    # trajectory vs Astra on fold 4 (hard and constant-eps runs, same seed/order)
    if folds==[4]:
        v4=dd;tr={}
        for e in EVAL:
            row=dict(curriculum=score(v4,wave7_probs(arm,e,[4],v4)))
            for lab,root in (("hard",ASTRA_TRAJ),("constant_eps0.1",ASTRA_SMOOTH)):
                q=np.load(root/f"epoch{e}.npy");row[lab]=score(v4,q)
            tr[str(e)]={k:dict(weighted_f1=v["weighted_f1"],macro_f1=v["macro_f1"],nll=v["nll"],ece15=v["ece15"],brier=v["brier"]) for k,v in row.items()}
        res["trajectory_fold4"]=tr
    minority=[k for k in range(10) if ma["per_class"][str(k)]["support"]>=15 and mb["per_class"][str(k)]["recall"]<ma["per_class"][str(k)]["recall"]-g["recall_drop"]]
    p=res["paired"]
    if "screen" in tag:
        crit=dict(weighted=p["weighted_delta"]>=g["screen_weighted_gain"],macro=p["macro_delta"]>=-g["macro_drop"],minority=not minority,ece=mb["ece15"]<=ma["ece15"]+g["ece_increase"],
                  nll=mb["nll"]<=ma["nll"]+g["nll_increase"],heterogeneous=res["heterogeneous"]["hp50_x58o50"]["delta"]>=-g["heterogeneous_drop"])
    else:
        pf=res["per_fold"];crit=dict(weighted=p["weighted_delta"]>=g["confirm_weighted_gain"],positive_folds=sum(pf["candidate"][k]>pf["control"][k] for k in pf["control"])>=g["confirm_min_positive_folds"],
                  macro=p["macro_delta"]>=-g["macro_drop"],minority=not minority,heterogeneous=res["heterogeneous"]["hp50_x58o50"]["delta"]>=-g["heterogeneous_drop"])
    res["gate"]=dict(criteria=crit,passed=bool(all(crit.values())),minority_classes_failing=minority,frozen=g)
    A.mkdir(parents=True,exist_ok=True);atomic_json(A/f"curriculum_{arm}_{tag}.json",res);print("CURRICULUM",arm,tag,p["weighted_delta"],res["gate"]["passed"],flush=True);return res
EVAL=(4,8,12,16,20)
if __name__=="__main__":
    import sys
    if sys.argv[1]=="seed":seed_diversity()
    elif sys.argv[1]=="epoch":epoch_budget(sys.argv[2] if len(sys.argv)>2 else "hp6_s43")
    elif sys.argv[1]=="curriculum":curriculum(sys.argv[2],[int(x) for x in sys.argv[3].split(",")],sys.argv[4],sys.argv[5] if len(sys.argv)>5 else "hp6_s42")
