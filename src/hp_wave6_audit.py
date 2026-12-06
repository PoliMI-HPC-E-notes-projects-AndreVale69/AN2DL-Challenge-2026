"""Wave6 read-only audit of strict inputs and prior artifacts. No final/test images."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import ast,json,hashlib,shutil,platform,time,subprocess,importlib.metadata
from pathlib import Path
import numpy as np,pandas as pd,torch
from hp_foundation import ROOT,OUT,MANIFEST,SPLIT,sha,git
from hp_wave5_audit import W5,ASTRA,STRICT,load_strict,cache_info
from hp_wave5_train import SPECS
from hp_wave3 import PC,COLS,score
from hp_wave2 import atomic_json
R=OUT/"wave6_robust_foundation_20261127";EX=R/"external";D=EX/"dell";X=EX/"x58"
def read(p):return json.loads(p.read_text())
def checked(p,d):
    a=pd.read_csv(p);assert a.id.is_unique and set(a.id)==set(d.id)
    a=a.set_index("id").loc[d.id].reset_index();assert a.label.equals(d.label.reset_index(drop=True)) and a.fold.equals(d.fold.reset_index(drop=True))
    assert list(k for k in a if k.startswith("p") and k[1:].isdigit())==PC
    if "safety_guard" in a:assert a.safety_guard.equals(d.group.reset_index(drop=True))
    else:assert a.group.equals(d.group.reset_index(drop=True))
    p=a[PC].to_numpy(np.float32);assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5,rtol=0);return p
def audit():
    d=load_strict();assert sha(STRICT)=="2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8"
    assert sha(D/"manifests/strict_development.csv")==sha(STRICT)
    x=pd.read_csv(X/"configs/strict_manifest.csv").set_index("id").loc[d.id].reset_index()
    assert x[["id","label","fold"]].equals(d[["id","label","fold"]]) and x.safety_guard.equals(d.group) and x.group.equals(d.historical_group)
    for n,v in read(EX/"transfer_receipt.json").items():assert sha(EX/n)==v["sha256"],n
    assert read(D/"reports/integrity.json")["mismatches"]==[] and read(D/"reports/integrity.json")["cache_mismatches"]==[]
    assert "live rules exit=0" in (D/"protocols/rules_check.txt").read_text()
    p=read(W5/"protocol.json");assert p["strict_manifest_sha256"]==sha(STRICT)
    for n,h in p["source_sha256"].items():assert sha(ROOT/"src"/n)==h,n
    a=read(W5/"audit.json");assert a["original_manifest_sha256"]==sha(MANIFEST) and a["original_split_sha256"]==sha(SPLIT)
    for n,h in a["astra_sha256"].items():assert sha(ASTRA/n)==h,n
    assert read(W5/"pipeline_status.json")["stage"]=="primary_complete"
    prior={}
    for n in ["independent_submission_v1","independent_submission_v2","independent_submission_v3_hp6"]:
        q=OUT/n;r=read(q/"completion_report.json")
        # Hash only archived final artifacts, never deserialize final models in development.
        for f,h in r["files_sha256"].items():assert sha(q/f)==h,(n,f)
        prior[n]={"report_sha256":sha(q/"completion_report.json"),"files_verified":len(r["files_sha256"])}
    q=OUT/"heterogeneous_submission_v3";m=read(q/"transfer_manifest.json");assert all(sha(q/n)==h for n,h in m.items());prior[q.name]={"manifest_sha256":sha(q/"transfer_manifest.json")}
    refs={}
    for name in ["hp4_control","six_block","hp4_cls_radial"]:
        pp=[]
        for f in (1,2,3,4):
            q=W5/"train"/name/f"fold{f}";c=read(q/"config.json");m=read(q/"metrics.json");tr=d[d.fold.ne(f)].reset_index(drop=True);va=d[d.fold.eq(f)].reset_index(drop=True)
            assert pd.read_csv(q/"training_membership.csv").equals(tr) and pd.read_csv(q/"evaluation_membership.csv").equals(va)
            assert c["spec"]==SPECS[name] and c["source_sha256"]==sha(ROOT/"src/hp_wave5_train.py") and c["strict_manifest_sha256"]==sha(STRICT)
            assert c["seed"]==42 and c["epochs"]==20 and c["effective_batch"]==32 and c["precision"]=="float32" and c["optimizer"]=="AdamW" and c["backbone_lr"]==3e-5 and c["head_lr"]==.001 and c["weight_decay"]==.01 and c["dropout"]==.1 and c["warmup_epochs"]==2 and c["clip_grad_norm"]==1 and c["training_views"]=="random C4" and c["inference"]=="C4 probability mean" and c["no_validation_selection"]
            assert sha(q/"final.pt")==m["checkpoint_sha256"] and len(read(q/"history.json"))==20 and m["training_exposures"]==20*len(tr) and m["optimizer_updates"]==20*((len(tr)+31)//32)
            z=checked(q/"probabilities.csv",va);assert abs(score(va,z)["weighted_f1"]-m["weighted_f1"])<1e-10
            pp.append({"fold":f,"config_sha256":sha(q/"config.json"),"probabilities_sha256":sha(q/"probabilities.csv"),"checkpoint_sha256":m["checkpoint_sha256"],"weighted_f1":m["weighted_f1"]})
        refs[name]=pp
    caches={}
    for b in [4,6]:
        p,m,ids,_=cache_info(b);assert sha(p/"prefix.npy")==m["prefix_sha256"];caches[str(b)]={"path":str(p),"metadata_sha256":sha(p/"metadata.json"),"prefix_sha256":m["prefix_sha256"],"boundary":12-b,"bytes":m["bytes"]}
    # Compare raw native transforms; implementations use different model normalization.
    import sys
    sys.path.insert(0,str(D/"src"));import ps_transforms as T
    from types import SimpleNamespace
    perms=["RBG","GRB","GBR","BRG","BGR"]
    def extract(path,names,ns):
        mod=ast.parse(path.read_text());nodes=[n for n in mod.body if isinstance(n,ast.FunctionDef) and n.name in names];assert {n.name for n in nodes}==set(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),ns);return ns
    dl=extract(D/"src/engine.py",["rng_for","spec"],dict(np=np,hashlib=hashlib,PERMS=perms))
    xx=extract(X/"src/common.py",["seed_of","mixture"],dict(np=np,hashlib=hashlib,PERMS=perms))
    assert all(dl["spec"](i,"mixture_A")==xx["mixture"](i) for i in d.id)
    same_transforms=sha(D/"src/ps_transforms.py")==sha(X/"opus/src/ps_transforms.py")
    assert same_transforms,"native transform source mismatch"
    h6=read(OUT/"independent_submission_v3_hp6/completion_report.json")
    atomic_json(R/"audit.json",dict(strict_sha256=sha(STRICT),eligible=len(d),groups=int(d.group.nunique()),folds=d.groupby("fold").size().to_dict(),reference=refs,prior_integrity=prior,caches=caches,astra_hashes=a["astra_sha256"],dell_receipt_sha256=sha(EX/"transfer_receipt.json"),native_transform_sha256=sha(D/"src/ps_transforms.py"),mixture_assignment_match_all2104=True,raw_transform_source_match=same_transforms,preprocessing_difference="Dell C4 stress RGB224 with its own normalization; X58 Shared C4 internal rotation and 128px asinh/noise normalization. X58 applies channel permutations after its preprocessing for permutation-only conditions. HP applies raw permutation before ImageNet normalization; compare mixed/blur raw condition and disclose permutation preprocessing distinction.",hp6_final_context={k:h6[k] for k in ["architecture","training","membership","validation"]},wave5_oof=read(W5/"oof_summary.json"),wave5_decisions=read(W5/"decisions.json"),environment=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),compute_capability=list(torch.cuda.get_device_capability()),native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),disk_free_bytes=shutil.disk_usage(R).free,git_revision=git("rev-parse","HEAD"),uv_lock_sha256=sha(ROOT/"uv.lock"),packages=sorted([{"name":x.metadata["Name"],"version":x.version} for x in importlib.metadata.distributions()],key=lambda x:x["name"].lower())),rules="Dell authenticated rules read exited 0; general-purpose pretrained permitted, external data prohibited. Existing DINOv2 only, label-preserving transformations of allowed development training inputs. No new weight or test access."))
    print("AUDIT PASS",len(d),"prior artifacts preserved; strict transforms identical",flush=True)
if __name__=="__main__":audit()
