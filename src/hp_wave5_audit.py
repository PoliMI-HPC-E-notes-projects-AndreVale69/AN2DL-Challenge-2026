"""Wave 5: read-only identity firewall and exact cache verification.
Never load an image outside the final strict development membership. Historical
caches are indexed by allowed IDs, not treated as new training populations.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="4"
import json,platform,subprocess,shutil,importlib.metadata,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from hp_foundation import ROOT,OUT,MANIFEST,SPLIT,sha,git
from hp_wave2 import dev,WEIGHT_HASH,PIN,atomic_json
from hp_wave3 import COLS
from hp_wave3_train import ids_hash
W5=OUT/"wave5";ASTRA=OUT/"data_utilization_astra_20261126";W4=OUT/"wave4";W2=OUT/"wave2"
STRICT=W5/"strict_development.csv"
def load_strict():
    d=pd.read_csv(STRICT);assert len(d)==2104 and d.id.is_unique
    assert d.groupby("group").fold.nunique().max()==1 and d.group.nunique()==2097
    assert d.groupby("fold").size().to_dict()=={1:515,2:531,3:533,4:525}
    return d
def cache_info(blocks):
    path=W4/f"prefix_base_blocks{blocks}_224_c4";m=json.loads((path/"metadata.json").read_text())
    assert m["prefix_blocks"]==12-blocks and m["blocks"]==blocks and m["checkpoint_sha256"]==WEIGHT_HASH["base"] and m["model"]["revision"]==PIN
    assert m["manifest_sha256"]==sha(MANIFEST) and m["split_sha256"]==sha(SPLIT)
    assert m["preprocessing"]=="Wave 1 full RGB bicubic resize 224, ImageNet mean/std" and m["precision"]=="float32" and m["views"]==[0,90,180,270]
    ids=pd.read_csv(path/"ids.csv");assert ids.equals(dev()[COLS].reset_index(drop=True)) and ids_hash(ids)==m["ids_sha256"]
    assert sha(path/"ids.csv")==m["ids_csv_sha256"]
    p=np.load(path/"prefix.npy",mmap_mode="r");assert p.shape==(2382,4,257,768) and p.dtype==np.float32 and list(p.shape)==m["shape"]
    return path,m,ids,p
def audit():
    assert git("branch","--show-current")=="exp/hp-foundation-models"
    W5.mkdir(exist_ok=True);assert not STRICT.exists(),"strict membership already frozen"
    expected=dict((n,h) for h,n in (line.split("  ",1) for line in (ASTRA/"SHA256SUMS").read_text().splitlines() if line.strip()))
    names=["research_report.md","results.json","reproduce.md","public_results_note.md","config/duplicate_firewall.json","manifests/duplicate_veto_dev.csv","manifests/family_disposition_dev.csv","manifests/review_packet.csv","tables/pilot_results.csv","tables/pilot_effects.csv","tables/archive_identity_counts.json","tables/guard_reasons.json"]+[f"manifests/pilot_fold{i}.csv" for i in range(1,5)]
    hashes={}
    for n in names:
        assert sha(ASTRA/n)==expected[n],n;hashes[n]=expected[n]
    ref=dev()[COLS].reset_index(drop=True);guard=pd.read_csv(ASTRA/"manifests/duplicate_veto_dev.csv",dtype={"guard_folds":str});assert guard.id.is_unique
    frames=[]
    for f in range(1,5):
        a=pd.read_csv(ASTRA/f"manifests/pilot_fold{f}.csv").sort_values("id").reset_index(drop=True)
        assert len(a)==2104 and a.id.is_unique and set(a.id)<=set(ref.id)
        assert a[COLS].equals(ref.set_index("id").loc[a.id].reset_index()[COLS])
        q=guard.set_index("id").loc[a.id];assert np.array_equal(q.safety_guard,a.guard) and np.array_equal(q.acquisition_family,a.acquisition_family)
        assert np.array_equal(q.guard_folds.astype(int),a.fold),"strict guard must belong to exactly one dev fold"
        assert np.array_equal(a.role_in_pilot,np.where(a.fold.eq(f),"evaluation","training"))
        assert not set(a.loc[a.fold.eq(f),"guard"])&set(a.loc[a.fold.ne(f),"guard"])
        frames.append(a.drop(columns="role_in_pilot"))
    assert all(a.equals(frames[0]) for a in frames)
    d=frames[0].rename(columns={"group":"historical_group","guard":"group"})
    assert d.groupby("group").fold.nunique().max()==1
    d.to_csv(STRICT,index=False);load_strict()
    excluded=ref[~ref.id.isin(d.id)].copy();assert len(excluded)==278
    excluded.to_csv(W5/"historical_clean_embargo.csv",index=False)
    # Verify existing cache digests once, never copy multi-gigabyte tensors.
    caches={}
    for b in (4,6):
        p,m,ids,_=cache_info(b);assert sha(p/"prefix.npy")==m["prefix_sha256"];caches[str(b)]={"path":str(p),"metadata_sha256":sha(p/"metadata.json"),"prefix_sha256":m["prefix_sha256"],"boundary":12-b}
    v1=OUT/"independent_submission_v1";v2=OUT/"independent_submission_v2";v3=OUT/"heterogeneous_submission_v3"
    prior={}
    for p in (v1,v2):
        r=json.loads((p/"completion_report.json").read_text())
        for n,h in r["files_sha256"].items():assert sha(p/n)==h,(p,n)
        prior[p.name]={"files_verified":len(r["files_sha256"]),"report_sha256":sha(p/"completion_report.json")}
    m=json.loads((v3/"transfer_manifest.json").read_text());assert all(sha(v3/n)==h for n,h in m.items());prior[v3.name]={"files_verified":len(m),"manifest_sha256":sha(v3/"transfer_manifest.json")}
    rpath=W4/"train/HP-W4-001_b4_cls_fold4_seed42";r=json.loads((rpath/"config.json").read_text())
    assert r["script_sha256"]==sha(ROOT/"src/hp_wave4_train.py") and r["blocks"]==4 and r["batch"]==32 and r["accum"]==1 and r["layerwise_lr_decay"] is None
    assert r["trainable_parameters"]==28365322 and r["epochs"]==20 and r["seed"]==42
    assert sha(rpath/"final.pt")==json.loads((rpath/"metrics.json").read_text())["checkpoint_sha256"]
    atomic_json(W5/"audit.json",dict(astra_sha256=hashes,strict_manifest_sha256=sha(STRICT),original_manifest_sha256=sha(MANIFEST),original_split_sha256=sha(SPLIT),eligible_count=len(d),embargoed_count=len(excluded),strict_groups=d.group.nunique().item() if hasattr(d.group.nunique(),"item") else int(d.group.nunique()),fold_counts={str(k):int(v) for k,v in d.groupby("fold").size().items()},historical_count=len(ref),caches=caches,prior_integrity=prior,historical_hp4_config=r,historical_hp4_config_sha256=sha(rpath/"config.json"),rules="Live Kaggle rules web recheck inaccessible on 2026-11-26; archived authenticated rules 2026-11-25, Astra recheck also unavailable. No new weights, external data, test-informed policies or final fit. Live instructor logbook checked 2026-11-26: inspect data and understand AI-assisted work.",environment=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,capability=list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None,bf16_supported=torch.cuda.is_bf16_supported(including_emulation=False) if torch.cuda.is_available() else False,git_commit=git("rev-parse","HEAD"),disk_free_bytes=shutil.disk_usage(W5).free,uv_lock_sha256=sha(ROOT/"uv.lock"),dependencies=sorted([{"name":x.metadata["Name"],"version":x.version} for x in importlib.metadata.distributions()],key=lambda x:x["name"].lower()))))
    print("AUDIT PASS",len(d),len(excluded),d.groupby("fold").size().to_dict(),flush=True)
if __name__=="__main__":audit()
