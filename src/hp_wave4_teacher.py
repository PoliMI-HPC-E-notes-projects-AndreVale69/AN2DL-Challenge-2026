"""Fold-specific ordinary offline KD targets; never access fold0 or competition images."""
import json,time,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from hp_foundation import ROOT,OUT,MANIFEST,SPLIT,sha,git
from hp_wave2 import dev,backbone,DEVICE,WEIGHT_HASH,atomic_json,hardware,reset,sync
from hp_wave3 import W3,COLS,PC,eval_logits,softmax
from hp_wave3_train import AdaptedClassifier,ids_hash,load_prefix
W4=OUT/"wave4"
def leakage(train,target,ev,cfg):
    assert train.id.is_unique and target.id.is_unique and ev.id.is_unique
    assert set(train.fold)==set(range(1,5))-{cfg["fold"]} and set(ev.fold)=={cfg["fold"]}
    assert ids_hash(train)==cfg["train_ids_sha256"] and ids_hash(ev)==cfg["validation_ids_sha256"]
    assert len(train)==cfg["train_count"] and len(ev)==cfg["val_count"]
    assert set(target.id)==set(train.id) and ids_hash(target)==ids_hash(train)
    assert not set(train.id)&set(ev.id) and not set(train.group)&set(ev.group)
    assert not set(target.id)&set(ev.id) and not set(target.group)&set(ev.group)
def main():
    torch.set_num_threads(4);assert git("branch","--show-current")=="exp/hp-foundation-models"
    W4.mkdir(exist_ok=True);troot=W4/"teachers";troot.mkdir(exist_ok=True)
    d=dev()[COLS].reset_index(drop=True);assert len(d)==2382 and set(d.fold)=={1,2,3,4}
    p,m=load_prefix(2,d);c=W3/"prefix_base_blocks2_224_c4";assert sha(c/"prefix.npy")==m["prefix_sha256"]
    assert m["prefix_blocks"]==10 and m["views"]==[0,90,180,270] and m["precision"]=="float32"
    for fold in [4,1,2,3]:
        dest=troot/f"fold{fold}"
        if (dest/"transfer_files.json").exists():continue
        dest.mkdir(exist_ok=True)
        path=W3/"train"/f"HP-W3-011_b2_cls_fold{fold}_seed42"
        cfg=json.loads((path/"config.json").read_text()); ck=torch.load(path/"final.pt",map_location="cpu",weights_only=True)
        assert ck["config"]==cfg and ck["epoch"]==20 and cfg["experiment"]=="HP-W3-011" and cfg["seed"]==42 and cfg["blocks"]==2 and cfg["fold"]==fold
        assert cfg["model"]["checkpoint_sha256"]==WEIGHT_HASH["base"] and cfg["prefix_sha256"]==m["prefix_sha256"] and cfg["manifest_sha256"]==sha(MANIFEST) and cfg["split_sha256"]==sha(SPLIT)
        assert cfg["script_sha256"]==sha(ROOT/"src/hp_wave3_train.py")
        tr=d[d.fold.ne(fold)].reset_index(drop=True);va=d[d.fold.eq(fold)].reset_index(drop=True);leakage(tr,tr,va,cfg)
        # Negative tests: evaluation ID, group overlap, wrong train membership must all fail.
        for bad in (pd.concat([tr.iloc[:-1],va.iloc[:1]],ignore_index=True),tr.iloc[:-1]):
            try:leakage(tr,bad,va,cfg)
            except AssertionError:pass
            else:raise AssertionError("leakage test failed to reject target")
        bad=tr.copy();bad.loc[0,"group"]=va.group.iloc[0]
        try:leakage(bad,bad,va,cfg)
        except AssertionError:pass
        else:raise AssertionError("group overlap accepted")
        m0,base=backbone("base");net=AdaptedClassifier(m0,"cls",2).to(DEVICE);net.restore(ck["state"]);net.eval();reset();sync();start=time.perf_counter()
        ix=np.flatnonzero(d.fold.ne(fold).to_numpy());l=eval_logits(net,p,ix,32);sync();secs=time.perf_counter()-start
        assert l.shape==(len(tr),4,10) and l.dtype==np.float32 and np.isfinite(l).all()
        tr.to_csv(dest/"training_membership.csv",index=False);va.to_csv(dest/"evaluation_membership.csv",index=False)
        np.savez_compressed(dest/"teacher_logits.npz",ids=tr.id.to_numpy(dtype=str),labels=tr.label.to_numpy(),folds=tr.fold.to_numpy(),groups=tr.group.to_numpy(),logits=l,class_order=np.arange(10),rotation_degrees=np.array([0,90,180,270]))
        for T in [1,4]:
            q=softmax(l/np.float32(T)).mean(1);assert np.isfinite(q).all() and np.allclose(q.sum(1),1,atol=1e-6)
            frame=tr.copy();frame[PC]=q;frame.to_csv(dest/f"probabilities_T{T}.csv",index=False)
        names=["training_membership.csv","evaluation_membership.csv","teacher_logits.npz","probabilities_T1.csv","probabilities_T4.csv"]
        meta=dict(experiment="HP-W3-011",teacher_seed=42,teacher_epoch=20,evaluation_fold=fold,target_count=len(tr),evaluation_count=len(va),training_folds=sorted(set(tr.fold.tolist())),teacher_training_ids_sha256=ids_hash(tr),teacher_evaluation_ids_sha256=ids_hash(va),teacher_checkpoint_sha256=sha(path/"final.pt"),teacher_config_sha256=sha(path/"config.json"),pretrained_sha256=WEIGHT_HASH["base"],manifest_sha256=sha(MANIFEST),split_sha256=sha(SPLIT),cache_sha256=m["prefix_sha256"],prefix_boundary=10,class_order=list(range(10)),rotation_degrees=[0,90,180,270],preprocessing=m["preprocessing"],precision="float32",aggregation="mean(softmax(logits_view/T),axis=views)",temperatures=[1,4],leakage_validation=dict(train_and_eval_ids_disjoint=True,train_and_eval_groups_disjoint=True,targets_equal_teacher_training_membership=True,negative_tests_rejected=3),scope="ordinary offline KD; training targets are in-sample teacher predictions, not OOF; never use for teacher generalization estimate",source_sha256={n:sha(ROOT/"src"/n) for n in ["hp_wave4_teacher.py","hp_wave3_train.py","hp_wave3.py","hp_wave2.py","hp_foundation.py"]},seconds=secs,hardware=hardware(),files_sha256={n:sha(dest/n) for n in names})
        atomic_json(dest/"provenance.json",meta);names+=["provenance.json"];atomic_json(dest/"transfer_files.json",names)
        print("TEACHER READY",fold,len(tr),secs,meta["teacher_checkpoint_sha256"],flush=True)
        del net,m0,ck;torch.cuda.empty_cache()
    atomic_json(troot/"complete.json",dict(folds=[4,1,2,3],target_rows=sum(len(d[d.fold.ne(f)]) for f in range(1,5))))
if __name__=="__main__":main()
