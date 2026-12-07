"""Wave11 development-only provenance, data review, nested difficulty and teacher targets."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import json,sys,time,hashlib,shutil,ast
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image,ImageDraw
from sklearn.linear_model import LogisticRegression
from hp_foundation import ROOT,OUT,MANIFEST,sha,git
from hp_wave5_audit import W5,STRICT,ASTRA,load_strict,cache_info
from hp_wave6_audit import checked
from hp_wave9_spatial import external as ext,raw,transform
from hp_wave10_spatial import prior_prob
from hp_wave2 import DEVICE,hardware,reset,sync,atomic_json
from hp_wave3 import COLS,PC,score
from hp_wave6_analysis import rescue
R=OUT/'wave11_data_centric_20261128';E=R/'external';W8=OUT/'wave8_new_foundation_recurrence_20261127';W9=OUT/'wave9_hp6_spatial_specialisation_20261128';W10=OUT/'wave10_dinov2_spatial_morphology_20261128';TE=R/'teachers';TE.mkdir(exist_ok=True)
def j(p):return json.loads(Path(p).read_text())
def dump(p,v):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);atomic_json(p,v)
def all_d2(d,c='identity'):
    p=E/'dell/oof'/('D2__1234.csv' if c=='identity' else f'D2__{c}__1234.csv');a=checked(p,load_strict());return a[pd.Index(load_strict().id).get_indexer(d.id)]
def model_oof(d,name):
    if name=='hp6':return prior_prob(d,'identity')
    if name=='resgc4':return ext(d,'identity','resgc4_N2')
    if name=='d2':return all_d2(d)
    if name=='dino3':
        a=[]
        for f in sorted(d.fold.unique()):
            v=d[d.fold.eq(f)].reset_index(drop=True);q=v[COLS].copy();q[PC]=checked(W8/'probes/dinov3_vitsp16_cls_mean_logreg'/f'fold{f}'/'probabilities.csv',v);a.append(q)
        return pd.concat(a).set_index('id').loc[d.id,PC].to_numpy()
    raise ValueError(name)
def sheet(rows,name):
    # No class, model output, confidence or supplied label on image panels.
    p=R/'review';p.mkdir(exist_ok=True)
    for page in range(0,len(rows),20):
        rr=rows.iloc[page:page+20];c=Image.new('RGB',(5*192,4*218),(24,24,24));draw=ImageDraw.Draw(c)
        for i,(_,r) in enumerate(rr.iterrows()):
            assert int(r.fold)!=0
            with Image.open(ROOT/'data/train'/f'{r.id}.png') as im:c.paste(im.convert('RGB').resize((180,180)),(i%5*192+6,i//5*218+6))
            draw.text((i%5*192+8,i//5*218+191),f'{r.id}',fill='white')
        c.save(p/f'{name}_{page//20+1:02d}.jpg',quality=93)
    rr=rows[['id','fold']].copy();rr['human_disposition']='pending';rr['independently_reviewed_label']='';rr['reviewer']='';rr['notes']='';rr.to_csv(p/f'{name}_blank_review.csv',index=False)
def audit():
    d=load_strict();assert sha(STRICT)=='2bca20c60ad9c00664dba534eef76db2a4842f93cbf7584c2b4cc20651f809e8'
    assert j(W10/'status.json')['stage']=='complete'
    for n,h in j(E/'receipt.json').items():assert sha(E/n)==h,n
    rules=j(E/'dell/provenance/kaggle_rules.json');assert 'All external data sources are strictly prohibited' in str(rules)
    m=pd.read_csv(MANIFEST);l=pd.read_csv(OUT/'independent_submission_v3_hp6/membership_ledger.csv');assert len(m)==len(l)==4328 and m.id.is_unique and l.id.is_unique
    v=m[['id','label','fold','grey','blank','ncc','overlay_decision']].merge(l[['id','included','reason','acquisition_family','guard']],on='id',validate='one_to_one');assert v.included.sum()==2979
    assert set(d.id)<=set(v[v.included].id)
    v['strict_eligible']=v.id.isin(d.id);v['eligibility']='excluded_pending_or_embargoed';v.loc[v.strict_eligible,'eligibility']='strict_reference'
    # Archive-level metadata inventory only. No locked-fold pixels or labels used for any fit.
    v.to_csv(R/'archive_eligibility.csv',index=False);pd.crosstab(v.reason,v.label).to_csv(R/'excluded_by_class.csv')
    dev=v[v.fold.ne(0)].copy();pd.crosstab(dev.reason,dev.label).to_csv(R/'development_exclusions_by_class.csv')
    b=pd.read_csv(ASTRA/'manifests/borderline_dispositions_dev.csv');r=pd.read_csv(ASTRA/'manifests/review_packet.csv')
    q=b[b.review_now & b.fold.ne(0) & ~b.family_has_clean].copy();assert not q.guard_folds.astype(str).str.contains(r'(^|,)0(,|$)',regex=True).any()
    q=q.merge(v[['id','label','reason','ncc']],on='id',validate='one_to_one');q['approved']=False;q.to_csv(R/'review_candidates.csv',index=False)
    # Previously approved strict examples can be reviewed, but labels never changed by this script.
    h=pd.read_csv(ASTRA/'manifests/hard_clean_review.csv');h=h[h.id.isin(d.id)].copy()
    sheet(q,'borderline');sheet(h,'hard_clean')
    p={name:model_oof(d,name) for name in ['hp6','resgc4','d2','dino3']};y=d.label.to_numpy();correct=np.stack([a.argmax(1)==y for a in p.values()],1);z=d[COLS].copy();z['correct_models']=correct.sum(1)
    z['category']=np.select([z.correct_models.eq(4),z.correct_models.eq(0),z.correct_models.eq(1)],['all_correct','all_wrong','one_correct'],default='partial_agreement')
    for n,a in p.items():z[n+'_prediction']=a.argmax(1);z[n+'_confidence']=a.max(1);z[n+'_true_p']=a[np.arange(len(y)),y]
    z['hp6_confident_wrong']=~correct[:,0] & (p['hp6'].max(1)>.9);z.to_csv(R/'oof_disagreements_diagnostic_only.csv',index=False)
    pd.crosstab(z.label,z.category).to_csv(R/'disagreement_by_class.csv');sel=z[z.hp6_confident_wrong | z.category.eq('all_wrong')].sort_values('id').groupby('label',group_keys=False).head(6);sheet(sel,'oof_diagnostic')
    refs={}
    for f in (1,2,3,4):
        t=d[d.fold.ne(f)].reset_index(drop=True);va=d[d.fold.eq(f)].reset_index(drop=True);p0=W5/'train/six_block'/f'fold{f}';c=j(p0/'config.json');m0=j(p0/'metrics.json');assert c['spec']['blocks']==6 and c['seed']==42 and c['epochs']==20 and c['strict_manifest_sha256']==sha(STRICT)
        assert pd.read_csv(p0/'training_membership.csv').equals(t) and pd.read_csv(p0/'evaluation_membership.csv').equals(va) and sha(p0/'final.pt')==m0['checkpoint_sha256']
        td=E/'resgc4/runs'/f'resgc4_N2_seed43_fold{f}'
        for n,a in [('training_membership.csv',t),('evaluation_membership.csv',va)]:
            b0=pd.read_csv(td/n);b1=b0.set_index('id').loc[a.id].reset_index();assert len(b0)==len(a) and b1[['id','label','fold']].equals(a[['id','label','fold']]) and b1.safety_guard.equals(a.group)
        cfg=j(td/'config.json');assert cfg['fold']==f and cfg['norm']=='N2' and cfg['arch']=='resgc4' and cfg['reference_recipe']['class_order']==list(range(10))
        assert sha(E/'resgc4/src/gcnn.py')==cfg['source_hashes']['gcnn.py'];assert sha(E/'dell/provenance/x58_sources/symmetry.py')==cfg['source_hashes']['symmetry.py'];assert sha(E/'dell/provenance/x58_sources/galaxy_features.py')==cfg['source_hashes']['galaxy_features.py']
        refs[str(f)]={'hp6_checkpoint':sha(p0/'final.pt'),'teacher_checkpoint':sha(td/'last.pt'),'teacher_training_membership':sha(td/'training_membership.csv'),'teacher_validation_membership':sha(td/'evaluation_membership.csv')}
        t.to_csv(R/f'A0_fold{f}.csv',index=False)
    base=prior_prob(d,'identity');x=ext(d,'identity','resgc4_N2');d2=all_d2(d);r3=.5*base+.25*x+.25*d2
    reports=[W5/'research_report.md',ASTRA/'research_report.md',OUT/'wave6_robust_foundation_20261127/REPORT.md',OUT/'wave7_seed_diversity_20261127/REPORT.md',W8/'REPORT.md',W9/'REPORT.md',W10/'REPORT.md',ROOT/'src/HP6_TRAINING_DIAGNOSTICS.md']
    a=dict(strict_sha256=sha(STRICT),n=len(d),groups=int(d.group.nunique()),archive_n=len(v),approved_final_metadata=int(v.included.sum()),new_approved=0,review_candidates=len(q),hard_review=len(h),review_diagnostic=len(sel),dispositions=v.reason.value_counts().to_dict(),disagreement_counts=z.category.value_counts().to_dict(),high_confidence_hp6_errors=int(z.hp6_confident_wrong.sum()),references=refs,reference_scores={'hp6':score(d,base)['weighted_f1'],'equal_resgc4':score(d,.5*(base+x))['weighted_f1'],'triple':score(d,r3)['weighted_f1']},prior_reports={str(p):sha(p) for p in reports},external_receipt_sha256=sha(E/'receipt.json'),rules_sha256=sha(E/'dell/provenance/kaggle_rules.json'),source_revision=git('rev-parse','HEAD'),disk_free=shutil.disk_usage(R).free)
    dump(R/'audit.json',a)
    (R/'DATA_RECOVERY.md').write_text('# Data recovery\n\n'+json.dumps({k:a[k] for k in ['archive_n','approved_final_metadata','new_approved','review_candidates','dispositions']},indent=2)+'\n\nNo additional independently approved labels. Astra verified almost all grey and overlay files are copies of known families; unresolved conflicts and borderline images are not recovered. A1/A2/A3 not executed. Strict A0 manifests only. Locked fold 0 counted only in archival inventory; no pixels reopened. Review sheets hide supplied labels and predictions.\n')
    (R/'LABEL_AMBIGUITY.md').write_text('# Label ambiguity\n\n'+json.dumps({k:a[k] for k in ['disagreement_counts','high_confidence_hp6_errors','hard_review','review_diagnostic']},indent=2)+'\n\nOOF model disagreement is diagnostic, not a label verdict or training difficulty score. No automatic relabeling. Human review sheets and blank response CSVs retained. Nested generic probe predictions will be used for actual training difficulty.\n')
    print('AUDIT PASS',a['disagreement_counts'],a['reference_scores'],flush=True)
def nested(f):
    """True inner group OOF using general-purpose frozen DINOv2 and DINOv3 embeddings.
    For outer f, fit on the other two authorized folds, score remaining inner fold.
    No adapted pooled OOF probabilities are reused for student training.
    """
    d=load_strict();t=d[d.fold.ne(f)].reset_index(drop=True);out=TE/f'fold{f}';out.mkdir(exist_ok=True)
    if (out/'nested.json').exists():
        a=j(out/'nested.json');assert sha(out/'nested.csv')==a['sha256'];return
    allp=[];provenance=[]
    for name in ['dinov2_vitb14','dinov3_vitsp16']:
        path=W8/'features'/name;meta=j(path/'metadata.json');assert meta['strict_sha256']==sha(STRICT) and sha(path/'globals.npy')==meta['globals_sha256'] and sha(path/'ids.csv')==meta['ids_sha256'];assert pd.read_csv(path/'ids.csv').equals(d[COLS])
        x=np.load(path/'globals.npy',mmap_mode='r');x=np.asarray(x[:,:, [2,5],:]).reshape(len(d),4,-1).mean(1);x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8);p=np.zeros((len(t),10),np.float64)
        for i in sorted(t.fold.unique()):
            tr=d[d.fold.ne(f)&d.fold.ne(i)];va=t[t.fold.eq(i)];assert set(tr.group).isdisjoint(va.group) and set(tr.group).isdisjoint(d[d.fold.eq(f)].group)
            ix=pd.Index(d.id).get_indexer(tr.id);iv=pd.Index(d.id).get_indexer(va.id);clf=LogisticRegression(C=10,max_iter=500,random_state=42);clf.fit(x[ix],tr.label);assert list(clf.classes_)==list(range(10));p[t.fold.eq(i)]=clf.predict_proba(x[iv]);tr[COLS].to_csv(out/f'{name}_inner{i}_train.csv',index=False);va[COLS].to_csv(out/f'{name}_inner{i}_eval.csv',index=False)
            provenance.append(dict(model=name,outer=f,inner=int(i),train_sha=sha(out/f'{name}_inner{i}_train.csv'),eval_sha=sha(out/f'{name}_inner{i}_eval.csv'),feature_sha=meta['globals_sha256'],n_iter=int(clf.n_iter_.max())))
        allp.append(p)
    a,b=allp;q=t[COLS].copy();q[PC]=.5*(a+b);y=t.label.to_numpy();q['difficulty']=1-(a[np.arange(len(y)),y]+b[np.arange(len(y)),y])*.5;q['disagree']=a.argmax(1)!=b.argmax(1)
    for n,z in [('dino2',a),('dino3',b)]:
        for k in range(10):q[f'{n}_p{k}']=z[:,k]
    q.to_csv(out/'nested.csv',index=False);dump(out/'nested.json',dict(sha256=sha(out/'nested.csv'),provenance=provenance,scope='true inner OOF, only outer train, frozen generic representations',n=len(t)));print('NESTED',f,len(t),flush=True)
def teacher_net(f):
    p=E/'resgc4/runs'/f'resgc4_N2_seed43_fold{f}';cfg=j(p/'config.json')
    sys.path.insert(0,str(E/'dell/provenance/x58_sources'));sys.path.insert(0,str(E/'resgc4/src'))
    from gcnn import make
    # Checkpoint is authenticated and hash verified. Narrow allowlist, no arbitrary pickle execution.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):ck=torch.load(p/'last.pt',map_location='cpu',weights_only=True)
    assert ck['epoch']==80;m=make(cfg['arch']);m.load_state_dict(ck['model'],strict=True);return m.to(DEVICE).eval(),p
def normalize_n2(r):
    # Reuse exact source functions from authenticated archived X58 w8_common.py
    # without importing its worktree paths or executing its module side effects.
    import importlib.util
    q=E/'dell/provenance/x58_sources/galaxy_features.py';s=importlib.util.spec_from_file_location('x58_galaxy_features',q);gf=importlib.util.module_from_spec(s);s.loader.exec_module(gf)
    mod=ast.parse((E/'resgc4/src/w8_common.py').read_text());names={'finish','sky_sigma0','sigma_lf','denominators','normalise'};ns=dict(np=np,gf=gf)
    exec(compile(ast.Module(body=[n for n in mod.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),'archived_n2','exec'),ns)
    return ns['normalise']
def teacher(f,guard,cool):
    d=load_strict();out=TE/f'fold{f}';out.mkdir(exist_ok=True);nested(f)
    if (out/'resgc4.json').exists():
        a=j(out/'resgc4.json');assert sha(out/'resgc4_train.csv')==a['sha256'];return
    m,p=teacher_net(f);norm=normalize_n2(None);va=d[d.fold.eq(f)].reset_index(drop=True);tr=d[d.fold.ne(f)].reset_index(drop=True);t=time.perf_counter();reset();ll=[]
    with torch.inference_mode():
        for k in range(0,len(d),16):
            if k%160==0:cool()
            a=torch.from_numpy(np.stack([norm(raw(i),'N2') for i in d.id.iloc[k:k+16]])).to(DEVICE);ll.append(m(a).cpu().numpy())
    sync();logits=np.concatenate(ll);pr=torch.from_numpy(logits).softmax(1).numpy();v=pr[d.fold.eq(f)];ref=checked(p/'ordinary.csv',va);err=float(abs(v-ref).max());assert np.allclose(v,ref,atol=1e-4,rtol=1e-4) and np.array_equal(v.argmax(1),ref.argmax(1)),err
    q=tr[COLS].copy();q[PC]=pr[d.fold.ne(f)];q.to_csv(out/'resgc4_train.csv',index=False);np.savez_compressed(out/'resgc4_train_logits.npz',ids=tr.id.to_numpy(dtype=str),logits=logits[d.fold.ne(f)])
    dump(out/'resgc4.json',dict(sha256=sha(out/'resgc4_train.csv'),logit_sha256=sha(out/'resgc4_train_logits.npz'),checkpoint_sha256=sha(p/'last.pt'),outer_train_membership_sha256=sha(p/'training_membership.csv'),outer_eval_membership_sha256=sha(p/'evaluation_membership.csv'),validation_replay_max_abs=err,seconds=time.perf_counter()-t,hardware=hardware(),scope='outer-fold-safe in-sample teacher on student training rows; not inner OOF. Nested generic teachers separately generated.'))
    print('TEACHER',f,err,flush=True)
