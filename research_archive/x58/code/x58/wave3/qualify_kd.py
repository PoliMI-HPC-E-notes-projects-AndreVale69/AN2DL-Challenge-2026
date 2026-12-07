"""No full KD training until fold-safe provenance, objective and realistic GPU qualification pass."""
import fit as f
from fit import *
import tempfile,shutil,hashlib

def bundle(fold):
 tr,va=train.selection(fold);p,m=teacher(fold,tr,va);d=O/'inputs'/f'teacher_fold{fold}';audit=json.loads((d/'dell_identity_audit.json').read_text());c=json.loads((d/'teacher_config.json').read_text());assert sha(d/'teacher_config.json')==m['teacher_config_sha256']==audit['teacher_config_sha256'];assert c['model']['checkpoint_sha256']==m['pretrained_sha256'] and c['fold']==fold and c['blocks']==2 and c['seed']==42 and c['epochs']==m['teacher_epoch']==20;assert c['train_ids_sha256']==m['teacher_training_ids_sha256'] and c['validation_ids_sha256']==m['teacher_evaluation_ids_sha256'];
 for name,key in [('training_membership.csv','teacher_training_ids_sha256'),('evaluation_membership.csv','teacher_evaluation_ids_sha256')]:
  z=pd.read_csv(d/name);assert hashlib.sha256('\n'.join(z.id).encode()).hexdigest()==m[key]
 with np.load(d/'teacher_logits.npz',allow_pickle=False) as z:
  assert np.array_equal(z['class_order'],np.arange(10)) and np.array_equal(z['rotation_degrees'],[0,90,180,270]);idx=pd.Index(z['ids'].astype(str)).get_indexer(tr.id);assert (idx>=0).all() and np.array_equal(z['labels'][idx],tr.label) and np.array_equal(z['folds'][idx],tr.fold) and np.array_equal(z['groups'][idx],tr.group)
 assert sha(d/'evaluation_probabilities.csv')==audit['evaluation_probabilities_sha256'];align(pd.read_csv(d/'evaluation_probabilities.csv'),va);return tr,va,p,m

def test():
 torch.manual_seed(42);z=torch.randn(4,10,requires_grad=True);y=torch.tensor([0,1,2,3]);q=torch.softmax(z.detach()/4,1).requires_grad_();loss,ce,kl=objective(z,y,q);assert abs(kl.item())<1e-6;loss.backward();assert q.grad is None and torch.isfinite(z.grad).all();z2=torch.randn(4,10,requires_grad=True);q2=torch.softmax(torch.randn(4,10),1).requires_grad_();l,c,k=objective(z2,y,q2);manual=(q2.detach()*(q2.detach().log()-torch.log_softmax(z2/4,1))).sum(1).mean();assert torch.allclose(k,manual,atol=1e-6) and torch.allclose(l,.3*c+.7*16*manual,atol=1e-6);l.backward();assert q2.grad is None and torch.isfinite(z2.grad).all()
 # Verify full effective-batch gradient matches weighted microbatch reduction for fixed logits.
 zz=torch.randn(7,10,requires_grad=True);yy=torch.arange(7);qq=torch.softmax(torch.randn(7,10),1);objective(zz,yy,qq)[0].backward();g=zz.grad.clone();zz.grad=None
 for a,b in [(0,4),(4,7)]: (objective(zz[a:b],yy[a:b],qq[a:b])[0]*(b-a)/7).backward()
 assert torch.allclose(zz.grad,g,atol=1e-7)
 tr,va,p,m=bundle(4);src=O/'inputs/teacher_fold4';results={}
 # Corrupt scratch copies with recomputed hashes: reject semantics, not merely checksum mismatch.
 for kind in ('missing_id','class_order','eval_leakage'):
  with tempfile.TemporaryDirectory(dir=O) as td:
   base=Path(td);d=base/'inputs/teacher_fold4';shutil.copytree(src,d);meta=json.loads((d/'provenance.json').read_text());mf=json.loads((d/'transfer_manifest.json').read_text())
   if kind=='missing_id':
    name='probabilities_T4.csv';a=pd.read_csv(d/name).iloc[:-1];a.to_csv(d/name,index=False);meta['files_sha256'][name]=sha(d/name);mf[name]=sha(d/name)
   elif kind=='class_order':meta['class_order']=[1,0,*range(2,10)]
   else:
    name='training_membership.csv';a=pd.read_csv(d/name);a.iloc[0]=va[COL].iloc[0];a.to_csv(d/name,index=False);meta['files_sha256'][name]=sha(d/name);mf[name]=sha(d/name)
   train.dump(d/'provenance.json',meta);mf['provenance.json']=sha(d/'provenance.json');train.dump(d/'transfer_manifest.json',mf);old=f.O;f.O=base
   try:
    try:f.teacher(4,tr,va)
    except (AssertionError,ValueError,KeyError):results[kind]='rejected'
    else:raise RuntimeError('negative test accepted '+kind)
   finally:f.O=old
 train.dump(O/'qualification_static.json',dict(status='PASS',kl_matching=float(kl.item()),kl_direction='teacher || student',microbatch_gradient_match=True,teacher_gradient_detached=True,negative_tests=results,teacher_checkpoint_sha256=m['teacher_checkpoint_sha256'],pretrained_sha256=m['pretrained_sha256'],teacher_targets=len(tr),evaluation_rows=len(va)));print('KD STATIC QUALIFICATION PASS',flush=True)

def finish():
 b=O/'runs/supervised_seed42_fold4_qualification';k=O/'runs/kd_seed42_fold4_qualification';bm=json.loads((b/'metadata.json').read_text());km=json.loads((k/'metadata.json').read_text());assert bm['checkpoint_epoch']==km['checkpoint_epoch']==1 and bm['qualification_only'] and km['qualification_only'] and bm['optimizer_updates']==km['optimizer_updates']==28 and bm['exposures']==km['exposures']==1779;old=json.loads((ROOT/'outputs/runs/x58/X58-010_shared_c4_128_seed42/history.json').read_text())[0];row=json.loads((b/'history.json').read_text())[0];assert abs(row['lr']-old['lr'])<1e-12;torch.manual_seed(42);initial=train.cpu_state(make('multiview'));
 for path in (b,k):
  ck=torch.load(path/'last.pt',map_location='cpu',weights_only=True);assert all(torch.isfinite(v).all() for v in ck['model'].values());assert any(not torch.equal(v,initial[n]) for n,v in ck['model'].items() if v.is_floating_point())
 d=abs(row['train_loss']-old['train_loss']);report=dict(status='PASS',static=json.loads((O/'qualification_static.json').read_text()),supervised_epoch1=bm,kd_epoch1=km,original_epoch1_loss=old['train_loss'],matched_epoch1_loss=row['train_loss'],loss_abs_delta=d,baseline_decision='rerun matched supervised full 80 epochs; no reuse of fold4 baseline for primary KD comparison',loss_normalization='CE mean examples with smoothing 0.1; KL batchmean sum over classes/mean examples; weight microbatch by example fraction; alpha=0.7 T=4 T²=16');train.dump(O/'qualification.json',report);print('KD GPU QUALIFICATION PASS',flush=True)
if __name__=='__main__':
 if sys.argv[1]=='static':test()
 elif sys.argv[1]=='gpu':finish()
 elif sys.argv[1]=='bundle':bundle(int(sys.argv[2]));print('TEACHER BUNDLE PASS',sys.argv[2])
