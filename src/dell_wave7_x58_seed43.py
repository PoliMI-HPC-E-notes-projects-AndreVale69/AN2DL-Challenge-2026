"""One-shot collection and comparison of completed seed43, no polling or new inference."""
import json,subprocess,shlex,math
from pathlib import Path
import numpy as np,pandas as pd,torch
from dell_wave4_contract import ROOT,MAN,SPL,COLS,PC,clean,checked_probs,require,sha,write_json,template
from dell_wave7_release import O,MAIN,G,read,prepare,x58_member,verify_pins
from dell_wave7_analysis import compare
from dell_gate_complete import receive,X,X_ROOT
from dell_wave7_hp4_release import hp4_member,H
P='outputs/runs/x58/'
def collect():
    dest=O/'x58_seed43_bundle'
    if dest.exists():return dest
    names=[]
    for f in (1,2,3):
        a=P+f'wave3/runs/supervised_seed43_fold{f}/'
        names.extend(a+n for n in ('metadata.json','config.json','history.json','last.pt','ordinary.csv','training_membership.csv','evaluation_membership.csv'))
    r=P+'wave2/raw/shared_fold4_seed43/';b=P+'wave2/fixed/shared_fold4_seed43/'
    names.extend(r+n for n in ('config.json','last.pt','history.json','architecture_source.json'))
    names.extend(b+n for n in ('metadata.json','ordinary.csv'))
    names.extend(['src/x58/wave3/fit.py','src/x58/train.py','src/x58/models.py','src/x58/architectures/symmetry.py','src/x58/architectures/run_variant.py','src/x58/wave2/export_fixed.py','src/galaxy_features.py',P+'wave3/protocol.json'])
    code="import sys,json;from pathlib import Path;p=Path(sys.argv[1]);ns=json.loads(sys.argv[2]);print(json.dumps([n for n in ns if not (p/n).is_file()]))"
    cmd=shlex.join(['python3','-c',code,X_ROOT,json.dumps(names)])
    missing=json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=5',X,cmd],text=True,timeout=15))
    if missing:print('SEED43 OOF NOT READY',len(missing),'missing files; no polling');return None
    # Completion markers are written last; do not transfer if any are absent.
    receive(X,X_ROOT,names,dest);return dest
def audit(b):
    from dell_wave6_audit_complete import verify_bundle
    verify_bundle(b);d=clean().query('fold != 0').reset_index(drop=True);parts=[];r={}
    for f in (1,2,3,4):
        if f==4:
            raw=b/(P+'wave2/raw/shared_fold4_seed43');out=b/(P+'wave2/fixed/shared_fold4_seed43')
        else:raw=out=b/(P+f'wave3/runs/supervised_seed43_fold{f}')
        c=read(raw/'config.json');m=read(out/'metadata.json');tr=d[d.fold!=f].reset_index(drop=True);va=d[d.fold==f].reset_index(drop=True)
        require(c['seed']==43 and c['arch']=='multiview' and c['size']==128 and c['epochs']==80 and c['inner']==f and c['micro']==16 and c['effective_batch']==64 and c['precision']=='fp32','matched architecture')
        require(c['manifest_hashes']=={'outputs/splits/split_v1.csv':SPL,'outputs/manifests/data_manifest_v1.csv':MAN},'manifest')
        require(c['train_n']==len(tr) and c['inner_n']==len(va) and set(tr.group).isdisjoint(va.group),'fold partition')
        require(m['checkpoint_epoch']==80 and sha(raw/'last.pt')==m['checkpoint_sha256'] and m['parameters']==584170,'fixed checkpoint')
        ck=torch.load(raw/'last.pt',map_location='cpu',weights_only=True);require(ck['epoch']==80 and ck['config']==c,'native config')
        require(len(read(raw/'history.json'))==80,'history')
        if f!=4:
            require(c['objective']=='supervised' and c['qualification_only'] is False and c['checkpoint_selection']=='fixed epoch80' and c['inference_policy']=='ordinary' and m['optimizer_updates']==math.ceil(len(tr)/64)*80 and m['exposures']==len(tr)*80,'fixed CE protocol')
            for tag,expected in [('training',tr),('evaluation',va)]:
                p=raw/f'{tag}_membership.csv';require(sha(p)==c[f'{tag}_membership_sha256'] and pd.read_csv(p)[COLS].equals(expected[COLS]),'membership')
            require(sha(out/'ordinary.csv')==m['probabilities_sha256'],'probability hash')
            for s,h in c['source_hashes'].items():require(sha(b/s)==h,'source')
        else:
            require(sha(out/'ordinary.csv')==m['policies']['ordinary']['sha256'],'historical fold4 probability hash')
            for s,h in m['source_hashes'].items():require(sha(b/s)==h,'historical source')
        p=checked_probs(out/'ordinary.csv',va.id,va);a=va[COLS].copy();a[PC]=p;parts.append(a);r[str(f)]=dict(checkpoint_sha256=sha(raw/'last.pt'),probabilities_sha256=sha(out/'ordinary.csv'),config_sha256=sha(raw/'config.json'),n=len(va),historical_fold4=f==4)
    a=pd.concat(parts).set_index('id').loc[d.id].reset_index();require(a[COLS].equals(d[COLS]),'pooled membership')
    return d,a[PC].to_numpy(),r
def main():
    b=collect()
    if b is None:return
    d,p,r=audit(b);h=checked_probs(O/'hp4_development/hp4.csv',d.id,d);x=checked_probs(G/'x58.csv',d.id,d)
    ps={'reference':.5*h+.5*x,'seedmean':.5*h+.25*x+.25*p,'x58_seed42':x,'x58_seed43':p,'x58_seedmean':.5*x+.5*p}
    rows,detail,folds=compare(d,ps,'reference');a={v['name']:v for v in rows};promote=bool(a['seedmean']['delta']>=.003 and a['seedmean']['macro_f1']>=a['reference']['macro_f1'])
    out=O/'x58_seed43_analysis';require(not out.exists(),'refuse overwrite');out.mkdir()
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False);pd.DataFrame(folds).to_csv(out/'fold_metrics.csv',index=False);write_json(out/'details.json',detail);write_json(out/'provenance.json',dict(folds=r,transfer_manifest_sha256=sha(b/'transfer_manifest.json'),promote=promote,rule='pooled delta >=.003 and macro nondecrease',nominal=True,source_sha256=sha(Path(__file__))))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    if promote and (H/'completion_report.json').is_file() and (H/'receipt.json').is_file():
        t=template();members={'hp4':hp4_member(t.id),'x58_seed42':x58_member(t.id,42),'x58_seed43':x58_member(t.id,43)}
        ev={**a['seedmean'],'artifact_sha256':sha(out/'comparison.csv'),'scope':'exploratory development selection'}
        prepare('hp4_x58_seed42_seed43_50_25_25',{'hp4':.5,'x58_seed42':.25,'x58_seed43':.25},members,ev)
    print('SEED43 COMPLETE',promote,flush=True)
if __name__=='__main__':main()
