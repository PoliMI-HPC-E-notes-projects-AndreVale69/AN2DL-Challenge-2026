"""Immutable family linkage audit. No excluded supplied/corrected labels are loaded."""
from w10_analysis import *
import csv
from collections import Counter
FV=O/'family_views'; FP=j(FV/'configs/protocol.json')
def audit():
    prov=j(FV/'inputs/source_provenance.json');assert all(sha(FV/'inputs'/n)==h for n,h in prov['export_hashes'].items())
    a=strict();assert a.groupby('safety_guard').label.nunique().max()==1
    # Label column is intentionally not read for excluded observations.
    orig=pd.read_csv(ROOT/'outputs/manifests/data_manifest_v1.csv',usecols=['id','fold','grey','blank','overlay_decision']).set_index('id')
    veto=pd.read_csv(FV/'inputs/duplicate_veto_dev.csv',dtype={'guard_folds':str}).set_index('id')
    g=pd.read_csv(FV/'inputs/development_grey_pairs.csv')
    ov=pd.read_csv(FV/'inputs/overlay_dispositions_final.csv',dtype={'guard_folds':str})
    st=a.set_index('id');eligible=[]
    def match(s,d):
        if s not in st.index or d not in veto.index or d not in orig.index or d in st.index:return None
        x=st.loc[s];v=veto.loc[d];z=orig.loc[d]
        if int(x.fold)!=int(z.fold) or int(x.safety_guard)!=int(v.safety_guard) or str(v.guard_folds)!=str(x.fold):return None
        if int(x.fold) not in (1,2,3,4) or z.blank:return None
        return x,z
    for r in g.itertuples():
        q=match(r.clean_id,r.grey_id)
        if q is None:continue
        x,z=q
        if not (r.isolated and r.status=='eligible' and r.verification_status=='confirmed_duplicate' and int(r.guard)==int(x.safety_guard) and int(r.clean_fold)==int(r.grey_fold)==int(x.fold) and z.grey and z.overlay_decision=='clean'):continue
        eligible.append(dict(anchor=r.clean_id,view=r.grey_id,fold=int(x.fold),family=int(x.safety_guard),kind='grey',relationship=r.relationship_id,similarity=float(r.dog_band_similarity)))
    for r in ov.itertuples():
        q=match(r.matched_id,r.id)
        if q is None:continue
        x,z=q
        if not (r.isolated and not r.locked_relative and r.strict_match and r.kind=='detected_overlay' and int(r.guard)==int(x.safety_guard) and str(r.guard_folds)==str(x.fold) and int(r.fold)==int(x.fold) and not z.grey and z.overlay_decision=='corrupted'):continue
        eligible.append(dict(anchor=r.matched_id,view=r.id,fold=int(x.fold),family=int(x.safety_guard),kind='overlay',relationship='astra_masked_identity',similarity=float(r.band_r)))
    q=pd.DataFrame(eligible).sort_values(['kind','family','anchor','view']);assert q.view.is_unique
    # Prefer a clean anchor with a verified grayscale relationship; all arms share it.
    anchors=[]
    for family,v in a.groupby('safety_guard'):
        gray=q[(q.family==family)&(q.kind=='grey')]
        choice=sorted(gray.anchor.unique())[0] if len(gray) else sorted(v.id)[0]
        r=v[v.id.eq(choice)].iloc[0];anchors.append(dict(id=choice,label=int(r.label),fold=int(r.fold),safety_guard=int(family)))
    anchors=pd.DataFrame(anchors).sort_values('safety_guard').reset_index(drop=True)
    assert len(anchors)==2097 and anchors.safety_guard.is_unique
    # Require direct link to selected anchor; discard alternative-anchor views instead of propagating inferred labels.
    kept=q.merge(anchors[['id','safety_guard']],left_on=['anchor','family'],right_on=['id','safety_guard']).drop(columns=['id','safety_guard'])
    q.to_csv(FV/'qualification/eligible_linkage.csv',index=False);kept.to_csv(FV/'qualification/views.csv',index=False);anchors.to_csv(FV/'qualification/anchors.csv',index=False)
    fold_stats=[]
    for f in FOLDS:
        tr=anchors[anchors.fold.ne(f)];va=a[a.fold.eq(f)];v=kept[kept.fold.ne(f)]
        assert not set(tr.safety_guard)&set(va.safety_guard) and set(v.family)<=set(tr.safety_guard) and not set(v.view)&set(va.id)
        fold_stats.append(dict(fold=f,train_families=len(tr),evaluation_rows=len(va),grey_views=int(v.kind.eq('grey').sum()),grey_families=int(v[v.kind.eq('grey')].family.nunique()),overlay_views=int(v.kind.eq('overlay').sum())))
    # Pre-existing common-error cohort, strictly evaluation diagnostic.
    a=rows(FOLDS);r=refs();p=meanp(load('D',42),load('D',44))['identity'];y=a.label.to_numpy()
    h=r['HP6']['identity'];d=r['D2']['identity'];e=a[C].copy()
    e['hp6_wrong']=h.argmax(1)!=y;e['d2_wrong']=d.argmax(1)!=y;e['D_wrong']=p.argmax(1)!=y
    e['shared_wrong']=e.hp6_wrong&e.d2_wrong&e.D_wrong
    e.to_csv(FV/'qualification/shared_errors.csv',index=False)
    out=dict(status='PASS',strict_sha256=sha(W4/'strict_manifest.csv'),protocol_sha256=sha(FV/'configs/protocol.json'),anchors=len(anchors),eligible_by_kind=q.groupby('kind').size().to_dict(),retained_by_kind=kept.groupby('kind').size().to_dict(),retained_families=kept.groupby('kind').family.nunique().to_dict(),folds=fold_stats,shared_error_rows=int(e.shared_wrong.sum()),new_independent_galaxies=0,no_excluded_label_access=True,source_provenance=prov,artifact_hashes={n:sha(FV/'qualification'/n) for n in ('eligible_linkage.csv','views.csv','anchors.csv','shared_errors.csv')})
    write(FV/'qualification/audit.json',out);print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':audit()
