"""Audit Opus duplicate evidence using immutable v1 metadata. No image pixels read.
The dataset-wide proposal is checked, never adopted. Fold-0 relationships are counted
but are not emitted as eligible development pairs. Source labels remain hypotheses for greys.
"""
from pathlib import Path
import hashlib,json,collections
import pandas as pd,numpy as np
from dell_wave4_contract import ROOT,MAN,SPL,sha,require,clean,write_json
O=ROOT/'outputs/runs/dell/wave5'
R=ROOT.parent/'AN2DL-Challenge-2026/tmp/claude-independent-review'
def main():
    require(not (O/'pairs_v1.csv').exists(),'refuse overwriting pair manifest')
    m=pd.read_csv(ROOT/'outputs/manifests/data_manifest_v1.csv').set_index('id')
    cleanids=set(clean().id);require(sha(ROOT/'outputs/splits/split_v1.csv')==SPL,'split')
    files=[R/x for x in ['DUPLICATE_DETECTION_REVIEW.md','STATISTICAL_CLARIFICATION.md','DATASET_V2_PROPOSAL.md','REPRODUCIBILITY_INVENTORY.md','ACADEMIC_CHECKLIST.md','proposed_duplicate_pairs_v2.csv','dataset_v2_proposal/grey_pairs_v2.csv','dataset_v2_proposal/v1_direct_edges_classified.csv','dataset_v2_proposal/multi_clean_groups_reconciliation.csv','dataset_v2_proposal/proposed_groups_and_folds_v2.csv','dataset_v2_proposal/summary.json','equivalence/golden/MANIFEST.json','reproducibility/reproducibility_inventory.csv','reproducibility/reproducibility_environment.json']]
    hashes={str(p.relative_to(R)):sha(p) for p in files};summary=json.loads(files[10].read_text())
    for f,h in summary['sha256'].items():require(sha(R/'dataset_v2_proposal'/f)==h,'review hash '+f)
    edges=pd.read_csv(files[5]);g=pd.read_csv(files[6]);direct=pd.read_csv(files[7]);c=pd.read_csv(files[8]);v=pd.read_csv(files[9])
    require(direct.cls.value_counts().to_dict()=={'confirmed_duplicate':1249,'overlay_template_false_positive':208,'weak_clean_clean_false_positive':13},'original direct edge counts')
    new=edges[(edges.status=='confirmed_duplicate')&(edges.pair_type=='clean-grey')&edges.new_vs_v1]
    require(len(new)==80 and int((new.fold_a!=new.fold_b).sum())==62,'new edges')
    require(g.grey_id.is_unique and set(g.grey_id)==set(m[m.grey].index) and len(g)==996,'all greys')
    require(g.n_nongrey_partners.gt(0).all() and g.n_clean_partners.gt(0).sum()==993 and g.cross_fold.sum()==62,'source counts')
    require(set(v.id)==set(m.index) and v.set_index('id').loc[m.index,'fold'].equals(m.fold),'v2 proposal original folds')
    require(sum(v.conservative_clean & (v.fold!=v.fold_v2_dataset_wide))==0,'clean moves')
    conflicts=c[c.genuine_duplicate & c.label_conflict];conflict_groups=set(conflicts.group_v1)
    require(conflict_groups=={125,279,875},'conflict groups')
    # Confirm every reported clean-grey source edge against the original metadata.
    lookup=collections.defaultdict(list)
    for e in edges[(edges.status=='confirmed_duplicate')&(edges.pair_type=='clean-grey')].itertuples():
        a,b=e.a,e.b;ma,mb=m.loc[a],m.loc[b]
        require(bool(ma.grey)!=bool(mb.grey) and (int(ma.fold),int(mb.fold),int(ma.label),int(mb.label))==(e.fold_a,e.fold_b,e.label_a,e.label_b),'edge metadata')
        gid,cid=(a,b) if ma.grey else (b,a)
        lookup[gid].append((cid,e))
    old=pd.read_csv(ROOT/'outputs/runs/dell/wave2/grey_pair_audit_v2/grey_corrections_v2.csv')
    old=old[old.accepted];require(len(old)==721 and g.in_721_accepted.sum()==721 and g.loc[g.in_721_accepted,'agrees_with_721'].all(),'review 721 count')
    for a in old.itertuples():
        require(any(cid==a.clean_id for cid,_ in lookup[a.grey_id]) and m.loc[a.clean_id,'label']==a.proposed_label,'old correction mismatch')
    eligible=[];audit=[];counts=collections.Counter()
    for x in g.itertuples():
        grey=m.loc[x.grey_id];links=lookup[x.grey_id];clean_links=[(cid,e) for cid,e in links if cid in cleanids]
        require(len(links)==x.n_nongrey_partners and len(clean_links)==x.n_clean_partners,'edge partner counts')
        require(int(grey.fold)==x.grey_fold and int(grey.label)==x.grey_label,'grey metadata')
        reasons=[]
        if grey.fold==0 or any(m.loc[cid,'fold']==0 for cid,_ in links):reasons.append('fold0_locked')
        if any(m.loc[cid,'fold']!=grey.fold for cid,_ in links):reasons.append('cross_fold')
        if not clean_links:reasons.append('no_genuinely_clean_source')
        if len(links)!=1 or len(clean_links)!=1:reasons.append('ambiguous_or_missing_clean_source')
        if grey.overlay_decision!='clean' or grey.blank:reasons.append('grey_uncertain_overlay_or_blank')
        if any(m.loc[cid,'group'] in conflict_groups for cid,_ in links) or grey.group in conflict_groups:reasons.append('conflicting_clean_group')
        if len(clean_links)==1:
            cid,e=clean_links[0];source=m.loc[cid]
            if {int(source.label),int(grey.label)} not in ({2,3},{5,6}):reasons.append('nonstandard_label_relation')
        reason=';'.join(reasons) if reasons else 'eligible_confirmed_unique_same_fold'
        counts.update(reasons if reasons else ['eligible'])
        # Strict development artifact: audit excludes fold0-related identity rows;
        # only aggregate counts include these quarantined links.
        if 'fold0_locked' in reasons:continue
        for cid,e in links:
            source=m.loc[cid]
            rid=hashlib.sha256(f"{min(cid,x.grey_id)}|{max(cid,x.grey_id)}|{hashes['proposed_duplicate_pairs_v2.csv']}".encode()).hexdigest()
            row=dict(clean_id=cid,grey_id=x.grey_id,fold=int(grey.fold),group=int(source.group),clean_fold=int(source.fold),grey_fold=int(grey.fold),clean_group=int(source.group),grey_group=int(grey.group),source_label=int(source.label),supplied_grey_label=int(grey.label),corrected_label=int(source.label),relationship_id=rid,geometry_similarity=float(e.s1_asinh32_d4),photometric_similarity=float(e.affine_r2),dog_band_similarity=float(e.s2_dog_band),best_d4=int(e.best_d4),status='eligible' if not reasons else 'excluded',verification_status=e.status,reason=reason,new_vs_v1=bool(e.new_vs_v1),previously_accepted=bool(x.in_721_accepted))
            audit.append(row)
            if not reasons:eligible.append(row)
    p=pd.DataFrame(eligible).sort_values(['fold','clean_id','grey_id']).reset_index(drop=True)
    require(p.grey_id.is_unique and p.relationship_id.is_unique and p.fold.isin([1,2,3,4]).all() and (p.clean_fold==p.grey_fold).all(),'eligibility')
    require(set(p.clean_id)<=cleanids and not set(p.group)&conflict_groups,'clean source guard')
    p.to_csv(O/'pairs_v1.csv',index=False);pd.DataFrame(audit).to_csv(O/'pair_audit_v1.csv',index=False)
    folds={str(f):dict(evaluation_pairs=int((p.fold==f).sum()),training_pairs=int((p.fold!=f).sum()),evaluation_source_groups=int(p[p.fold==f].group.nunique()),training_source_groups=int(p[p.fold!=f].group.nunique())) for f in (1,2,3,4)}
    result=dict(verified_counts=dict(original_edges=1470,confirmed_direct=1249,overlay_false=208,weak_false=13,new_links=80,new_cross_fold=62,greys=996,clean_source_greys=993,uncertain_source_greys=3,old_corrections_agree=721,conflicting_clean_groups=sorted(conflict_groups),clean_fold_changes=0),eligible_pairs=len(p),eligible_new=int(p.new_vs_v1.sum()),eligible_previous=int(p.previously_accepted.sum()),eligible_sources=int(p.clean_id.nunique()),eligible_groups=int(p.group.nunique()),eligible_different_original_groups=int((p.clean_group!=p.grey_group).sum()),reasons_nonexclusive=dict(counts),fold_counts=folds,source_hashes=hashes,pairs_sha256=sha(O/'pairs_v1.csv'),audit_sha256=sha(O/'pair_audit_v1.csv'),manifest_sha256=MAN,split_sha256=SPL,limitations=['Independent table-level cross-check, not exhaustive image-level redetection.','New same-fold pairs can connect different original groups; evaluation grouping remains v1.','Corrected grey labels are hypotheses, not independent truth.','No fold0 identity rows in development pair exports; fold0 exclusions counted in aggregate.'])
    write_json(O/'pair_manifest_report.json',result);print(json.dumps({k:v for k,v in result.items() if k!='source_hashes'},indent=2))
if __name__=='__main__':main()
