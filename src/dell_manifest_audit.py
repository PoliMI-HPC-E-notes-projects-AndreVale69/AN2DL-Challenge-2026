"""Version development-only decisions without changing any original data or v1 mask.
Manual outer fold review is quarantined; only membership count is audited.
Group-consensus corrections are hypotheses, NOT independently verified image pairs.
"""
from pathlib import Path
import hashlib,json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/runs/dell/manifest_audit_direct_v1'
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    OUT.mkdir(exist_ok=False,parents=True)
    mp=ROOT/'outputs/manifests/data_manifest_v1.csv';sp=ROOT/'outputs/splits/split_v1.csv'
    assert sha(mp)=='99caedaf0b40c0588842b82c819d60d6e68b7edadf8b255e5c3b00b7721655b9'
    assert sha(sp)=='bad273c3a8f3e6e651359f2450c9636250bc3a6f0c0ec7e555d650e46e63c9db'
    m=pd.read_csv(mp).set_index('id');s=pd.read_csv(sp).set_index('id')
    assert m.index.is_unique and s.index.is_unique and set(m.index)==set(s.index)
    assert m.groupby('group').fold.nunique().max()==1
    dev=m[m.fold!=0].copy()
    manual={p.stem:p for p in (ROOT/'data/corrupted').glob('*.png')}
    assert set(manual)<=set(m.index)
    manual_dev=set(manual)&set(dev.index);outer_manual=len(set(manual)-manual_dev)
    for id in manual_dev: assert sha(manual[id])==sha(ROOT/'data/train'/f'{id}.png'),id
    alien=dev.overlay_decision=='corrupted'
    grey=dev.grey
    blank=dev.blank
    dev['manual_review_file_match']=dev.index.isin(manual_dev)
    dev['manual_review_status']='not_in_manual_folder'
    dev.loc[dev.manual_review_file_match,'manual_review_status']='user_reviewed_file_verified'
    if 'train_02047' in dev.index:
        dev.loc['train_02047','manual_review_status']='prior_visual_review_reported_by_user_not_independently_repeated'
    dev['exclude_v1']=grey|blank|(dev.overlay_decision!='clean')
    # Only file-verified development decisions may change the reviewed strategy; no promotion of
    # uncertain examples just because they are absent from the review folder.
    dev['exclude_reviewed_conservative']=dev.exclude_v1 | dev.manual_review_file_match
    dev.loc[alien,['label','fold','group','ncc','manual_review_status','exclude_v1']].to_csv(OUT/'alien_ids_v1.csv')
    dev.loc[blank,['label','fold','group','manual_review_status','exclude_v1']].to_csv(OUT/'blank_ids_v1.csv')
    dev.loc[grey,['label','fold','group','overlay_decision','exclude_v1']].to_csv(OUT/'grey_ids_v1.csv')
    dev.loc[dev.overlay_decision=='uncertain',['label','fold','group','grey','manual_review_status']].to_csv(OUT/'uncertain_ids_v1.csv')
    swaps={2:3,3:2,5:6,6:5}; proposed=[]
    for group,rows in dev.groupby('group'):
        # Group relationship from existing automatic near-duplicate analysis, not verified pairs.
        normals=rows[(~rows.grey)&(~rows.blank)&(rows.overlay_decision=='clean')&(~rows.manual_review_file_match)]
        if normals.empty or normals.label.nunique()!=1:continue
        normal_label=int(normals.label.iloc[0])
        for id,row in rows[rows.grey & ~rows.blank & (rows.overlay_decision=='clean')].iterrows():
            if swaps.get(int(row.label))==normal_label:
                proposed.append(dict(id=id,fold=int(row.fold),group=int(group),original_label=int(row.label),proposed_label=normal_label,normal_ids=';'.join(normals.index),evidence='existing_near_duplicate_group_and_unanimous_clean_label_and_expected_swap',pair_independently_verified=False,approved_for_training=False))
    corrections=pd.DataFrame(proposed)
    corrections.to_csv(OUT/'grey_label_corrections_candidates_v1.csv',index=False)
    dev['proposed_grey_label']=dev.index.map(corrections.set_index('id').proposed_label if len(corrections) else {})
    dev['grey_correction_approved']=False
    # Preserve outer rows and automatic decisions; do not write outer manual information.
    combined=m.join(dev[['manual_review_status','exclude_reviewed_conservative','proposed_grey_label','grey_correction_approved']])
    combined.loc[m.fold==0,'manual_review_status']='quarantined_outer'
    combined['exclude_v1']=combined.grey|combined.blank|(combined.overlay_decision!='clean')
    combined.to_csv(OUT/'data_manifest_v2_development_only.csv')
    summary=dict(dev_rows=len(dev),outer_rows=int((m.fold==0).sum()),manual_folder_count=len(manual),manual_dev_hash_verified=len(manual_dev),manual_outer_count_quarantined=outer_manual,dev_automatic_alien=int(alien.sum()),dev_grey=int(grey.sum()),dev_blank=int(blank.sum()),dev_uncertain=int((dev.overlay_decision=='uncertain').sum()),dev_uncertain_grey=int(((dev.overlay_decision=='uncertain')&grey).sum()),dev_clean_v1=int((~dev.exclude_v1).sum()),dev_clean_reviewed_conservative=int((~dev.exclude_reviewed_conservative).sum()),dev_automatic_aliens_missing_from_manual=sorted(set(dev.index[alien])-manual_dev),proposed_grey_corrections=len(corrections),approved_grey_corrections=0,manifest_sha256=sha(mp),split_sha256=sha(sp),limitations=['Only development file hashes verified; outer manual review quarantined.','No new visual recall claim or image-pair verification.','No proposed correction used in supervised training.'])
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
