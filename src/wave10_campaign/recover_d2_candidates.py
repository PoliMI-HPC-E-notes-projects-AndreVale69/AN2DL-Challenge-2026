"""Recover the two previously specified fixed D2 diagnostic ensembles; no training or test image access."""
import importlib.util, json, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
D=(ROOT/'outputs/runs/dell').resolve()
OLD=D/'independent_submission_v3_dinov3_d2_20261128'
C=D/'wave10_autonomous_campaign_20261128'
DEST=C/'competition_candidates'
def main():
    if Path.cwd()!=ROOT: raise RuntimeError('Run from the Dell worktree root')
    spec=importlib.util.spec_from_file_location('historical_final_d2', OLD/'final_d2.py')
    f=importlib.util.module_from_spec(spec); spec.loader.exec_module(f)
    old_p=OLD/'validated_candidate/probabilities.csv'
    old_s=OLD/'validated_candidate/submission.csv'
    old_report=f.read(OLD/'completion_report.json')['standalone']
    assert f.sha(old_p)==old_report['probabilities_sha256']
    assert f.sha(old_s)==old_report['sha256']
    assert f.validate(old_s,old_p)['valid']
    f.membership()
    ids=f.template().id.to_numpy(dtype=str);p=f.checked_probs(old_p,ids)
    DEST.mkdir(exist_ok=True)
    original=f.write_candidate
    def write(name,ids,p,prov):
        # Original implementation expected a missing parent. Use new directory.
        name=Path(name).name
        q=DEST/name
        if q.exists():
            v=f.validate(q/'submission.csv',q/'probabilities.csv')
            saved=f.read(q/'provenance.json')
            assert saved['weights']==prov['weights'] and saved['members']==prov['members']
            assert v['sha256']==saved['sha256'] and v['probabilities_sha256']==saved['probabilities_sha256']
            return v
        f.O=DEST
        try:return original(name,ids,p,dict(**prov,source='Recovered unchanged historical fixed D2 formulas; exploratory diagnostics, no leaderboard tuning'))
        finally:f.O=OLD
    f.write_candidate=write
    result=f.ensembles(ids,p)
    f.dump(DEST/'D2_candidate_summary.json',dict(standalone=dict(path=str(old_s),**old_report),ensembles=result,uploaded=False))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
