"""Aggregate Wave 10 results into results.json, decisions, disagreements and machine-readable handoffs."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from w10common import *
J = lambda p: json.loads((W / p).read_text())
B = J('ensemble_results/primary_matrix_results.json'); C = J('complementarity/complementarity.json'); H = J('calibration/nested_calibration.json')
D = J('robustness_results/robustness.json'); FB = J('robustness_results/posthoc_F_vs_B.json'); E = J('competition_candidates/candidates_summary.json')
V = J('protocols/protocol_verification.json'); AR = J('astra_independent_review/primary_reproduction.json'); Q = J('dell_final_training_preparation/qualification.json')
c = B['candidates']; p = B['paired']; rs = D['complete_oof']
def short(n): r = c[n]; return dict(weighted_f1=r['weighted_f1'], macro_f1=r['macro_f1'], accuracy=r['accuracy'], nll=r['nll'], brier=r['brier'], ece15=r['ece15'],
                                    targeted=r['targeted_confusions']['total'], folds=r['fold_weighted_f1'], c0_f1=r['per_class']['0']['f1'], c6_f1=r['per_class']['6']['f1'], c7_f1=r['per_class']['7']['f1'])
CAND = {n: str(W / 'competition_candidates' / n / 'submission.csv') for n in ['S1', 'S2', 'S3']}
results = dict(
    wave='Dell Wave 10 heterogeneous integration', date='2026-11-27',
    protocol=dict(checks=V['n_checks'], all_passed=V['all_passed'], manifest_sha256=MANIFEST_SHA, rows=2104, families=2097),
    strongest_standalone=dict(model='HP6', **short('A'), vs_hp4=p['A-A4']),
    primary_matrix={n: short(n) for n in c}, paired=p,
    complementarity=dict(pairs=C['pairs'], oracle=C['oracle'], conditional=C['conditional']),
    calibration=dict(temperatures=[o['temperatures'] for o in H['outer']], comparisons=H['comparisons'], results=H['results']),
    robustness=dict(summary={n: v.get('summary') for n, v in rs.items()}, paired=D['paired'], standalone=D['standalone'], posthoc_F_vs_B=FB['results'],
                    fold4_exploratory={n: v.get('summary') for n, v in D['fold4_exploratory'].items()}, fold4_paired=D['fold4_paired']),
    competition_candidates=dict(paths=CAND, validation={k: v['validation'] for k, v in E['candidates'].items()}, inputs=E['inputs'],
                                recommended_first='S3', recommended_path=CAND['S3']),
    astra=dict(model='gpt-6.2-astra', effort='medium', invoked=True, exit=0, duration_min=11.5, report=str(W / 'astra_independent_review/work/astra_research_review.md'),
               primary_reproduction=AR),
    dell_final_training=dict(qualified=Q['status'] == 'qualified', authorized=False, rows=Q['final_rows'], fold0_training_only_rows=Q['fold0_training_only_rows']),
    public_scores_context=dict(note='Team-reported, historical context only; not used for any selection.', HP2=0.7846, HP2_Dell=0.7933, previous_team_best=0.8026,
                               HP4_X58_s42=0.8274, HP4_X58_s42_s43=0.8282, HP6_standalone='0.8250 (team-reported; no local submission record confirms the attribution)'))
dump(W / 'results.json', results)

decisions = [
    dict(id='D1', decision='HP6 is the strongest fully strict standalone model', evidence='0.816131; +0.0265 [0.0152,0.0382] vs HP4, 4/4 folds', status='accepted'),
    dict(id='D2', decision='HP6 benefits from original Shared C4 (B, C supported)', evidence='B-A +0.0082 [0.0003,0.0161] 4/4 folds; C-A +0.0066 [0.0022,0.0113] 4/4', status='accepted (B lower bound marginal)'),
    dict(id='D3', decision='HP4 CLS+radial adds no useful information to HP6', evidence='R1/R2/R3 vs A all CIs span 0; error corr .737', status='accepted'),
    dict(id='D4', decision='Dell permutation does not improve clean F1 of HP6 ensembles beyond Dell no-perm at predefined weights', evidence='D-DN +0.0010, E-EN +0.0010 (CIs span 0); Astra post-hoc 0.2 slot +0.0036 [0.0005,0.0070]', status='accepted with recorded disagreement'),
    dict(id='D5', decision='Dell permutation improves corruption robustness of HP6 ensembles', evidence='D-DN perm_pooled +0.0073 [0.0042,0.0105], mixture +0.0050 [0.0002,0.0100]; F-B perm_pooled +0.0066 [0.0031,0.0103]', status='accepted'),
    dict(id='D6', decision='Fixed raw-probability averaging retained; learned weights and per-model calibration rejected', evidence='cal_B-B -0.0167 [-0.0249,-0.0084]; nested learned weights never beat B', status='accepted'),
    dict(id='D7', decision='Submit S3 first (manual)', evidence='Structural B (supported on strict dev), averages two X58 seeds, direct successor of 0.8282', status='recommended; no automatic upload'),
    dict(id='D8', decision='Dell final fitting: prepared and qualified, not executed', evidence='Needs authorization; justified only as a robustness (F-type) candidate', status='awaiting team authorization'),
    dict(id='D9', decision='X58 robust variants remain exploratory; small mild share (G3/G4) worth confirming', evidence='fold 4 only: G3-G1 blur +0.0093 [0.0019,0.0179], clean 0.0, class-0 F1 unchanged', status='deferred to X58'),
]
disagreements = [
    dict(topic='Best ensemble headline', primary='B (0.8244) highest predefined clean F1', astra='F (0.8233) as anchor blend', resolution='F-B clean -0.0011 [-0.0074,+0.0050]: indistinguishable on clean; F better on permutations (post-hoc). Both views recorded; F preferred if a Dell final model exists, B-type (S3) for what is ready now.'),
    dict(topic='Necessity of Dell permutation slot', primary='Null at predefined 0.3/0.25 Dell weights', astra='0.2 slot: perm beats no-perm by +0.0036, CI excludes 0', resolution='Reproduced exactly; weight-dependent and post-hoc among 3 related tests, so treated as weak clean evidence. Robustness benefit is strong and uncontested.'),
    dict(topic='HP corruption evidence', primary='Generated complete HP6/HP4 corruption OOF in Wave 10', astra='Stated HP system-level robustness unknown (inputs predated the inference)', resolution='Astra limitation resolved by Stage D; HP6 shown intrinsically robust to blur.'),
]
dump(W / 'reports/decisions.json', decisions); dump(W / 'reports/disagreements.json', disagreements)
print('results.json + decisions written')
