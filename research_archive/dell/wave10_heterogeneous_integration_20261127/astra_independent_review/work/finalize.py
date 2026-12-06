from shared import *
import platform
import scipy, sklearn, PIL, torch
torch.set_num_threads(4)
r=json.loads((W/'results.json').read_text())
tables=['fixed_slot_ablations','risk_prediction','hp_view_metrics','hp_view_risk','hp_view_agreement','disturbed_proxies','winding_probe','class0_intervals','checkpoint_diagnostics','x58_colour_dependence']
for name in tables:
    r[name]=json.loads(pd.read_csv(W/(name+'.csv')).to_json(orient='records',double_precision=12))
for name in ['alternative_rules','image_residuals','dell_seed_cost']:
    a=pd.read_csv(W/(name+'.csv'))
    r[name]=json.loads(a[a.scope=='pooled'].to_json(orient='records',double_precision=12))
r['versions']={k:v for k,v in [('python',platform.python_version()),('torch',str(torch.__version__)),('pillow',PIL.__version__),('numpy',np.__version__),('scipy',scipy.__version__),('pandas',pd.__version__),('sklearn',sklearn.__version__)]}
r['tables']=sorted(p.name for p in W.glob('*.csv'))
r['galleries']=sorted(p.name for p in W.glob('*.png'))
(W/'results.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
# Keep the ranked experiments available both as prose and as structured records.
report=(W/'astra_research_review.md').read_text()
recommendations=[]
for line in report.splitlines():
    if line.startswith(tuple(f'| {i} · ' for i in range(1,5))):
        owner,hypothesis,control,criterion,budget=[v.strip() for v in line.strip('|').split('|')]
        rank,owner=owner.split(' · ')
        recommendations.append(dict(rank=int(rank),owner=owner,hypothesis_evidence=hypothesis,control_evaluation=control,promotion=criterion,cost_failure_prior_work=budget))
assert len(recommendations)==4
save('ranked_hypotheses',recommendations)
r['ranked_hypotheses']=recommendations
r['tables']=sorted(p.name for p in W.glob('*.csv'))
(W/'results.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
