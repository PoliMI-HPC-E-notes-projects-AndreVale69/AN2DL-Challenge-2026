from shared import *
d=pd.read_csv(W/'row_diagnostics.csv')
d['hp_ok']=d.H==d.label
d['H4_ok']=d.H4==d.label
print(d.groupby('votes').hp_ok.agg(['size','mean']))
print(d.groupby('hp_ok')[['H_conf','H_margin','H_rank']].median())
print(d[~d.hp_ok].H_rank.value_counts())
print(d[~d.hp_ok].groupby(['label','H']).size().nlargest(12))
print(pd.crosstab(d[~d.H4_ok & ~d.hp_ok].label,d[~d.H4_ok & ~d.hp_ok].H))
print(d[d.label==0].join(pd.read_csv(W/'image_features.csv').set_index('id'),on='id').groupby('hp_ok').red_blue.median())
for n in ['x58_class0_destinations','condition_metrics']:
 t=pd.read_csv(W/(n+'.csv'))
 if 'arm' in t:
    print(t[t.condition.eq('identity')].pivot(index='arm',columns='predicted',values='n'))
 else:print(t[t.condition.isin(['clean_d4','identity_c4','mixture_A','blur_1.5','perm_BGR'])][['model','condition','weighted','nll']])
print(pd.read_csv(W/'alternative_rules.csv').query("scope=='pooled'").to_string(index=False))
