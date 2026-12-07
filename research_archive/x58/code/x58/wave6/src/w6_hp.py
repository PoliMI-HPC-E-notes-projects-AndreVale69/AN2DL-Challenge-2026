from w6_common import *
a=strict().sort_values(['fold','id']).reset_index(drop=True);p=[];q=[];rows=[]
for f in (1,2,3,4):
 _,v=members(f);h=hp(f);assert h is not None;p.append(h);q.append(pred('baseline',f,'identity'));rows.append(v[C])
a=pd.concat(rows,ignore_index=True);p=np.concatenate(p);q=np.concatenate(q);r={'hp6':metric(a,p),'hp6_original':metric(a,(p+q)/2),'baseline':metric(a,q)};assert abs(r['hp6']['weighted_f1']-.816131)<1e-6
for n,z in [('hp6',p),('hp6_original',(p+q)/2)]:
 v=a.copy();v[PC]=z;v.to_csv(O/'metrics'/f'{n}_strict_oof.csv',index=False)
dump(O/'metrics/hp6_baseline_oof.json',r);print('HP6 strict OOF',[(n,z['weighted_f1']) for n,z in r.items()])
