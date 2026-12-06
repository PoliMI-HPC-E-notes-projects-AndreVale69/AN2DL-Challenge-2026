from shared import *
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

paths={p.stem:p for p in (I/'images').glob('*.png')}
assert set(paths)==set(m.index)
d=pd.read_csv(W/'row_diagnostics.csv').set_index('id').loc[m.index]
rows=[]
yy,xx=np.mgrid[-63.5:64.5,-63.5:64.5]
radius=np.hypot(xx,yy)
outer=radius>57
inner=radius<48
for id in m.index:
    with Image.open(paths[id]) as im:
        assert im.size==(256,256)
        a=np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BOX),dtype=float)
    gray=a.mean(2)
    sky=np.median(gray[outer])
    noise=np.maximum(1.,1.4826*np.median(abs(gray[outer]-sky)))
    light=np.maximum(0,gaussian_filter(gray,1)-sky-2*noise)*inner
    total=light.sum()
    norm=light/max(total,1e-8)
    mx=(xx*norm).sum();my=(yy*norm).sum()
    eig=np.linalg.eigvalsh([[((xx-mx)**2*norm).sum(),((xx-mx)*(yy-my)*norm).sum()],[((xx-mx)*(yy-my)*norm).sum(),((yy-my)**2*norm).sum()]])
    ch=np.sum((a-np.median(a[outer],axis=0))*norm[:,:,None],axis=(0,1))
    rows.append(dict(id=id,sha256=sha(paths[id]),contrast_snr=(np.percentile(gray[inner],95)-sky)/noise,sky_mad=noise,extent_px=2*np.sqrt((radius**2*norm).sum()),axis_ratio=np.sqrt(max(0,eig[0])/max(eig[1],1e-8)),asymmetry=abs(light-light[::-1,::-1]).sum()/(2*max(total,1e-8)),red_blue=(ch[0]-ch[2])/max(1.,np.abs(ch).sum()),highpass=(abs(gray-gaussian_filter(gray,1))*norm).sum(),offset_px=2*np.hypot(mx,my),core_fraction=norm[radius<12].sum()))
features=pd.DataFrame(rows).set_index('id')
features.to_csv(W/'image_features.csv')
cols=features.columns.drop('sha256')
a=d.join(features[cols])
a['incorrect']=a.H!=a.label
# Compare within true class and fold; quartile bins are descriptive only.
res=[]
for col in cols:
    ranks=a.groupby(['label','fold'])[col].rank(pct=True)
    for i,cut in enumerate([.25,.5,.75,1.0]):
        mask=(ranks>cut-.25)&(ranks<=cut)
        res.append(dict(feature=col,quartile=i+1,n=mask.sum(),errors=a.incorrect[mask].sum(),rate=a.incorrect[mask].mean()))
save('within_class_image_quartiles',res)
# Diagnostic risk of HP error. Deployment-available features only.
ctx=pd.get_dummies(a.H).to_numpy()*1.
base=np.column_stack((ctx,a.H_conf,a.H_margin))
votes=np.column_stack((a.H==a.D,a.H==a.X,a.D==a.X,a.H==a.R,a.D_conf,a.X_conf))
risk=[]
for tag,x in [('confidence',base),('confidence_images',np.c_[base,a[cols]]),('confidence_votes',np.c_[base,votes]),('all',np.c_[base,votes,a[cols]])]:
    q=np.empty(len(a))
    for f in range(1,5):
        tr=fold!=f
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500)).fit(x[tr],a.incorrect[tr])
        q[~tr]=clf.predict_proba(x[~tr])[:,1]
    risk.append(dict(features=tag,auc=roc_auc_score(a.incorrect,q),ap=average_precision_score(a.incorrect,q),errors_in_top_100=a.incorrect.iloc[np.argsort(-q)[:100]].sum(),nll=log_loss(a.incorrect,q)))
save('risk_prediction',risk)
# Sixteen unmodified RGB thumbnails per sheet, selected without relabelling.
a['min_conf']=a[['H_conf','X_conf','D_conf']].min(axis=1)
agree=(a.votes==1)&a.incorrect
dis=(a.votes==3)
def stratified(data,key,descending):
    data=data.sort_values(key,ascending=not descending)
    return data.groupby('label',group_keys=False).head(3).head(16)
sets={'consensus_errors':stratified(a[agree],'min_conf',True),
      'disagreement':stratified(a[dis],'H_margin',False),
      'disturbed_comparison':pd.concat([a[a.label.eq(0)&a.incorrect].sort_values('H_conf',ascending=False).head(8),a[a.label.eq(0)&~a.incorrect].sort_values('H_conf',ascending=False).head(8)])}
items=[]
for tag,selected in sets.items():
    canvas=Image.new('RGB',(4*210,4*207),(23,23,26));draw=ImageDraw.Draw(canvas)
    for j,(id,row) in enumerate(selected.iterrows()):
        dx=(j%4)*210;dy=(j//4)*207
        with Image.open(paths[id]) as im:
            canvas.paste(im.convert('RGB').resize((160,160),Image.Resampling.LANCZOS),(dx+25,dy))
        draw.text((dx+7,dy+161),f'{id}   label {row.label}',fill='white')
        draw.text((dx+7,dy+175),f'H {row.H}   D {row.D}   X {row.X}   R {row.R}',fill='white')
        draw.text((dx+7,dy+189),f'HP conf {row.H_conf:.2f}   margin {row.H_margin:.2f}',fill='white')
        items.append(dict(gallery=tag,position=j+1,id=id,**row[['label','H','D','X','R','H_conf','H_margin']].to_dict()))
    canvas.save(W/(tag+'.png'))
save('gallery_index',items)
