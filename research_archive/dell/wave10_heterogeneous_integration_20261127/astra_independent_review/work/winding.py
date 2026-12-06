from shared import *
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
# Fixed, centered log-polar sampling. Search a common two-armed log spiral
# phase slope, allowing both handednesses. Use scalar amplitude as reliability.
r=np.geomspace(8,68,32)
theta=np.arange(96)*2*np.pi/96
coords=np.stack(np.broadcast_arrays(127.5+r[:,None]*np.sin(theta),127.5+r[:,None]*np.cos(theta)))
lr=np.log(r)
slope=np.linspace(-12,12,97)
sweep=np.exp(-1j*slope[:,None]*lr)
def proxy(gray):
    ann=map_coordinates(gray,coords,order=1,mode='nearest')
    a=ann-ann.mean(1,keepdims=True)
    # Cap the influence of bright knots and standardize across annuli.
    scale=np.sqrt(np.mean(a*a,axis=1,keepdims=True))
    a=np.clip(a/(scale+2.),-2.5,2.5)
    m2=(a*np.exp(-2j*theta)).mean(1)
    spectrum=np.abs(sweep@m2)/len(r)
    peak=np.argmax(spectrum)
    return [abs(slope[peak]),spectrum[peak],spectrum[peak]-spectrum[len(slope)//2]]
yy,xx=np.mgrid[-127.5:128.5,-127.5:128.5]
for b in [0.,-3.,7.]:
    im=100+50*np.cos(2*np.arctan2(yy,xx)+b*np.log(np.maximum(np.hypot(xx,yy),1)))
    assert abs(proxy(im)[0]-abs(b))<.3
sub=m[m.label.isin([6,7])]
d=pd.read_csv(W/'row_diagnostics.csv').set_index('id').loc[sub.index]
features=[]
for id in sub.index:
    with Image.open(I/'images'/f'{id}.png') as im:features.append(proxy(np.asarray(im.convert('RGB'),float).mean(2)))
v=np.array(features)
out=sub.copy();out[['abs_slope','coherent_amp','advantage_over_oval']]=v
p=core()['H'][np.isin(y,[6,7])];odds=np.log(np.maximum(p[:,7],1e-12)/np.maximum(p[:,6],1e-12))
t=(sub.label==7).to_numpy()
rows=[]
for name,mat in [('winding',v),('HP_odds',odds[:,None]),('HP_and_winding',np.c_[odds,v])]:
    q=np.empty(len(t))
    for f in range(1,5):
        tr=sub.fold!=f
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=1)).fit(mat[tr],t[tr])
        q[~tr]=clf.predict_proba(mat[~tr])[:,1]
    out[name]=q
    rows.append(dict(probe=name,n=len(t),auc=roc_auc_score(t,q),ap=average_precision_score(t,q),nll=log_loss(t,q),accuracy=((q>.5)==t).mean()))
out.to_csv(W/'winding_features.csv');save('winding_probe',rows)
# Matched directional gallery, 4 wrong and 4 correct per true label.
canvas=Image.new('RGB',(4*185,4*187),(22,22,25));draw=ImageDraw.Draw(canvas)
ids=[]
for j,(lab,pred) in enumerate([(6,7),(6,6),(7,6),(7,7)]):
    subset=d[(d.label==lab)&(d.H==pred)].sort_values('H_conf',ascending=False).head(4)
    for k,(id,row) in enumerate(subset.iterrows()):
        with Image.open(I/'images'/f'{id}.png') as im:canvas.paste(im.resize((150,150)),(k*185+16,j*187))
        draw.multiline_text((k*185+4,j*187+151),f'{id} label {lab} HP {pred}\nmargin {row.H_margin:.3f} X {row.X} D {row.D}',fill='white')
        ids.append(dict(id=id,row=j+1,column=k+1,label=lab,HP=pred,margin=row.H_margin))
canvas.save(W/'spiral_boundary.png');save('spiral_panel_index',ids)
