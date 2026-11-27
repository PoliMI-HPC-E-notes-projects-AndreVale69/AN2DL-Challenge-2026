"""Numerical qualification on synthetic spirals and eligible training examples only."""
from diagnose import *
from torch.nn import functional as F

def synthetic():
 # Ideal two-arm pattern with known slope, only a mathematical transform test.
 out=[]
 for angle in (10,20,35):
  for n in (128,256):
   t=torch.arange(n,dtype=torch.float32)-(n-1)/2;y,x=torch.meshgrid(t,t,indexing='ij');r=torch.hypot(x,y).clamp_min(1);theta=torch.atan2(y,x);slope=2/math.tan(math.radians(angle));z=(1+.6*torch.cos(2*theta-slope*torch.log(r/(n/128))))*torch.exp(-((r/(n/128)-25)/17).square());rgb=z[None,None].repeat(1,3,1,1);p,_=polar(rgb,center='image');m=features(p);out.append(dict(true_pitch=angle,resolution=n,estimated_pitch_proxy=m['m2_pitch_proxy'],coherence=m['m2_coherence'],error=abs(angle-m['m2_pitch_proxy'])))
 return out

def main():
 torch.set_num_threads(2);d=pd.read_csv(O/'strict_manifest.csv').query('fold in [1,2,3]');a=d.groupby('label',group_keys=False).sample(n=4,random_state=20261126);out=[]
 for r in a.itertuples():
  rgb=np.asarray(Image.open(ROOT/'data/train'/f'{r.id}.png').convert('RGB'));low=normalized(rgb,128);high=normalized(rgb,256);up=F.interpolate(low,size=(256,256),mode='bilinear',align_corners=False);p=polar(low)[0][0,0].numpy();h=polar(high)[0][0,0].numpy();u=polar(up)[0][0,0].numpy();res=lambda a:a-a.mean(1,keepdims=True);ang=37;rot=torch.from_numpy(nd.rotate(low.numpy(),ang,axes=(-2,-1),reshape=False,order=1,mode='constant').copy());z=polar(rot)[0][0,0].numpy();shift=ang/360*64;zc=max(corr(res(p),nd.shift(res(z),(0,shift),order=1,mode='grid-wrap')),corr(res(p),nd.shift(res(z),(0,-shift),order=1,mode='grid-wrap')));out.append(dict(id=r.id,label=int(r.label),native_high_vs_low=corr(res(h),res(p)),native_high_vs_upsampled=corr(res(h),res(u)),low_vs_upsampled=corr(res(p),res(u)),rotation37_corr=zc))
 t=pd.DataFrame(out);t.to_csv(O/'resolution_rotation_diagnostic.csv',index=False);m=dict(synthetic=synthetic(),actual_n=len(t),medians={c:float(t[c].median()) for c in t if c not in ('id','label')},scope='Training-side transformation diagnostics; no high-resolution neural training or physical pitch ground truth');dump(O/'transform_qualification.json',m);print('TRANSFORM QUALIFICATION',json.dumps(m),flush=True)
if __name__=='__main__':main()
