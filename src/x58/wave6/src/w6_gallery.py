from w6_common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
raw,clean,ix=wc.prepare();_,a=members(4);a=a[a.label.eq(0)].reset_index(drop=True);p={n:pd.read_csv(O/'diagnostics/per_image.csv').query("condition=='identity' and arm==@n").set_index('id') for n in ARMS};fig,ax=plt.subplots(7,5,figsize=(13,17))
for r,z in zip(a.itertuples(),ax.flat):
 im=np.asarray(raw[ix.get_loc(r.id)]);z.imshow(im);z.set_title(f'{r.id}\norig {p["baseline"].loc[r.id,"prediction"]} / mild {p["mild"].loc[r.id,"prediction"]}\np0 {p["baseline"].loc[r.id,"p0"]:.2f} → {p["mild"].loc[r.id,"p0"]:.2f}',fontsize=7);z.axis('off')
fig.tight_layout();fig.savefig(O/'diagnostics/class0_gallery.png',dpi=115);plt.close(fig)
