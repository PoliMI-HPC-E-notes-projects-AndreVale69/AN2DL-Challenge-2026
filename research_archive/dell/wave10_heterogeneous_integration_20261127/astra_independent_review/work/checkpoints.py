from shared import *
import torch
torch.set_num_threads(4)
items=[]; inv=[]
for arm in ['baseline','perm','permblur','mild']:
    path=(X/'wave4_baseline/baseline_seed43_fold4') if arm=='baseline' else (X/'runs'/f'{arm}_seed43_fold4')
    if arm=='baseline': # Approved Wave 4 baseline metadata, no weights in transferred directory.
        hist=json.loads((path/'history.json').read_text())
        inv.append(dict(path=str((path/'history.json').relative_to(I)),sha256=sha(path/'history.json')))
        row=dict(arm=arm)
    else:
        ck=path/'last.pt'; inv.append(dict(path=str(ck.relative_to(I)),sha256=sha(ck)))
        # Trusted numeric RNG state types required by restricted tensor deserializer.
        with torch.serialization.safe_globals([np._core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype('uint32'))]):
            obj=torch.load(ck,map_location='cpu',weights_only=True)
        hist=obj['history']; model=obj['model']
        key=next(k for k,v in model.items() if k.startswith('head.') and k.endswith('.weight') and v.shape[0]==10)
        w=model[key].float(); bias=model[key.replace('.weight','.bias')].float()
        assert obj['epoch']==80 and len(hist)==80 and obj['config']['fold']==4
        row=dict(arm=arm,head=key,bias0_centered=float(bias[0]-bias.mean()),bias0_minus7=float(bias[0]-bias[7]),weight0_norm=float(w[0].norm()),mean_weight_norm=float(w.norm(dim=1).mean()),permuted=sum(h['permuted'] for h in hist),blurred=sum(h['blurred'] for h in hist))
    last=hist[-1]
    items.append(dict(**row,epoch=last['epoch'],train_loss=last['train_loss'],train_f1=last['train_f1'],validation_f1=last['weighted_f1'],range_last10_f1=np.ptp([h['weighted_f1'] for h in hist[-10:]])))
save('checkpoint_diagnostics',items);save('checkpoint_inventory',inv)
