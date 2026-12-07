"""Consolidate finished and in-progress experiment artifacts without accessing images."""
import json
from pathlib import Path
root=Path('outputs/runs/x58'); rows=['| Experiment | Parameters | Inner weighted F1 (TTA) | Inner macro F1 (TTA) | Training s | Peak MiB | Status |','|---|---:|---:|---:|---:|---:|---|']
for d in sorted(root.glob('X58-*')):
 if not d.is_dir() or d.name.startswith('X58-000'): continue
 r=d/'results.json'; h=d/'history.json'; p=d/'probe.json'
 if r.exists():
  x=json.loads(r.read_text()); rows.append(f"| {d.name} | {x['parameters']} | {x['tta']['weighted_f1']:.4f} | {x['tta']['macro_f1']:.4f} | {x['training_s']:.1f} | {x['peak_gpu_mib']:.0f} | complete |")
 elif h.exists():
  a=json.loads(h.read_text()); best=max(a,key=lambda x:x['inner_weighted_f1']); rows.append(f"| {d.name} | — | — | — | — | {max(x['peak_gpu_mib'] or 0 for x in a):.0f} | {len(a)} epochs; best single-view {best['inner_weighted_f1']:.4f} |")
 elif p.exists():
  x=json.loads(p.read_text()); rows.append(f"| {d.name} | — | — | — | — | — | {'resource gate skip' if x['selected'] is None else 'qualified / awaiting results'} |")
text='# X58 wave 1 — development only\n\nNo fold 0, no test predictions; TTA scores reported only after complete training.\n\n'+'\n'.join(rows)+'\n'; tmp=root/'wave1_summary.tmp'; tmp.write_text(text); tmp.replace(root/'wave1_summary.md'); print(text)
