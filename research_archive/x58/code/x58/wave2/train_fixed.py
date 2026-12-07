"""Run the unchanged Wave 1 training loop, then export the predetermined epoch 80.
Best checkpoint and history are retained as exploratory diagnostics only.
"""
import sys
from pathlib import Path
from export_fixed import train,models,make,export,W2
if __name__=='__main__':
    # Isolate outputs; retain immutable original code and shared manifest.
    train.OUT=W2/'raw'
    models.make_model=make
    rid=sys.argv[sys.argv.index('--id')+1]
    d=train.OUT/rid; d.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).resolve().parents[1]/'architectures'
    hashes={p.name:train.digest(p) for p in [source/'run_variant.py',source/'symmetry.py']}
    meta=d/'architecture_source.json'
    if meta.exists():
        import json
        assert json.loads(meta.read_text())==hashes
    else: train.dump(meta,hashes)
    train.dump(d/'wave2_source.json',{p.name:train.digest(p) for p in [Path(__file__),Path(__file__).with_name('export_fixed.py')]})
    train.main()
    export(W2/'raw'/rid,W2/'fixed'/rid)
