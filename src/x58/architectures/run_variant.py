"""Use the frozen baseline runner with explicitly versioned architecture variants."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import models,train
from symmetry import ResidualCNN,SharedViewCNN,C4CNN
original=models.make_model

def factory(arch):
    if arch=='residual': return ResidualCNN()
    if arch=='multiview': return SharedViewCNN(models.SmallCNN().features,views=4)
    if arch=='c4': return C4CNN()
    if arch=='c4_matched': return models.SmallCNN(widths=(28,56,112,104))
    return original(arch)

if __name__=='__main__':
    models.make_model=factory
    rid=sys.argv[sys.argv.index('--id')+1]; d=train.OUT/rid; d.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(__file__).with_name('symmetry.py')]; source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}; meta=d/'architecture_source.json'
    if meta.exists(): assert json.loads(meta.read_text())==source,'Architecture source changed'
    else: train.dump(meta,source)
    train.main()
