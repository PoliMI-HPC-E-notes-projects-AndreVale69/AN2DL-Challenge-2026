"""Hold the head-fitting procedure fixed and interpolate the six trained blocks."""
import numpy as np
import torch
from hp_wave5_train import W5, SPECS, new, Input, load_strict, seed_all
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def main():
    torch.set_num_threads(5)
    d = load_strict()
    train = d.fold.ne(4).to_numpy()
    spec = SPECS["six_block"]
    seed_all(42)
    net, _ = new(spec)
    inputs = Input(d, spec)
    initial = net.train_state()
    fitted = torch.load(W5 / "train/six_block/fold4/final.pt",map_location="cpu",weights_only=True)["state"]
    # Removing the linear head exposes its normalized, pre-dropout CLS input.
    output = W5.parent / "hp6_representation_diagnostic"
    output.mkdir(exist_ok=True)
    for strength in (0., .5, 1.):
        net.restore({k:torch.lerp(initial[k],v,strength) if k.startswith("model.") else v for k,v in fitted.items()})
        net.eval()
        batches = []
        def record(module, args):
            batches.append(args[0].detach().cpu().numpy().copy())
        hook = net.head[-1].register_forward_pre_hook(record)
        with torch.inference_mode():
            for i in range(0,len(d),8):
                ix = np.arange(i,min(i+8,len(d)))
                net(inputs(net, ix, np.zeros(len(ix),int)))
        hook.remove()
        x = np.concatenate(batches)
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
        model.fit(x[train],d.label[train])
        p = model.predict_proba(x[~train])
        np.save(output / f"strength{strength}.npy",p)
        print(strength, f1_score(d.label[~train],p.argmax(1),average="weighted"),log_loss(d.label[~train],p),flush=True)


if __name__ == "__main__":
    main()
