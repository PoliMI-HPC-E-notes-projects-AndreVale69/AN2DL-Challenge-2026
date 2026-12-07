"""Replay the original fold 4 training sequence and evaluate fixed checkpoints."""
import argparse

import numpy as np
import torch
import hp_wave5_train as hp


def main(label_smoothing):
    torch.set_num_threads(4)
    d = hp.load_strict()
    train = np.flatnonzero(d.fold != 4)
    val = np.flatnonzero(d.fold == 4)
    assert set(d.group.iloc[val]).isdisjoint(d.group.iloc[train])
    spec = hp.SPECS["six_block"]
    hp.seed_all(42)
    net, _ = hp.new(spec)
    inputs = hp.Input(d, spec)
    opt, sched, _ = hp.optimizer(net, len(train), spec)
    out = hp.W5.parent / "hp6_trajectory_diagnostic"
    if label_smoothing:
        out = out.with_name(f"{out.name}_smooth{label_smoothing}")
    out.mkdir(exist_ok=True)
    results = {}

    @torch.inference_mode()
    def evaluate(tag):
        net.eval()
        chunks = []
        for indices in np.array_split(val, np.arange(16, len(val), 16)):
            chunks.append(torch.stack([
                net(inputs(net, indices, np.full(len(indices), view))).softmax(-1)
                for view in range(4)
            ]).mean(0).cpu().numpy())
        prob = np.concatenate(chunks)
        results[tag] = hp.score(d.iloc[val], prob)
        np.save(out / f"{tag}.npy", prob)
        hp.atomic_json(out / "metrics.json", results)
        print(tag, results[tag]["weighted_f1"], results[tag]["nll"], flush=True)

    average = {}
    for epoch in range(1, 21):
        seed = 1041 + epoch
        hp.seed_all(seed)
        rng = np.random.default_rng(seed)
        order = rng.permutation(train)
        net.train()
        hp.updates(net, inputs, d, order, rng.integers(0, 4, len(order)), opt, sched, 16,
                   label_smoothing=label_smoothing)
        if epoch in (4, 8, 12, 16, 20):
            evaluate(f"epoch{epoch}")
        if epoch in (12, 16, 20):
            for key, tensor in net.train_state().items():
                if key not in average:
                    average[key] = tensor.clone() / 3
                else:
                    average[key].add_(tensor, alpha=1/3)
    net.restore(average)
    evaluate("average12_16_20")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-smoothing", type=float, choices=(0., .1), default=0.)
    main(parser.parse_args().label_smoothing)
