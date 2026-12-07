"""Matched ConvNeXt adaptation and stage-wise feature extraction."""
import torch
from torch import nn

from core import OLD, OLD_SHA, WEIGHTS, check, hashlist, historical, verify


class Adapter(nn.Module):
    """Start as an exact identity, then learn a channel bottleneck residual."""
    def __init__(self, channels):
        super().__init__()
        self.down = nn.Conv2d(channels, 32, 1)
        self.up = nn.Conv2d(32, channels, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(torch.nn.functional.gelu(self.down(x)))


class LowRankLinear(nn.Module):
    """The frozen dense projection plus a trainable rank-eight update."""
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, 8, bias=False)
        self.up = nn.Linear(8, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


class Foundation(nn.Module):
    def __init__(self, recipe, backbone=None):
        super().__init__()
        self.recipe = recipe
        family = recipe.get("backbone", "dinov3_cnt")
        if backbone is None:
            extract, _ = historical()
            _, weight, config = extract.C.weight_paths(family)
            verify(weight, WEIGHTS[family])
            checksums = hashlist(verify(OLD / "SHA256SUMS", OLD_SHA))
            verify(config, checksums[str(config.relative_to(OLD.resolve()))])
            backbone, self.info = extract.build(family, "cpu")
            self.info["preprocess_sha256"] = verify_config(config, self.info)
        else:
            self.info = {"mean": [0., 0., 0.], "std": [1., 1., 1.]}
        self.stem, self.stages = backbone.stem, backbone.stages
        self.norm_pre, self.head_norm = backbone.norm_pre, backbone.head.norm
        width = backbone.num_features
        self.head = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Dropout(.3), nn.Linear(256, 10))
        method = recipe.get("method")
        self.adapters = nn.ModuleDict()
        if method == "adapter":
            self.adapters.update({str(i): Adapter(width // 2 ** (3 - i)) for i in (1, 2, 3)})
        if method == "lora":
            for stage in self.stages[1:]:
                for block in stage.blocks:
                    block.mlp.fc1 = LowRankLinear(block.mlp.fc1)
                    block.mlp.fc2 = LowRankLinear(block.mlp.fc2)
        self.configure(0)

    def configure(self, epoch):
        depth = self.recipe["depth"]
        if depth == "progressive":
            depth = self.recipe.get("schedule", [2, 3, 4])[min(epoch // 4, 2)]
        self.stem.requires_grad_(depth == 4)
        for i, stage in enumerate(self.stages):
            stage.requires_grad_(i >= 4 - depth)
            if self.recipe.get("method") == "lora":
                for module in stage.modules():
                    if isinstance(module, LowRankLinear):
                        module.down.requires_grad_(True)
                        module.up.requires_grad_(True)
        self.head_norm.requires_grad_(True)
        self.norm_pre.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        for part in [self.stem, *self.stages]:
            if not any(p.requires_grad for p in part.parameters()):
                part.eval()
        return self

    def parameter_groups(self):
        method = self.recipe.get("rates", "matched")
        late = 5e-5
        if method == "llrd":
            rates = [late * .6 ** k for k in (4, 3, 2, 1, 0)]
        elif method == "discriminative":
            rates = [3e-6, 3e-6, 1e-5, 2e-5, late]
        else:
            rates = [2e-5, 2e-5, 2e-5, 2e-5, late]
        # Include dormant parameters so the scheduler and Adam moments survive thawing.
        parts = [self.stem, *self.stages]
        groups = [dict(params=list(part.parameters()), lr=rate) for part, rate in zip(parts, rates)]
        groups.extend([dict(params=[*self.norm_pre.parameters(), *self.head_norm.parameters()], lr=late),
                       dict(params=[*self.head.parameters(), *self.adapters.parameters()], lr=.001)])
        if self.recipe.get("method") == "lora":
            for i, stage in enumerate(self.stages):
                low_rank = [parameter for mod in stage.modules() if isinstance(mod, LowRankLinear)
                            for parameter in (*mod.down.parameters(), *mod.up.parameters())]
                ids = {id(parameter) for parameter in low_rank}
                groups[i + 1]["params"] = [p for p in groups[i + 1]["params"] if id(p) not in ids]
                groups[-1]["params"].extend(low_rank)
        return groups

    def features(self, x):
        stages = []
        # Match archived D2: frozen prefix FP32, trainable tail BF16 on XPU.
        for i, part in enumerate([self.stem, *self.stages]):
            trainable = any(p.requires_grad for p in part.parameters())
            use_bf16 = x.device.type == "xpu" and (trainable or i == 4)
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                x = part(x if use_bf16 else x.float())
                if str(i - 1) in self.adapters:
                    x = self.adapters[str(i - 1)](x)
            if i:
                stages.append(x)
        return stages

    def classify(self, stages):
        z = self.norm_pre(stages[-1]).mean((2, 3), keepdim=True)
        return self.head(self.head_norm(z).flatten(1))

    def forward(self, x):
        stages = self.features(x)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "xpu"):
            return self.classify(stages).float()


def verify_config(path, info):
    from core import read, sha
    cfg = read(path)["pretrained_cfg"]
    check(all(cfg[k] == info[k] for k in ("mean", "std", "interpolation"))
          and len(info["mean"]) == len(info["std"]) == 3 and all(x > 0 for x in info["std"]),
          "invalid backbone preprocessing configuration")
    return sha(path)
