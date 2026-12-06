"""T03 - group-theoretic and numerical checks of all rotation/reflection code paths (CPU, random weights).

  A. Dell `view(x,v)` (dell_wave3_rotation.py): 8 distinct maps, identity at v=0, closed under composition
     (forms D4), v<4 is the C4 subgroup; HP replay ordering (rot then flip) spans the same set.
  B. Orbit-averaged probabilities are exactly invariant to D4 transforms of the input for an arbitrary
     (non-invariant) network, while single-view outputs are not; feature/logit/prob averaging differ.
  C. X58 SharedViewCNN(views=4) is C4-invariant in eval mode but NOT reflection-invariant;
     train-mode BN keeps invariance because the full orbit is in each batch.
  D. X58 C4CNN (lift + group conv + group BN + group pool) is C4-invariant in eval mode.
Usage: python t03_rotation_invariance.py <worktree-root> <x58-src-dir>
"""
import sys, json, importlib.util
from pathlib import Path
import torch
from torch import nn
torch.set_num_threads(2); torch.manual_seed(0)
R, XS = Path(sys.argv[1]), Path(sys.argv[2])
def view(x, v):  # verbatim copy of dell_wave3_rotation.view (checked by source comparison below)
    if v >= 4: x = torch.flip(x, (-1,))
    return torch.rot90(x, v % 4, (-2, -1))
src = (R/'src/dell_wave3_rotation.py').read_text()
res = {'view_source_matches_copy': "def view(x,v):\n    if v>=4:x=torch.flip(x,(-1,))\n    return torch.rot90(x,v%4,(-2,-1))" in src}
x = torch.randn(1, 3, 16, 16)
imgs = [view(x, v) for v in range(8)]
res['A_distinct_views'] = len({tuple(i.flatten().tolist()) for i in imgs}) == 8
res['A_identity'] = torch.equal(imgs[0], x)
def which(y): return [v for v in range(8) if torch.equal(y, imgs[v])]
closure = all(len(which(view(view(x, a), b))) == 1 for a in range(8) for b in range(8))
res['A_closed_under_composition'] = closure
res['A_c4_subgroup_closed'] = all(which(view(view(x, a), b))[0] < 4 for a in range(4) for b in range(4))
hp_replay = [torch.rot90(x, v % 4, (-2, -1)).flip(-1) if v >= 4 else torch.rot90(x, v, (-2, -1)) for v in range(8)]
res['A_hp_replay_same_set'] = sorted(which(h)[0] for h in hp_replay) == list(range(8))
# B. orbit averaging with an arbitrary network
net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 8, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 8 * 8, 10)).eval()
with torch.no_grad():
    def d4prob(z): return torch.stack([net(view(z, v)).softmax(1) for v in range(8)]).mean(0)
    def c4prob(z): return torch.stack([net(view(z, v)).softmax(1) for v in range(4)]).mean(0)
    def d4logit(z): return torch.stack([net(view(z, v)) for v in range(8)]).mean(0).softmax(1)
    base = d4prob(x)
    res['B_d4_prob_invariance_maxdiff'] = max(float((d4prob(view(x, g)) - base).abs().max()) for g in range(8))
    res['B_c4_prob_rotation_invariance_maxdiff'] = max(float((c4prob(view(x, g)) - c4prob(x)).abs().max()) for g in range(4))
    res['B_c4_prob_reflection_diff (expected >0)'] = float((c4prob(view(x, 4)) - c4prob(x)).abs().max())
    res['B_single_view_rotation_diff (expected >0)'] = float((net(view(x, 1)).softmax(1) - net(x).softmax(1)).abs().max())
    res['B_logit_vs_prob_averaging_diff (expected >0)'] = float((d4logit(x) - base).abs().max())
# C/D. X58 architectures from transferred source
spec = importlib.util.spec_from_file_location('symmetry', XS/'architectures/symmetry.py'); sym = importlib.util.module_from_spec(spec); spec.loader.exec_module(sym)
spec = importlib.util.spec_from_file_location('x58models', XS/'models.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
mv = sym.SharedViewCNN(mod.SmallCNN().features, views=4)
res['C_shared_c4_params'] = sum(p.numel() for p in mv.parameters())
xi = torch.randn(3, 3, 128, 128)
with torch.no_grad():
    for mdl in (mv,):  # randomize BN running statistics so eval-mode BN is non-trivial
        for b in mdl.modules():
            if isinstance(b, nn.BatchNorm2d): b.running_mean.uniform_(-.5, .5); b.running_var.uniform_(.5, 2)
    mv.eval(); p0 = mv(xi).softmax(1)
    res['C_shared_eval_rot90_maxdiff'] = max(float((mv(torch.rot90(xi, k, (-2, -1))).softmax(1) - p0).abs().max()) for k in (1, 2, 3))
    res['C_shared_eval_flip_diff (not invariant by design)'] = float((mv(torch.flip(xi, (-1,))).softmax(1) - p0).abs().max())
    mv.train()
    for mdl in mv.modules():
        if isinstance(mdl, nn.Dropout): mdl.p = 0.  # isolate BN behaviour
    t0 = mv(xi); t1 = mv(torch.rot90(xi, 1, (-2, -1)))
    res['C_shared_trainmode_BN_rot90_maxdiff'] = float((t0 - t1).abs().max())
    c4 = sym.C4CNN()
    for b in c4.modules():
        if isinstance(b, nn.BatchNorm2d): b.running_mean.uniform_(-.5, .5); b.running_var.uniform_(.5, 2)
    c4.eval(); xs = torch.randn(2, 3, 64, 64); q0 = c4(xs)
    res['D_c4cnn_eval_rot90_logit_maxdiff'] = max(float((c4(torch.rot90(xs, k, (-2, -1))) - q0).abs().max()) for k in (1, 2, 3))
    res['D_c4cnn_eval_flip_diff (not invariant by design)'] = float((c4(torch.flip(xs, (-1,))) - q0).abs().max())
    f0 = c4.features(xs); f1 = c4.features(torch.rot90(xs, 1, (-2, -1)))
    # equivariance: T_r f[g,u] = f[g-r, R_r u]  -> f1[:, g] == rot90(f0[:, g-1])
    res['D_c4cnn_feature_equivariance_maxdiff'] = float((f1 - torch.rot90(torch.roll(f0, 1, 1), 1, (-2, -1))).abs().max())
    # odd spatial size breaks exact pooling equivariance (documented assumption: even sizes)
    xo = torch.randn(1, 3, 66, 66); res['D_c4cnn_even_66_rot_diff'] = float((c4(torch.rot90(xo, 1, (-2, -1))) - c4(xo)).abs().max())
    xo = torch.randn(1, 3, 62, 62); res['D_c4cnn_62px_rot_diff (62->31 odd after 1 pool)'] = float((c4(torch.rot90(xo, 1, (-2, -1))) - c4(xo)).abs().max())
print(json.dumps(res, indent=1))
