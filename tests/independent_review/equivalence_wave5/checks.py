"""Independent acceptance checks for Wave 5 (each takes the module under test; raises AssertionError on failure)."""
import numpy as np, torch, torch.nn.functional as F
import harness as H
from functools import lru_cache

def _h(mod, seed=0):
    torch.manual_seed(seed); return mod.head(False)
def _z(n=6, seed=1, scale=1.):
    g = torch.Generator().manual_seed(seed); return (scale * torch.randn(n, 1280, generator=g)).requires_grad_()

# ---------------------------------------------------------------- objectives
def check_cosine_identical_orthogonal_opposite(mod):
    h = _h(mod); y = torch.zeros(3, dtype=torch.long)
    a = torch.zeros(3, 1280); a[:, 0] = 1.; b = torch.zeros(3, 1280); b[:, 1] = 1.
    assert torch.allclose(mod.auxiliary('embedding', h, a, a.clone(), y), torch.zeros(3), atol=1e-6), 'identical != 0'
    assert torch.allclose(mod.auxiliary('embedding', h, a, b, y), torch.ones(3), atol=1e-6), 'orthogonal != 1'
    assert torch.allclose(mod.auxiliary('embedding', h, a, -a, y), 2 * torch.ones(3), atol=1e-6), 'opposite != 2'
    s = torch.rand(3, 1) * 10 + .1
    assert torch.allclose(mod.auxiliary('embedding', h, a, s * a, y), torch.zeros(3), atol=1e-6), 'not scale invariant'

def check_cosine_near_zero_norm(mod):
    h = _h(mod); y = torch.zeros(4, dtype=torch.long); zc = _z(4); zg = (1e-12 * torch.randn(4, 1280)).requires_grad_()
    v = mod.auxiliary('embedding', h, zc, zg, y); assert torch.isfinite(v).all(), 'non-finite loss at tiny norm'
    g, = torch.autograd.grad(v.sum(), zg); assert torch.isfinite(g).all(), 'non-finite grad at tiny norm'
    zz = torch.zeros(4, 1280, requires_grad=True); v0 = mod.auxiliary('embedding', h, zc, zz, y)
    assert torch.isfinite(v0).all(), 'non-finite loss at zero vector'

def check_kl_identical_nonnegative_direction(mod):
    h = _h(mod).eval(); y = torch.zeros(6, dtype=torch.long); zc, zg = _z(6, 1), _z(6, 2)
    same = mod.auxiliary('prediction', h, zc, zc.detach().clone().requires_grad_(), y)
    assert same.abs().max() < 1e-6, 'KL(p||p) != 0'
    v = mod.auxiliary('prediction', h, zc, zg, y); assert (v >= -1e-7).all(), 'negative KL'
    with torch.no_grad():
        lc = h(F.layer_norm(zc, (1280,))).float(); lg = h(F.layer_norm(zg, (1280,))).float()
        pc, pg = lc.softmax(1), lg.softmax(1)
        fwd = (pc * (pc.log() - pg.log())).sum(1); rev = (pg * (pg.log() - pc.log())).sum(1)
    assert torch.allclose(v.detach(), fwd, atol=1e-5), 'not KL(p_clean || p_grey)'
    assert not torch.allclose(fwd, rev, atol=1e-4), 'fixture cannot distinguish directions'

def check_teacher_detached_student_gradients(mod):
    for kind in ('supervised', 'embedding', 'prediction', 'augmentation', 'combined'):
        h = _h(mod); y = torch.arange(6) % 10; zc, zg = _z(6, 1), _z(6, 2)
        v = mod.auxiliary(kind, h, zc, zg, y).mean()
        dc, dg = torch.autograd.grad(v, (zc, zg), allow_unused=True, retain_graph=True)
        assert dc is None or dc.abs().max() == 0, f'{kind}: gradient reaches the clean/teacher input'
        assert dg is not None and torch.isfinite(dg).all() and dg.abs().sum() > 0, f'{kind}: student gradient missing or non-finite'
    # head parameters receive gradient only from the student branch of the KL
    h = _h(mod); zc, zg = _z(6, 1), _z(6, 2); y = torch.zeros(6, dtype=torch.long)
    v = mod.auxiliary('prediction', h, zc, zg, y).sum(); gv = torch.autograd.grad(v, list(h.parameters()), allow_unused=True)
    with torch.no_grad(): t = mod.deterministic_logits(h, zc).float().softmax(1)
    ref = (t * (t.log() - mod.deterministic_logits(h, zg).float().log_softmax(1))).sum()
    gr = torch.autograd.grad(ref, list(h.parameters()), allow_unused=True)
    for a, b in zip(gv, gr):
        if a is None or b is None: assert (a is None) == (b is None) or (a if a is not None else b).abs().max() == 0, 'teacher sends head gradient'
        else: assert torch.allclose(a, b, atol=1e-6), 'teacher branch contributes head gradient'

def check_large_logits_finite(mod):
    h = _h(mod); y = torch.zeros(6, dtype=torch.long); zc, zg = _z(6, 1, 1e4), _z(6, 2, 1e4)
    for kind in ('supervised', 'embedding', 'prediction'):
        v = mod.auxiliary(kind, h, zc, zg, y).sum(); g, = torch.autograd.grad(v, zg)
        assert torch.isfinite(v) and torch.isfinite(g).all(), f'{kind} not finite for large activations'

def check_supervised_and_deterministic_head(mod):
    h = _h(mod).train(); y = torch.tensor([2, 3, 5, 6, 0, 9]); zc, zg = _z(6, 1), _z(6, 2)
    det = mod.deterministic_logits(h, zg); h2 = _h(mod).eval()
    assert torch.allclose(det, h2(F.layer_norm(zg, (1280,))), atol=1e-6), 'deterministic logits != eval-mode head'
    assert torch.allclose(mod.auxiliary('supervised', h, zc, zg, y), F.cross_entropy(det.float(), y, reduction='none'), atol=1e-6), 'supervised aux != CE(grey, source label)'

def check_temperature_is_one(mod):
    """No temperature parameter exists; the KL must equal the T=1 formula (documented in the protocol)."""
    src = H.SRC.read_text(); assert 'temperature' not in src.lower() and '/T' not in src, 'temperature appeared: extend tests (T^2 scaling)'

# ---------------------------------------------------------------- metric contract
def check_explicit_ten_class_macro(mod):
    y = np.zeros(5, int); p = np.eye(10)[y]; s = mod.stats(y, p)
    assert abs(s['macro_f1'] - .1) < 1e-12 and abs(s['weighted_f1'] - 1.) < 1e-12, 'explicit 10-class macro contract violated'
    y = np.array([0, 1, 2, 3]); q = np.eye(10)[[0, 1, 2, 4]]; s = mod.stats(y, q)
    assert abs(s['macro_f1'] - 3 / 10) < 1e-12, 'absent classes must count as F1=0 over 10 labels'

# ---------------------------------------------------------------- real training loop (harness)
@lru_cache(maxsize=None)
def _run(mod_id, kind, lam, budget='epochs'):
    return H.run(_MODS[mod_id], kind, lam, budget=budget)
_MODS = {}
def runs(mod, kind, lam, budget='epochs'):
    _MODS[id(mod)] = mod; return _run(id(mod), kind, lam, budget)

def check_pairs_file_scope(mod):
    d, p = mod.data()
    assert p.fold.isin([1, 2, 3, 4]).all(), 'fold 0 pair'
    assert (p.clean_fold == p.grey_fold).all() and (p.fold == p.clean_fold).all(), 'cross-fold pair'
    assert p.status.eq('eligible').all() and p.grey_id.is_unique, 'non-eligible or duplicated grey'
    assert not set(p.group) & {125, 279, 875}, 'conflicting clean group used for pairs'
    man = d.set_index('id'); assert set(p.clean_id) <= set(d.id), 'source not conservative-clean development image'

def check_no_evaluation_or_crossfold_exposure(mod):
    for kind in ('prediction', 'supervised'):
        r = runs(mod, kind, .3); d, p = r['d'], r['p']; va = set(np.flatnonzero(d.fold.to_numpy() == 4))
        used_clean = np.concatenate(r['clean']); used_pairs = np.concatenate(r['grey']) if r['grey'] else np.array([], int)
        assert not set(used_clean) & va, f'{kind}: evaluation clean image optimised'
        assert len(used_pairs) > 0, f'{kind}: no pairs used'
        pu = p.iloc[used_pairs]
        assert (pu.fold != 4).all() and (pu.clean_fold == pu.grey_fold).all(), f'{kind}: evaluation or cross-fold pair optimised'
        assert set(pu.clean_id) <= set(d.iloc[sorted(set(used_clean))].id), f'{kind}: pair source outside training subset'
        assert not set(pu.group) & set(d.iloc[sorted(va)].group), f'{kind}: pair group shared with evaluation'

def check_pair_alignment_and_group_weighting(mod):
    """Every grey row optimised in an update must have its clean source in that update's batch;
    per epoch, each training source group contributes exactly one copy; multi-copy groups cycle."""
    p = mod.data()[1]
    H.CALLS.clear(); rr = H.run(mod, 'prediction', .3); steps = rr['cfg']['updates_per_schedule_epoch']
    upd = -1; rows = []
    for x, ii, v in H.CALLS:
        if x == 'clean' and v == 0: upd += 1; batch = set(rr['d'].id.iloc[ii])
        elif x == 'grey':
            for row in ii: assert p.clean_id.iloc[row] in batch, 'paired grey without its clean source in the batch'; rows.append((upd, row))
    ep = {}
    for u, row in rows: ep.setdefault(u // steps, []).append(int(p.group.iloc[row]))
    groups = set(p[(p.fold != 4) & p.clean_id.isin(set(rr['d'].id.iloc[np.concatenate(rr['clean'])]))].group)
    for e, gs in ep.items():
        assert len(gs) == len(set(gs)), f'epoch {e}: a duplicate group contributed more than one grey copy'
        assert set(gs) == groups, f'epoch {e}: not every training source group contributed exactly once'
    multi = p[p.group.isin(groups)].groupby('group').size(); mg = multi[multi > 1].index
    if len(mg):
        copies = {g: set() for g in mg}
        for u, row in rows:
            g = int(p.group.iloc[row])
            if g in copies: copies[g].add(row)
        assert all(len(v) > 1 for v in copies.values()), 'multi-copy groups do not cycle their copies'

def check_clean_exposure_matched(mod):
    a = runs(mod, 'clean', 0.); b = runs(mod, 'prediction', .3); c = runs(mod, 'embedding', .3)
    for x, n in ((b, 'prediction'), (c, 'embedding')):
        assert len(a['clean']) == len(x['clean']) and all(np.array_equal(u, v) for u, v in zip(a['clean'], x['clean'])), f'clean exposure differs for {n}'
        assert a['cfg']['updates'] == x['cfg']['updates'], 'optimizer-update budget differs'
    assert not a['grey'], 'clean control used grey images'

def check_normalisation_and_weighting(mod):
    for kind, lam in (('prediction', .3), ('embedding', 1.), ('supervised', .3)):
        h = runs(mod, kind, lam)['hist']
        assert np.allclose(h.weighted_aux, lam * h.normalized_aux, rtol=1e-6, atol=1e-9), f'{kind}: weighted != lambda * normalised'
        assert np.allclose(h.normalized_aux, h.raw_aux_per_pair, rtol=1e-3, atol=1e-6), f'{kind}: per-update normalisation is not a per-pair mean over the epoch'
        gap = (h.total_loss - (h.clean_ce + h.weighted_aux)).abs(); scale = (h.normalized_aux - h.weighted_aux).abs() + 1e-9
        assert (gap < .25 * scale).all() or lam == 1., f'{kind}: total loss is not CE + lambda * auxiliary'

def check_augmentation_control(mod):
    r = runs(mod, 'augmentation', .3); d = r['d']
    assert not r['grey'], 'augmentation control used grey images'
    assert r['aug'], 'augmentation control used no second view'
    H.CALLS.clear(); H.run(mod, 'augmentation', .3); last = None
    for x, ii, v in H.CALLS:
        if x == 'clean' and v == 0: last = set(ii)
        elif x == 'clean' and v == 1: assert set(ii) <= last, 'augmented view not from the same clean batch'
