"""Equivalence regression tests: implementation under test vs golden fixtures from the research code.

Select the implementation with AN2DL_IMPL (module name importable from this directory):
  AN2DL_IMPL=impl_research  (default; self-check of fixtures and research code)
  AN2DL_IMPL=impl_package   (future consolidated package adapter, same API as impl_research)
AN2DL_FAST=1 skips the two pretrained-CNN tests (EfficientNet forward and Dell 3-checkpoint replay).

Run from the main repository root, CPU only (stdlib unittest; pytest is not installed):
  OMP_NUM_THREADS=2 nice -n 19 uv run --locked --no-sync python -m unittest discover -s tmp/claude-independent-review/equivalence -p 'test_*.py' -v
"""
import os, sys, json, hashlib, importlib, shutil, tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd, torch
torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); GOLD = HERE/'golden'
IMPL = importlib.import_module(os.environ.get('AN2DL_IMPL', 'impl_research'))
FAST = os.environ.get('AN2DL_FAST') == '1'
MAN = json.loads((GOLD/'MANIFEST.json').read_text())
PC = [f'p{i}' for i in range(10)]
def npz(name): return np.load(GOLD/name, allow_pickle=False)
def close(t, a, b, atol, rtol=0.): t.assertTrue(np.allclose(a, b, atol=atol, rtol=rtol), f'max abs diff {np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))} > {atol}')

class T0Fixtures(unittest.TestCase):
    def test_fixture_hashes(self):
        for rel, h in MAN['fixtures'].items():
            if rel == 'MANIFEST.json' or rel.startswith('bootstrap_run/'): continue
            self.assertEqual(hashlib.sha256((GOLD/rel).read_bytes()).hexdigest(), h, rel)
    def test_research_cross_checks_recorded(self):
        c = MAN['cross_checks']
        for k in ('efficientnet_research_eq_inference_loader', 'dinov2_research_eq_final_adapter', 'efficientnet_tail_prefix_eq_full_maxabs'): self.assertEqual(c[k], 0.0, k)
        self.assertLess(c['x58_ckpt_cpu_vs_recorded_ordinary_maxabs'], 1e-5); self.assertLess(c['dell_ckpt_cpu_vs_recorded_seed_mean_oof_maxabs'], 2e-4)
        self.assertLess(c['hp_c4_prob_aggregate_eq_hp2_oof_fold4_maxabs'], 1e-6); self.assertTrue(c['dell_final_eq_research_12'] and c['hp_adapter_eq_research'] and c['synthetic_submission_valid'])

class T1Preprocessing(unittest.TestCase):
    g = npz('preprocessing.npz'); ids = [str(i) for i in g['ids']]
    def test_efficientnet_224_half(self): close(self, IMPL.preprocess_efficientnet(self.ids), self.g['efficientnet'], 1e-6)
    def test_efficientnet_inference_loader(self): close(self, IMPL.preprocess_efficientnet_inference(self.ids), self.g['efficientnet'], 1e-6)
    def test_dinov2_224_imagenet(self): close(self, IMPL.preprocess_dinov2(self.ids), self.g['dinov2'], 1e-6)
    def test_dinov2_adapter(self): close(self, IMPL.preprocess_dinov2_adapter(self.ids), self.g['dinov2'], 1e-6)
    def test_x58_noise_asinh_128(self): close(self, IMPL.preprocess_x58(self.ids), self.g['x58'], 1e-6)

class T2Symmetry(unittest.TestCase):
    g = npz('symmetry.npz'); x = torch.from_numpy(g['x'])
    def test_dell_views_exact(self):
        for v in range(8): self.assertTrue(np.array_equal(IMPL.d4_view(self.x, v).numpy(), self.g['dell_views'][v]), v)
    def test_x58_dihedral_exact(self):
        got = [IMPL.x58_dihedral(self.x, k, f).numpy() for f in (False, True) for k in range(4)]
        for i in range(8): self.assertTrue(np.array_equal(got[i], self.g['x58_dihedral'][i]), i)
    def test_group_properties(self):
        imgs = [IMPL.d4_view(self.x, v) for v in range(8)]; key = [tuple(i.flatten().tolist()) for i in imgs]
        self.assertEqual(len(set(key)), 8); self.assertTrue(torch.equal(imgs[0], self.x))
        for a in range(8):
            for b in range(8): self.assertIn(tuple(IMPL.d4_view(IMPL.d4_view(self.x, a), b).flatten().tolist()), set(key))
        for a in range(4):
            for b in range(4): self.assertIn(tuple(IMPL.d4_view(IMPL.d4_view(self.x, a), b).flatten().tolist()), set(key[:4]))
    def test_orbit_average_invariance(self):
        torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.Flatten(), torch.nn.Linear(4 * 64, 10)).eval()
        with torch.no_grad():
            f = lambda z: torch.stack([net(IMPL.d4_view(z, v)).softmax(1) for v in range(8)]).mean(0); base = f(self.x)
            for gg in range(8): close(self, f(IMPL.d4_view(self.x, gg)), base, 1e-6)

class T3Architectures(unittest.TestCase):
    g = npz('architectures_x58.npz')
    def test_x58_logits(self):
        for name, ctor in IMPL.x58_models().items():
            m = ctor(); sd = {k.split('__sd__', 1)[1]: torch.from_numpy(self.g[k]) for k in self.g.files if k.startswith(name + '__sd__')}
            m.load_state_dict(sd, strict=True); m.eval()
            with torch.no_grad(): y = m(torch.from_numpy(self.g[f'{name}_input'])).numpy()
            close(self, y, self.g[f'{name}_logits'], 1e-5)
    def test_x58_parameter_counts(self):
        self.assertEqual(sum(p.numel() for p in IMPL.x58_models()['multiview']().parameters()), 584170)
    @unittest.skipIf(FAST, 'AN2DL_FAST')
    def test_efficientnet_prefix_tail(self):
        g = npz('architecture_efficientnet.npz'); z, pooled, full = IMPL.efficientnet_decomposition([str(i) for i in g['ids']])
        close(self, z, g['prefix'], 1e-4, 1e-4); close(self, pooled, g['pooled'], 1e-4, 1e-4); close(self, pooled, full, 1e-5)

class T4Checkpoints(unittest.TestCase):
    g = npz('checkpoints.npz')
    def test_x58_checkpoint_restore(self):
        q = IMPL.x58_checkpoint_predict([str(i) for i in self.g['x58_ids']]); close(self, q, self.g['x58_probs'], 1e-5); close(self, q, self.g['x58_recorded'], 1e-5)
    @unittest.skipIf(FAST, 'AN2DL_FAST')
    def test_dell_three_seed_d4_restore(self):
        q, each = IMPL.dell_fold4_ensemble_predict([str(i) for i in self.g['dell_ids']])
        close(self, q, self.g['dell_probs'], 1e-5); close(self, each, self.g['dell_per_seed'], 1e-5); close(self, q, self.g['dell_recorded'], 2e-4)
        close(self, each.mean(0), q, 1e-6)

class T5Schedules(unittest.TestCase):
    g = npz('schedules.npz')
    def test_dell(self):
        close(self, [IMPL.dell_lr_factor(e) for e in range(1, 13)], self.g['dell_final'], 1e-12)
        close(self, [IMPL.dell_lr_factor_research(e, 20) for e in range(1, 21)], self.g['dell_research_20'], 1e-12)
    def test_hp(self):
        w, t = map(int, self.g['hp_warm_total'])
        close(self, [IMPL.hp_lr_scale(s, w, t) for s in range(t + 5)], self.g['hp_scale'], 1e-12)
        close(self, IMPL.lambdalr_sequence(lambda s: IMPL.hp_lr_scale(s, w, t), 3e-5, t), self.g['hp_lambdalr_lr'], 1e-18)
    def test_x58(self):
        t, w = map(int, self.g['x58_total_warm'])
        close(self, [IMPL.x58_lr_at(s, t, w) for s in range(t)], self.g['x58_lr_at'], 1e-12)
        close(self, IMPL.lambdalr_sequence(lambda s: IMPL.x58_lr_at(s, t, w), .002, t), self.g['x58_lambdalr_lr'], 1e-15)

class T6Metrics(unittest.TestCase):
    met = json.loads((GOLD/'metrics.json').read_text())
    @classmethod
    def setUpClass(cls):
        W4 = IMPL.WT/'outputs/runs/dell/wave4/oof_v1'; cls.P = {}
        for n in ('hp2', 'dell', 'hp_dell_70'):
            f = pd.read_csv(W4/f'{n}.csv').sort_values('id').reset_index(drop=True); cls.P[n] = f[PC].to_numpy(float); cls.frame = f
        cls.y = cls.frame.label.to_numpy()
    def test_weighted_macro_accuracy(self):
        for n, p in self.P.items():
            s = IMPL.score(self.y, p)
            for k in ('weighted_f1', 'macro_f1', 'accuracy'): self.assertAlmostEqual(s[k], self.met[n][k], places=12)
    def test_macro_with_absent_class(self):
        rng = np.random.default_rng(0); ys = rng.integers(0, 9, 200); ps = rng.dirichlet(np.ones(10), 200); ps[:, 9] = 0; ps /= ps.sum(1, keepdims=True)  # class 9 absent from labels AND predictions
        g = self.met['synthetic_class9_absent_in_y']; s = IMPL.score(ys, ps)
        self.assertAlmostEqual(s['macro_f1'], g['research_score']['macro_f1'], places=12)
        self.assertAlmostEqual(IMPL.macro_f1_final_inference(ys, ps.argmax(1)), g['final_inference_macro'], places=12)
    def test_calibration(self):
        f = self.frame.copy(); f['label'] = self.y; c = IMPL.calibration_metrics(f[['id', 'label', 'group', 'fold']], self.P['hp2'])
        for k, v in self.met['calibration_hp2'].items(): self.assertAlmostEqual(c[k], v, places=10, msg=k)

class T7Bootstrap(unittest.TestCase):
    def test_group_bootstrap_reproducible(self):
        W4 = IMPL.WT/'outputs/runs/dell/wave4/oof_v1'
        hp = pd.read_csv(W4/'hp2.csv').sort_values('id').reset_index(drop=True); de = pd.read_csv(W4/'dell.csv').sort_values('id').reset_index(drop=True)
        d = hp[['id', 'label', 'group', 'fold']]; tmp = Path(tempfile.mkdtemp(dir=HERE))
        try:
            got = IMPL.group_bootstrap(tmp/'run', d, dict(hp2=hp[PC].to_numpy(float), dell=de[PC].to_numpy(float)), dict(hp2=['hp2'], dell=['dell'], mix=['hp2', 'dell']), 200, [('hp2', 'mix'), ('dell', 'hp2')])
        finally: shutil.rmtree(tmp)
        ref = pd.read_csv(GOLD/'bootstrap.csv'); self.assertEqual(list(got.a), list(ref.a))
        close(self, got[['delta', 'low', 'high']].to_numpy(), ref[['delta', 'low', 'high']].to_numpy(), 1e-12)

class T8Aggregation(unittest.TestCase):
    g = npz('aggregation.npz')
    def test_hp_modes(self):
        for m in ('single', 'prob', 'logit'): close(self, IMPL.hp_aggregate(self.g['hp_c4_logits'], m), self.g[f'hp_{m}'], 1e-7)
        self.assertGreater(np.abs(self.g['hp_prob'] - self.g['hp_logit']).max(), 0)  # prob vs logit averaging differ
    def test_weighted_fusion(self):
        W4 = IMPL.WT/'outputs/runs/dell/wave4/oof_v1'
        P = [pd.read_csv(W4/f'{n}.csv').sort_values('id')[PC].to_numpy(float) for n in ('hp2', 'dell')]
        close(self, IMPL.weighted_fusion(P, [.7, .3]), self.g['fusion_70_30'], 1e-15)

class T9Submission(unittest.TestCase):
    def test_bytes_identical(self):
        c, v = IMPL.contract(); t = c.template(); P = np.random.default_rng(1).dirichlet(np.ones(10), len(t)); tmp = Path(tempfile.mkdtemp(dir=HERE))
        try:
            IMPL.write_submission(t.id, P, tmp/'s.csv'); self.assertEqual((tmp/'s.csv').read_bytes(), (GOLD/'submission_synthetic.csv').read_bytes())
            self.assertTrue(v.validate(tmp/'s.csv', GOLD/'probabilities_synthetic.csv')['valid'])
            s = pd.read_csv(tmp/'s.csv')
            for name, bad in dict(reordered=s.iloc[::-1], missing=s.iloc[:-1], label10=s.assign(label=s.label.where(s.index > 0, 10)), floats=s.assign(label=s.label.astype(float))).items():
                bad.to_csv(tmp/f'{name}.csv', index=False)
                with self.assertRaises(ValueError, msg=name): v.validate(tmp/f'{name}.csv')
        finally: shutil.rmtree(tmp)

if __name__ == '__main__': unittest.main(verbosity=2)
