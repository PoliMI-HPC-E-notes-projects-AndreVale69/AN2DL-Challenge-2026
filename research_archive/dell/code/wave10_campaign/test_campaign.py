"""CPU/synthetic qualification for campaign invariants (no image or XPU access)."""
from contextlib import ExitStack
from datetime import datetime
import fcntl
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import controller
from analysis import aligned, decide
from contracts import complete, sha, validate_completion, write
from models import (GroupClassifier, HaarClassifier, PolarBranch, action, center,
                    group_action, haar, paired_objective, product, specialist_probabilities)
import worker


class ModelTests(unittest.TestCase):
    def test_haar_reference_and_gradient(self):
        rng = torch.Generator().manual_seed(42)
        x = torch.randn(2, 3, 14, 14, dtype=torch.double, generator=rng, requires_grad=True)
        patches = x.unfold(-2, 2, 2).unfold(-2, 2, 2).reshape(2, 3, 7, 7, 4)
        matrix = x.new_tensor([[1, 1, 1, 1], [1, -1, 1, -1],
                               [1, 1, -1, -1], [1, -1, -1, 1]]) / 2
        actual = torch.stack(haar(x), -1)
        torch.testing.assert_close(actual, patches @ matrix.T)
        torch.testing.assert_close(actual.square().sum(), x.square().sum())
        actual.square().sum().backward()
        torch.testing.assert_close(x.grad, 2*x.detach())

    def test_scratch_variants_backward(self):
        x = torch.rand(2, 3, 128, 128)
        for net in (HaarClassifier(), HaarClassifier(2), HaarClassifier(noise=True),
                    GroupClassifier(hybrid=True)):
            z = net(x)
            self.assertEqual(tuple(z.shape), (2, 10))
            z.square().mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))

    def test_exact_d4_intermediate_and_final(self):
        g = torch.Generator().manual_seed(12)
        x = torch.randn(1, 3, 64, 64, generator=g)
        net = GroupClassifier().eval()
        with torch.no_grad():
            ref = net.features(x)
            output = net(x)
            for i in range(8):
                for j in range(8):
                    self.assertTrue(torch.equal(action(action(x, j), i), action(x, product(i, j))))
                for got, previous in zip(net.features(action(x, i)), ref, strict=True):
                    torch.testing.assert_close(got, group_action(previous, i), atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(net(action(x, i)), output)
            rec = {}
            worker.group_probe(net, x, rec)
            self.assertLess(rec['intermediate_equivariance_max_relative'], 2e-5)

    def test_generic_group_kernel_autograd_and_interpolation(self):
        torch.manual_seed(42)
        net = GroupClassifier(rotations=8)
        x = torch.rand(1, 3, 32, 32)
        y = net(x)
        self.assertEqual(net.features(x)[-1].shape[2], 16)
        y.sum().backward()
        self.assertTrue(torch.isfinite(net.group.weight.grad).all())
        records = {}
        with torch.no_grad():
            try:
                worker.group_probe(net.eval(), x, records)
            except ValueError:
                pass
        self.assertTrue(0 < records['intermediate_equivariance_max_relative'] < 2)
        # D8 element 2 is exactly a 90 degree rotation.
        self.assertTrue(torch.equal(action(x, 2, 8), action(x, 1)))

    def test_polar_centroid_and_circular_padding(self):
        x = torch.zeros(1, 3, 65, 65)
        x[:, :, 26, 41] = 1
        torch.testing.assert_close(center(x)[0], torch.tensor([9/32, -6/32]))
        torch.testing.assert_close(center(action(x, 1))[0], torch.tensor([-6/32, -9/32]))
        branch = PolarBranch()
        padded = branch.pad(x)
        torch.testing.assert_close(padded[:, :, 1:-1, 0], x[..., -1])
        image = torch.rand(2, 3, 64, 64)
        branch(image).sum().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in branch.parameters()))

    def test_paired_loss(self):
        a = torch.tensor([[0., 1.], [2., -1.]], requires_grad=True)
        b = -a.detach().clone().requires_grad_()
        y = torch.tensor([1, 0])
        self.assertAlmostEqual(float(paired_objective(a, a, y, .5).detach()),
                               float(torch.nn.functional.cross_entropy(a, y).detach()), places=7)
        self.assertGreater(paired_objective(a, b, y, .5).item(),
                           paired_objective(a, b, y, 0).item())
        paired_objective(a, b, y, .5).backward()
        self.assertTrue(a.grad.isfinite().all())


class DataTests(unittest.TestCase):
    def test_photo_rng_and_evaluation_determinism(self):
        a = np.broadcast_to(np.array([17, 51, 97], np.uint8), (128, 16, 16, 3)).copy()
        b = worker.augment(a, 'A3', np.random.default_rng(10042))
        self.assertTrue(35 < np.all(a == b, axis=(1, 2, 3)).sum() < 90)
        self.assertTrue(np.array_equal(np.sort(a, axis=-1), np.sort(b, axis=-1)))
        for key in ('A4', 'A5', 'A6'):
            np.testing.assert_array_equal(worker.augment(a, key, np.random.default_rng(42)),
                                          worker.augment(a, key, np.random.default_rng(42)))
        for key in ('mixture_A', 'noise_8', 'perm_BRG', 'grayscale', 'hue_+0.15'):
            one = worker.condition(a[0], 'train_00017', key)
            two = worker.condition(a[0], 'train_00017', key)
            np.testing.assert_array_equal(one, two)
        self.assertTrue(np.equal(a[0, 0, 0], [17, 51, 97]).all())

    def test_probability_and_specialist_contract(self):
        logits = np.arange(60).reshape(2, 3, 10) / 10.
        p = worker.average(logits)
        np.testing.assert_allclose(p.sum(1), 1)
        base = np.full((3, 10), .02)
        base[:, [0, 6, 7]] = [.15, .23, .48]
        base[1, [2, 7]] = base[1, [7, 2]]
        spec = np.broadcast_to([.8, .1, .1], (3, 3))
        updated = specialist_probabilities(base, spec)
        np.testing.assert_array_equal(updated[:, [1, 2, 3, 4, 5, 8, 9]], base[:, [1, 2, 3, 4, 5, 8, 9]])
        np.testing.assert_allclose(updated.sum(1), 1)
        np.testing.assert_array_equal(updated[1], base[1])
        self.assertFalse(np.array_equal(updated[0], base[0]))
        with self.assertRaises(ValueError):
            specialist_probabilities(base, spec / 2)

    def test_permutation_inverse_and_abstention(self):
        original = np.broadcast_to([11, 55, 122], (6, 256, 256, 3)).astype(np.uint8).copy()
        orders = worker.ORDERS
        permuted = np.stack([worker.T.permute(a, order) for a, order in zip(original, orders, strict=True)])
        class Predictor:
            def predict_proba(self, features):
                out = np.eye(6)
                out[-1] = [0, 0, 0, 0, .4, .6]
                return out
        actual, pred, accepted, _ = worker.correction(permuted, Predictor())
        self.assertEqual(pred.tolist(), list(range(6)))
        np.testing.assert_array_equal(actual[:-1], original[:-1])
        np.testing.assert_array_equal(actual[-1], permuted[-1])
        self.assertFalse(accepted[-1])

    def test_id_and_group_alignment(self):
        m = pd.DataFrame({'id': ['a', 'b'], 'label': [0, 7], 'fold': [1, 4], 'group': [31, 32]})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'p.csv'
            x = m.copy()
            for k in range(10):
                x[f'p{k}'] = .1
            x.iloc[::-1].to_csv(p, index=False)
            np.testing.assert_allclose(aligned(p, m), .1)
            x.assign(group=[99, 32]).to_csv(p, index=False)
            with self.assertRaises(AssertionError):
                aligned(p, m)
            columns = list(x)
            columns[-1], columns[-2] = columns[-2], columns[-1]
            x[columns].to_csv(p, index=False)
            with self.assertRaises(ValueError):
                aligned(p, m)
        worker.assert_group_split(m[:1], m[1:])
        with self.assertRaises(ValueError):
            worker.assert_group_split(m[:1], m[1:].assign(group=31))


class ControllerTests(unittest.TestCase):
    def test_lock_inode_deadline_and_busy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'lock'
            path.write_text('persist')
            start = Path(tmp) / 'started_at.txt'
            start.write_text('2026-11-28T13:25:27+01:00\n')
            self.assertEqual(controller.deadline_from(start),
                             datetime.fromisoformat('2026-11-29T05:25:27+01:00'))
            with controller.exclusive(path) as lock:
                inode = path.stat().st_ino
                with self.assertRaises(BlockingIOError), controller.exclusive(path):
                    self.fail('second lock acquired')
                # A child sees the same locked file description if the controller dies.
                cmd = [sys.executable, '-B', '-c',
                       'import os,sys; assert os.fstat(int(sys.argv[1])).st_ino==int(sys.argv[2])',
                       str(lock.fileno()), str(inode)]
                result = controller.invoke(cmd, Path(tmp) / 'log', lock.fileno(), 5)
                self.assertEqual(result, 0)
                with self.assertRaises(subprocess.TimeoutExpired):
                    controller.invoke([sys.executable, '-c', 'import time; time.sleep(60)'],
                                      Path(tmp) / 'timeout.log', lock.fileno(), .1)
            self.assertEqual(path.read_text(), 'persist')
            self.assertEqual(path.stat().st_ino, inode)

    def test_artifacts_and_request_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / 'config.json'
            frozen = {'seed': 42, 'epoch': 12}
            controller.immutable_json(cfg, frozen)
            controller.immutable_json(cfg, frozen)
            with self.assertRaises(ValueError):
                controller.immutable_json(cfg, {'seed': 43})
            partial = root / 'last.pt'
            partial.write_bytes(b'partial')
            (root / 'final.pt').write_bytes(b'finished')
            complete(root)
            report = validate_completion(root, ['config.json', 'last.pt', 'final.pt'], expected=frozen)
            self.assertEqual(report['files']['last.pt'], sha(partial))
            self.assertEqual(report['checkpoint_sha256'], sha(root / 'final.pt'))
            partial.write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                validate_completion(root, ['config.json', 'last.pt', 'final.pt'])

    def test_resume_replays_same_cpu_training(self):
        def tiny_net():
            torch.manual_seed(42)
            return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 10))

        data = pd.DataFrame({'id': [f'a{k}' for k in range(35)], 'label': np.arange(35) % 10})
        pixels = np.random.default_rng(42).integers(0, 255, (len(data), 2, 2, 3), dtype=np.uint8)
        config = {'epochs': 4}
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            full, resumed = root / 'full', root / 'resumed'
            full.mkdir()
            resumed.mkdir()
            stack.enter_context(patch.object(worker, 'DEVICE', 'cpu'))
            stack.enter_context(patch.object(worker, 'images', return_value=pixels))
            stack.enter_context(patch.object(worker, 'resized', side_effect=lambda a, size: a))
            stack.enter_context(patch.object(worker, 'guard'))
            for name in ('reset_peak_memory_stats', 'synchronize', 'set_rng_state'):
                stack.enter_context(patch.object(torch.xpu, name))
            stack.enter_context(patch.object(torch.xpu, 'get_rng_state', return_value=torch.get_rng_state()))
            stack.enter_context(patch.object(torch.xpu, 'max_memory_allocated', return_value=0))
            worker.fit(tiny_net(), 'B', data, config, full, False)
            interruption = patch.object(worker, 'guard', side_effect=[None, None, KeyboardInterrupt()])
            with interruption, self.assertRaises(KeyboardInterrupt):
                worker.fit(tiny_net(), 'B', data, config, resumed, False)
            last = torch.load(resumed / 'last.pt', weights_only=True)
            self.assertEqual(last['epoch'], 2)
            worker.fit(tiny_net(), 'B', data, config, resumed, False)
            checks = [torch.load(run / 'final.pt', weights_only=True) for run in (full, resumed)]
            for name, weight in checks[0]['model'].items():
                torch.testing.assert_close(weight, checks[1]['model'][name], atol=0, rtol=0)
            digest = sha(resumed / 'final.pt')
            worker.fit(tiny_net(), 'B', data, config, resumed, False)
            self.assertEqual(sha(resumed / 'final.pt'), digest)

    def test_frozen_gate_thresholds(self):
        def metrics(f1, macro=.8, count=20):
            return {'weighted_f1': f1, 'macro_f1': macro, 'targeted_confusions': {'total': count}}
        clean = {'ensemble': metrics(.803, .8, 18), 'R': metrics(.8),
                 'candidate': metrics(.81), 'control': metrics(.8),
                 'candidate_minus_control': {'delta': .01}}
        from contracts import ROBUST
        d = {k: {'candidate': metrics(.815), 'control': metrics(.8),
                 'ensemble': metrics(.814), 'R': metrics(.8)} for k in ROBUST}
        d['clean_d4'] = clean
        self.assertEqual(set(decide('A3', d)['passed']), {'ensemble', 'standalone', 'robustness', 'morphology'})
        self.assertEqual(set(decide('B', d)['passed']), {'ensemble', 'morphology'})


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
