import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import worker
from controller import PHASE3, PHASE4, PHASE5
from core import PC, completed, read, sha, write
from diagnostics import NormalizeD4, equivariance, group_index_probe, matched, old_models, ordinary
from ensemble import analyze, fixed_mix
from final_recipe import SCOPES, authorized
from model import Foundation
from robust import ORDERS, inverse, outputs, permute, portable_fit, softmax, features, posterior_features
from spatial import Multiscale, CartesianPolar, robust_center


def backbone():
    import timm
    return timm.create_model("convnext_tiny", pretrained=False, num_classes=0, depths=(1, 1, 1, 1),
                             dims=(8, 16, 32, 64))


class CampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_spatial_and_v2_schedule(self):
        torch.manual_seed(1)
        x = torch.rand(2, 3, 32, 32)
        for name, recipe in (PHASE3 | PHASE4).items():
            with self.subTest(arm=name):
                cls = {None: Foundation, "polar": CartesianPolar, "multiscale": Multiscale}[recipe.get("type")]
                net = cls(recipe, backbone())
                net(x).square().mean().backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                    for p in net.parameters() if p.requires_grad))
        center = robust_center(torch.ones(3, 3, 32, 32))
        torch.testing.assert_close(center, torch.zeros_like(center))
        net = Foundation(PHASE5["V2_progressive"], backbone())
        for epoch, depth in ((0, 1), (4, 2), (8, 3)):
            net.configure(epoch)
            self.assertEqual(sum(any(p.requires_grad for p in z.parameters()) for z in net.stages), depth)

    def test_six_orders_portable_and_view_policies(self):
        rng = np.random.default_rng(2)
        a = rng.integers(0, 255, size=(4, 256, 256, 3), dtype=np.uint8)
        model = portable_fit(a)
        np.testing.assert_allclose(posterior_features(np.stack([features(x) for x in a]), model).sum(1), 1.)
        bank = softmax(rng.normal(size=(4, 6, 8, 10)))
        for i, order in enumerate(ORDERS):
            np.testing.assert_array_equal(permute(permute(a, order), inverse(order)), a)
            post = np.broadcast_to(np.eye(6)[i], (4, 6))
            answer = outputs(bank, post, order)
            np.testing.assert_allclose(answer["hard_d4"], bank[:, 0].mean(1))
            np.testing.assert_allclose(answer["soft_identity"], bank[:, 0, 0])
            flat = outputs(bank, np.full((4, 6), 1/6), order)
            np.testing.assert_allclose(flat["hard_d4"], flat["original_d4"])
            np.testing.assert_allclose(flat["soft_d4"], bank.mean((1, 2)))
            np.testing.assert_allclose(flat["soft_conf_tta"].sum(1), 1.)

    def test_epoch_resume_reproduces_ema_and_restartable_evaluation(self):
        import pandas as pd
        from core import historical
        extract, _ = historical()
        small = SimpleNamespace(d4=extract.d4, FG=SimpleNamespace(crop_resize=lambda image, _: image),
                                T=extract.T, spec=extract.spec)
        rng = np.random.default_rng(5)
        pixels = rng.integers(0, 255, size=(8, 32, 32, 3), dtype=np.uint8)
        train = pd.DataFrame(dict(id=[f"t{i}" for i in range(8)], label=np.arange(8),
                                  fold=np.ones(8, dtype=int), group=np.arange(8)))
        val = pd.DataFrame(dict(id=["a", "b"], label=[0, 1], fold=[4, 4], group=[10, 11]))
        recipe = dict(depth=2, average="ema")
        def factory(r):
            return Foundation(r, backbone())
        original_step = worker.finite_step
        hit = 0

        def interrupted(*args, **kwargs):
            nonlocal hit
            hit += 1
            if hit == 3:
                raise KeyboardInterrupt
            return original_step(*args, **kwargs)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            clean, resume = path/"clean", path/"resume"
            expected = ["config.json", "final.pt", "fit_digest.json", "history.json", "evaluation.json", "training_membership.csv",
                        "evaluation_membership.csv", "clean_d4.csv"]
            for out in (clean, resume):
                write(out/"config.json", recipe)
                worker.immutable_csv(out/"training_membership.csv", train)
                worker.immutable_csv(out/"evaluation_membership.csv", val)
            with patch.multiple(worker, BATCH=4, EPOCHS=3, CONDITIONS=("clean_d4",)), \
                 patch.object(worker, "read_images", return_value=pixels[:2]):
                run = lambda out: worker.fit(factory, recipe, recipe, train, val, pixels, out, "cpu", small)
                run(clean)
                with patch.object(worker, "finite_step", side_effect=interrupted):
                    with self.assertRaises(KeyboardInterrupt):
                        run(resume)
                self.assertEqual(len(torch.load(resume/"resume_epoch01.pt", weights_only=True)["history"]), 1)
                run(resume)
                completed(resume, recipe, expected)
                self.assertFalse((resume/"resume.json").exists())
                self.assertEqual((clean/"clean_d4.csv").read_bytes(), (resume/"clean_d4.csv").read_bytes())
                for name, tensor in torch.load(clean/"final.pt", weights_only=True)["model"].items():
                    torch.testing.assert_close(tensor, torch.load(resume/"final.pt", weights_only=True)["model"][name],
                                               rtol=0, atol=0)
                (resume/"clean_d4.csv").write_text("wrong")
                with self.assertRaises(ValueError):
                    completed(resume, recipe, expected)

    def test_scratch_indexing_equivariance_and_capacity(self):
        model = old_models()
        self.assertEqual(group_index_probe(model), 64)
        base = model.GroupClassifier()
        net = NormalizeD4(base, model)
        x = torch.randn(2, 3, 32, 32)
        score = equivariance(net, x, model)
        self.assertLess(score["feature_relative"], 2e-5)
        self.assertLess(score["logit_abs"], 2e-5)
        params = sum(p.numel() for p in base.parameters())
        self.assertLess(abs(sum(p.numel() for p in ordinary(matched(params)).parameters())-params) / params, .05)

    def test_fixed_mix_and_partial_registry(self):
        p = np.eye(10)[[0, 2]]*.9+.01
        q = np.eye(10)[[0, 3]]*.9+.01
        np.testing.assert_allclose(fixed_mix([p, q], [.5, .5], False), (p+q)/2)
        np.testing.assert_allclose(fixed_mix([p, q], [.5, .5], True).sum(1), 1.)
        m = pd.DataFrame(dict(id=list("abcd"), label=[0, 1, 0, 2], fold=[1, 1, 2, 2],
                              group=[1, 2, 3, 4]))
        panel = "clean_d4"
        results = analyze(m, {"A": {panel: {1:p, 2:p}}, "B": {panel: {2:q}}},
                          {panel: {1:p, 2:p}}, [("partial", ["A", "B"], [.5, .5])])
        self.assertEqual(results["partial"][panel]["folds"], [2])
        self.assertEqual(results["partial"][panel]["status"], "partial; exploratory")

    def test_exact_final_authorization(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"authorization.json"
            record = dict(status="USER_AUTHORIZED", recipe_sha256="abc", scopes=SCOPES, no_upload=True)
            write(path, record)
            with self.assertRaises(ValueError):
                authorized(None, None, "abc")
            with self.assertRaises(ValueError):
                authorized(path, sha(path), "different")
            self.assertEqual(authorized(path, sha(path), "abc"), sha(path))


if __name__ == "__main__":
    unittest.main()
