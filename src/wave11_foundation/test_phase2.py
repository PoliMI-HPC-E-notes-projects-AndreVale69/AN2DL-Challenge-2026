import unittest

import numpy as np
import torch
from torch import nn

from core import CONDITIONS, development, historical
from model import Foundation
from scoring import confirm, member, paired
from stage2 import PHASE2
from worker import input_batch, model_state, restore, state_names


class Phase2Tests(unittest.TestCase):
    def test_real_cpu_forward_backward_and_state_replay(self):
        import timm
        torch.set_num_threads(2)
        x = torch.randn(2, 3, 32, 32)
        for label, recipe in PHASE2.items():
            with self.subTest(label=label):
                torch.manual_seed(42)
                backbone = timm.create_model("convnext_tiny", pretrained=False, num_classes=0,
                                             depths=(1, 1, 1, 1), dims=(8, 16, 32, 64))
                net = Foundation(recipe, backbone)
                names = state_names(net)
                net.configure(8)
                net(x).square().mean().backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                    for p in net.parameters() if p.requires_grad))
                groups = net.parameter_groups()
                self.assertEqual(len(list(net.parameters())), len({id(p) for g in groups for p in g["params"]}))
                weights = model_state(net, names)
                restore(net, weights, names)
                if label == "D2_full_llrd":
                    torch.testing.assert_close(torch.tensor([g["lr"] for g in groups[:5]]),
                                               5e-5 * .6 ** torch.arange(4, -1, -1))

    def test_archive_and_matched_views(self):
        self.assertEqual(len(development()), 2104)
        for name in ["D2", "HP6", "ResN2"]:
            for condition in set(CONDITIONS) - {"identity"}:
                self.assertEqual(member(name, condition).shape, (2104, 10))
        extract, _ = historical()
        im = np.arange(3*4*4, dtype=np.uint8).reshape(1, 4, 4, 3)
        x = torch.from_numpy(im).permute(0, 3, 1, 2).float() / 255
        for v in range(8):
            out = input_batch(im, np.array([v]), dict(mean=[0]*3, std=[1]*3), "cpu", extract)
            torch.testing.assert_close(out, extract.d4(x, v))

    def test_confirmation_and_group_pairing(self):
        screen = {"passed": ["standalone", "robustness"]}
        pool = {"passed": ["standalone", "robustness", "ensemble"]}
        unseen = {"effects": {"standalone": .01, "robustness": .1},
                  "safety": {"standalone": True, "robustness": False}}
        self.assertEqual(confirm(screen, pool, unseen), ["standalone"])
        y = np.array([0, 1, 1, 4])
        self.assertEqual(paired(y, y, y, np.array(["g", "g", "h", "j"]), reps=50), [0., 0.])


if __name__ == "__main__":
    unittest.main()
