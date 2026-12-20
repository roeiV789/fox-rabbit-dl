"""The Transformer in rabbit_model.py: shapes, masking, order, start state, and training."""

import importlib.util
import unittest
from dataclasses import replace


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch dependency")
class TransformerTests(unittest.TestCase):
    def setUp(self):
        import torch

        from rabbit_model import build_model

        self.torch = torch
        torch.manual_seed(0)
        self.model = build_model(feature_count=13, history=16).eval()
        self.x = torch.randn(4, 16, 13)
        self.valid = torch.ones(4, 16, dtype=torch.bool)

    def _nonzero_head(self):
        self.torch.nn.init.normal_(self.model.head.weight)

    def test_output_shape_and_size(self):
        out = self.model(self.x, self.valid)
        self.assertEqual(out.shape, (4, 8))
        self.assertTrue(out.is_floating_point())
        weights = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.assertLess(weights, 20_000)  # Small on purpose

    def test_starts_with_all_turns_equally_likely(self):
        out = self.model(self.x, self.valid)
        self.assertTrue((out == 0).all())

    def test_padding_steps_have_no_effect(self):
        self._nonzero_head()
        self.valid[1, :10] = False
        changed = self.x.clone()
        changed[1, :10] = 99.0
        with self.torch.no_grad():
            a, b = self.model(self.x, self.valid), self.model(changed, self.valid)
        self.assertTrue(self.torch.equal(a[1], b[1]))

    def test_only_newest_step_valid(self):
        self._nonzero_head()
        self.valid[:, :-1] = False  # A newborn's first decision
        out = self.model(self.x, self.valid)
        self.assertTrue(self.torch.isfinite(out).all())

    def test_step_order_matters(self):
        self._nonzero_head()
        flipped = self.x.clone()
        flipped[0, :15] = self.x[0, :15].flip(0)
        with self.torch.no_grad():
            a, b = self.model(self.x, self.valid), self.model(flipped, self.valid)
        self.assertGreater((a[0] - b[0]).abs().max().item(), 1e-4)

    def test_same_scores_with_and_without_gradients(self):
        # Acting runs without gradients, learning with them: both must agree.
        self._nonzero_head()
        self.valid[2, :5] = False
        with self.torch.no_grad():
            a = self.model(self.x, self.valid)
        b = self.model(self.x, self.valid)
        self.assertTrue(self.torch.allclose(a, b, atol=1e-5))

    def test_positional_encoding_is_fixed(self):
        names = [n for n, _ in self.model.named_parameters()]
        self.assertFalse(any("position" in n for n in names))
        self.assertNotIn("position", self.model.state_dict())

    def test_trains_in_the_batch_generator(self):
        import splits
        from batch_generator import train
        from main import Config
        from rabbit_model import build_model

        base = Config(width=16, height=10, rabbits=6, foxes=1, food=8, seconds=3, history=4,
                      rollout_steps=4, save_results=False, graphics=False, seed=5)
        summary = train(base, [splits.RunSpec("train", 1, 8)], build_model, log=lambda *_: None)
        model = summary["trainer"].base
        self.assertGreater(summary["trainer"].updates, 0)
        self.assertGreater(model.head.weight.abs().sum().item(), 0)  # The network learned something
