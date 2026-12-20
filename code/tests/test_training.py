"""Exercise the training math with constant turn scores (8 logits). There is no network."""

import importlib.util
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from brain import FEATURE_COUNT
from main import Config, create_run
from training import Trainer


class OutputFixture:
    """Test double for a model provider. It ignores the input and contains no layers."""

    def __init__(self, feature_count, history):
        import torch

        self.shape = (history, feature_count)
        self.values = torch.zeros(8, requires_grad=True)

    def parameters(self):
        return [self.values]

    def cpu(self):
        return self

    def eval(self):
        return self

    def __call__(self, observations, valid):
        assert observations.shape[1:] == self.shape
        assert valid.shape == observations.shape[:2]
        assert valid[:, -1].all()
        assert (observations[~valid] == 0).all()
        return self.values.expand(len(observations), -1)

    def state_dict(self):
        return {"values": self.values.detach().clone()}

    def load_state_dict(self, state):
        self.values = state["values"].clone().requires_grad_(True)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch dependency")
class LearningTests(unittest.TestCase):
    def setUp(self):
        self.config = Config(
            map_source="flat",
            width=12,
            height=9,
            rabbits=2,
            foxes=0,
            food=2,
            save_results=False,
            rabbit_brain="neural",
            history=4,
            rollout_steps=2,
            seconds=0.4,
            graphics=False,
        )
        self.window = ((1.0,) * FEATURE_COUNT,)

    def test_default_model_is_the_transformer(self):
        from rabbit_model import RabbitTransformer

        world = create_run(self.config)  # No factory given: uses rabbit_model.build_model
        self.assertIsInstance(world.trainer.base, RabbitTransformer)
        world.finish()

    def test_frozen_action_scaling_and_masks(self):
        t = Trainer(self.config, OutputFixture)
        a = t.actions({1: self.window, 2: self.window * 3})
        self.assertEqual(a[1], (3.0, 0.0))  # Constant speed, no turn
        self.assertEqual(a[2], a[1])
        self.assertFalse(t.pending)

    def test_evolution_copy_mutate_and_retire(self):
        c = replace(self.config, learning="evolution", mutation_std=0.02)
        t = Trainer(c, OutputFixture)
        t.add(1)
        before = t.models[1].values.clone()
        t.add(2, parent=1)
        self.assertTrue(t.torch.equal(before, t.models[1].values))
        self.assertFalse(t.torch.equal(before, t.models[2].values))
        t.retire(1, (0, 0, -1))
        t.end_interval()
        self.assertEqual(set(t.models), {2})
        self.assertEqual(t.updates, 0)

    def test_shared_rl_update_and_no_leakage_across_rabbits(self):
        t = Trainer(replace(self.config, learning="rl"), OutputFixture)
        t.actions({1: self.window, 2: self.window})
        t.outcome(1, 0.0)
        t.outcome(2, 1.0)
        t.end_interval()
        self.assertEqual(t.updates, 0)
        t.actions({1: self.window * 2})
        t.outcome(1, 2.0)
        t.end_interval()
        self.assertEqual(t.updates, 1)
        self.assertEqual(set(t.models), {0})
        self.assertTrue(t.models[0].values.abs().sum() > 0)
        self.assertFalse(t.buffers)

    def test_hybrid_inherits_updated_weights(self):
        t = Trainer(replace(self.config, learning="hybrid", mutation_std=0), OutputFixture)
        t.add(1)
        t.actions({1: self.window})
        t.outcome(1, 3)
        t.end_interval(final=True)
        self.assertGreater(t.models[1].values.abs().sum(), 0)
        t.add(2, parent=1)
        self.assertTrue(t.torch.equal(t.models[2].values, t.models[1].values))
        self.assertIsNot(t.models[1].values, t.models[2].values)
        self.assertIsNot(t.optimizers[1], t.optimizers[2])

    def test_run_all_modes_and_load_saved_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in ("none", "evolution", "rl", "hybrid"):
                with self.subTest(mode=mode):
                    c = replace(
                        self.config,
                        learning=mode,
                        save_results=True,
                        output_dir=folder,
                        meals_per_birth=1,
                        eat_radius=0.7,
                    )
                    w = create_run(c, OutputFixture)
                    w.sim.set_food([w.sim.rabbits[0].position])
                    while not w.done:
                        w.step()
                    result = w.finish()
                    self.assertGreaterEqual(result["births"], 1)
                    self.assertEqual(result["optimizer_updates"] > 0, mode in ("rl", "hybrid"))
                    file = w.log.directory / "weights.pt"
                    self.assertTrue(Path(file).is_file())
                    frozen = Trainer(replace(self.config, load_weights=str(file)), OutputFixture)
                    self.assertEqual(frozen.models[0].values.numel(), 8)

    def test_extinction_flushes_terminal_rewards(self):
        for mode in ("rl", "hybrid"):
            c = replace(self.config, learning=mode, rabbits=1, foxes=1, catch_radius=0.75)
            world = create_run(c, OutputFixture)
            a, f = world.sim.animals
            f.x, f.y = a.position
            world.step()
            result = world.finish()
            self.assertEqual(result["caught"], 1)
            self.assertEqual(result["optimizer_updates"], 1)
            self.assertFalse(world.trainer.pending)
            self.assertFalse(world.trainer.buffers)
