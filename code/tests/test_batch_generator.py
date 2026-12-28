"""Batch generator, split definition, placeholder model and trainer reuse across runs."""

import csv
import importlib.util
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from main import Config, create_run
import splits


class SplitTests(unittest.TestCase):
    def test_seed_sets_never_overlap(self):
        train = set(splits.TRAIN_SEEDS)
        val = set(splits.VALIDATION_SEEDS)
        test = set(splits.TEST_SEEDS)
        self.assertFalse(train & val or train & test or val & test)

    def test_training_runs_are_repeatable_and_in_range(self):
        a, b = splits.train_runs(50, stream=3), splits.train_runs(50, stream=3)
        self.assertEqual(a, b)
        self.assertNotEqual(a, splits.train_runs(50, stream=4))
        low, high = splits.TRAIN_FOOD
        for spec in a:
            self.assertIn(spec.seed, splits.TRAIN_SEEDS)
            self.assertTrue(low <= spec.food <= high)

    def test_validation_and_test_grids(self):
        val = splits.validation_runs(seeds_per_food=2)
        self.assertEqual(len(val), 2 * len(splits.VALIDATION_FOOD))
        test = splits.test_runs(seeds_per_food=2)
        self.assertEqual({s.split for s in test}, {"test_same_range", "test_outside_range"})
        self.assertEqual(
            {s.food for s in test if s.split == "test_outside_range"},
            set(splits.TEST_FOOD_OUTSIDE_RANGE),
        )


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch dependency")
class GeneratorTests(unittest.TestCase):
    def setUp(self):
        import torch

        from placeholder_model import build_placeholder

        self.torch = torch
        self.factory = build_placeholder
        # A tiny, dense world so short runs still contain carrots.
        self.base = Config(
            width=16, height=10, rabbits=6, foxes=1, food=8, seconds=3, history=4,
            rollout_steps=4, save_results=False, graphics=False, seed=5,
        )
        self.runs = [splits.RunSpec("train", s, 8) for s in (1, 2, 3)]

    def test_placeholder_starts_uniform(self):
        model = self.factory(feature_count=13, history=4)
        out = model(self.torch.randn(5, 4, 13), self.torch.ones(5, 4, dtype=self.torch.bool))
        self.assertEqual(out.shape, (5, 8))
        self.assertTrue((out == 0).all())

    def test_one_network_learns_across_runs(self):
        from batch_generator import train

        summary = train(self.base, self.runs, self.factory, log=lambda *_: None)
        trainer = summary["trainer"]
        self.assertEqual(len(summary["runs"]), 3)
        self.assertEqual(trainer.updates, sum(r["updates"] for r in summary["runs"]))
        self.assertGreater(trainer.updates, 3)  # Several updates per run, across all runs
        self.assertEqual(summary["batches"], trainer.updates)
        self.assertFalse(trainer.pending or trainer.buffers)

    def test_trainer_reuse_keeps_the_same_network(self):
        from training import Trainer

        config = replace(self.base, rabbit_brain="neural", learning="rl")
        trainer = Trainer(config, self.factory)
        first = create_run(config, trainer=trainer)
        second = create_run(replace(config, seed=9), trainer=trainer)
        self.assertIs(first.trainer, second.trainer)
        with self.assertRaisesRegex(ValueError, "'rl' and 'none'"):
            create_run(replace(config, learning="evolution"),
                       trainer=Trainer(replace(config, learning="evolution"), self.factory))

    def test_outputs_and_saved_batches(self):
        import numpy as np

        from batch_generator import train

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            train(self.base, self.runs[:2], self.factory, out_dir=out, save_batches=True,
                  validate_every=1, validation=[splits.RunSpec("validation", 1000, 8)],
                  log=lambda *_: None)
            for name in ("config.json", "runs.csv", "batches.csv", "validation.csv",
                         "model_last.pt", "model_best.pt"):
                self.assertTrue((out / name).is_file(), name)
            with open(out / "batches.csv", newline="") as f:
                rows = list(csv.DictReader(f))
            files = sorted((out / "batches").glob("*.npz"))
            self.assertEqual(len(files), len(rows))
            with np.load(files[0]) as npz:
                data = {k: npz[k] for k in npz.files}
            n = int(rows[0]["records"])
            self.assertEqual(data["observations"].shape, (n, 4, 13))
            self.assertEqual(data["valid_steps"].shape, (n, 4))
            self.assertTrue(data["valid_steps"][:, -1].all())  # Newest step is always real
            self.assertTrue((data["observations"][~data["valid_steps"]] == 0).all())
            self.assertTrue(((data["turn_index"] >= 0) & (data["turn_index"] < 8)).all())

    def test_returns_are_discounted_carrots_per_rabbit(self):
        from training import Trainer

        config = replace(self.base, rabbit_brain="neural", learning="rl", discount=0.5)
        trainer = Trainer(config, self.factory)
        seen = {}
        trainer.on_batch = lambda r, w, c, rw, ret: seen.update(rewards=rw, returns=ret, rabbits=r)
        window = ((0.0,) * 13,)
        for reward in (0.0, 0.0, 1.0):
            trainer.actions({7: window})
            trainer.outcome(7, reward)
            trainer.end_interval()
        trainer.end_interval(final=True)
        self.assertEqual(seen["rabbits"], [7, 7, 7])
        # Stored newest first: returns 1, 0.5, 0.25 for the carrot step and the two before it.
        self.assertEqual(seen["rewards"], [1.0, 0.0, 0.0])
        self.assertEqual(seen["returns"], [1.0, 0.5, 0.25])

    def test_early_stopping(self):
        import batch_generator

        def stops_after(scores, patience, **kwargs):
            """Train with scripted validation scores. Returns (runs played, reason)."""
            left = iter(scores)
            fake = lambda *_: {"runs": 1, "mean_direct_offspring_per_founder": next(left),
                               "mean_carrots_per_founder": 0.0, "life_expectancy": None, "mean_caught_fraction": 0.0}
            with mock.patch.object(batch_generator, "evaluate", fake):
                result = batch_generator.train(
                    replace(self.base, seconds=1), splits.train_runs(len(scores)), self.factory,
                    validate_every=1, validation=splits.validation_runs(1), patience=patience,
                    log=lambda *_: None, **kwargs)
            return len(result["runs"]), result["stop_reason"]

        early, played = "early stopping", "all runs played"
        self.assertEqual(stops_after([0.1, 0.2, 0.1, 0.2, 0.3], 2), (4, early))  # A tie is not new
        self.assertEqual(stops_after([0.2, 0.1, 0.3, 0.1], 2), (4, played))  # A new best resets it
        self.assertEqual(stops_after([0, 0, 0, 0, 0.1, 0], 2), (6, played))  # Slow start is allowed
        self.assertEqual(stops_after([0.2, 0.1, 0.1, 0.1], None), (4, played))  # Off by default
        self.assertEqual(stops_after([0.2, 0.1], 5, max_decisions=1), (1, "decision limit"))

    def test_evaluation_does_not_change_the_network(self):
        from batch_generator import evaluate

        model = self.factory(feature_count=13, history=4)
        with self.torch.no_grad():
            model.linear.weight.normal_()
        before = model.linear.weight.clone()
        result = evaluate(model, self.runs[:1], self.base)
        self.assertEqual(result["runs"], 1)
        self.assertTrue(self.torch.equal(before, model.linear.weight))
