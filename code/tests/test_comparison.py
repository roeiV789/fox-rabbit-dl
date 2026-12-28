"""run_comparison_test.py: evolved populations and the hand-coded rabbit on the RL test games."""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TINY = {"width": 30, "height": 20, "rabbits": 12, "foxes": 1, "seconds": 5}


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch dependency")
class ComparisonTests(unittest.TestCase):
    def test_evolved_population_is_frozen_and_each_rabbit_keeps_its_own_network(self):
        import torch

        from run_comparison_test import EvolvedPopulation
        from splits import RunSpec
        from train import world_config

        genomes = []
        for i in range(5):
            from brain import FEATURE_COUNT
            from rabbit_model import build_model

            torch.manual_seed(i)
            genomes.append(build_model(feature_count=FEATURE_COUNT, history=16).state_dict())
        players = EvolvedPopulation(genomes)
        draw = players.draw(12, seed=2000)
        self.assertEqual(draw, players.draw(12, seed=2000))
        self.assertEqual(set(draw[:5]), set(range(5)))  # All are used before any repeats

        config = RunSpec("test", 2000, 60).config(
            world_config("full", {**TINY, "foxes": 0, "seconds": 20}))
        world = players.create_world(config.__class__(**{**vars(config), "save_results": False}))
        same = lambda a, b: all(torch.equal(a[k], b[k]) for k in a)
        self.assertFalse(world.trainer.learn)
        while not world.done:
            world.step()
        parents = {life.uid: life.parent for life in world.lives.values()}
        self.assertGreater(world.log.births, 0)
        self.assertEqual(world.log.rescue_births, 0)
        for uid, model in world.trainer.models.items():
            first = uid
            while parents[first] is not None:
                first = parents[first]
            self.assertTrue(same(genomes[draw[first - 1]], model.state_dict()))

    def test_checkpoint_to_results(self):
        import run_comparison_test
        import train
        from evolve import new_world, save

        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(train.WORLDS, {"full": TINY}):
            world = new_world(rabbits=25, foxes=1, food=20, width=40, height=30, seconds=61)
            while world.tick < 60 * world.c.physics_hz:
                world.step()
            save(world, Path(folder) / "evo.pt")
            out = run_comparison_test.main([
                str(Path(folder) / "evo.pt"), "--name", "evolution_1", "--short-games", "1",
                "--long-games", "1", "--long-seconds", "12", "--workers", "1", "--out", folder])
            info = json.loads((out / "info.json").read_text())
            self.assertEqual(info["living_rabbits"], len(world.lives))
            self.assertAlmostEqual(info["simulated_seconds"], 60)
            with open(out / "training_history.csv", newline="") as f:
                history = list(csv.DictReader(f))
            self.assertEqual([h["minute"] for h in history], ["0", "1"])
            self.assertEqual(int(history[1]["births"]), world.log.births)
            for name in ("test", "test_12s"):
                with open(out / name / "test_summary.csv", newline="") as f:
                    self.assertEqual(len(list(csv.DictReader(f))), 5)
                with open(out / name / "population.csv", newline="") as f:
                    first = next(csv.DictReader(f))
                self.assertEqual((first["seconds"], first["rabbits"]), ("0.0", "12"))

    def test_neat_checkpoints_are_refused(self):
        from evolve import new_world, save
        from run_comparison_test import load_evolution

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "neat.pt"
            save(new_world(neat=True, rabbits=25, foxes=1, food=5, width=40, height=30), path)
            with self.assertRaises(SystemExit):
                load_evolution(path)


if __name__ == "__main__":
    unittest.main()
