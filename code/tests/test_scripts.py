"""train.py and run_test.py end to end, on a tiny world so it takes seconds."""

import csv
import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

TINY = ["--width", "16", "--height", "10", "--rabbits", "6", "--foxes", "1", "--seconds", "3"]


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch dependency")
class ScriptTests(unittest.TestCase):
    def test_train_then_test(self):
        import run_test
        import train

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "training"
            train.main(["--runs", "2", "--validate-every", "1", "--validation-seeds", "1",
                        "--out", str(out), *TINY])
            for name in ("training_info.json", "config.json", "runs.csv", "batches.csv",
                         "validation.csv", "model_best.pt", "model_last.pt"):
                self.assertTrue((out / name).is_file(), name)
            info = json.loads((out / "training_info.json").read_text())
            self.assertEqual(info["model"], "rabbit_model")
            self.assertEqual(info["runs_played"], 2)
            self.assertEqual(info["world_settings"]["width"], 16)

            test_out = run_test.main([str(out), "--seeds-per-food", "1"])
            summary = json.loads((test_out / "test_summary.json").read_text())
            self.assertTrue(summary["same_world_as_training"])
            self.assertEqual(summary["world"]["width"], 16)  # Same world as training
            foods = sorted(row["food"] for row in summary["summary"])
            self.assertEqual(foods, [15, 30, 50, 70, 100])
            with open(test_out / "test_runs.csv", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(int(r["seed"]) >= 2000 for r in rows))  # Test seeds only

    def test_long_test_keeps_the_normal_one_and_workers_change_nothing(self):
        import run_test
        import train

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "training"
            train.main(["--runs", "1", "--validate-every", "0", "--out", str(out), *TINY])
            tables = []
            for workers in ("1", "2"):
                test_out = run_test.main([str(out), "--seeds-per-food", "1", "--seconds", "9",
                                          "--workers", workers])
                self.assertEqual(test_out.name, "test_9s")
                with open(test_out / "test_runs.csv", newline="") as f:
                    tables.append([{k: v for k, v in r.items() if k != "cpu_seconds"}
                                   for r in csv.DictReader(f)])
            self.assertEqual(tables[0], tables[1])
            self.assertTrue(any(float(r["seconds"]) > 3 for r in tables[0]))
            self.assertFalse((out / "test").exists())
            self.assertTrue(json.loads((test_out / "test_summary.json").read_text())
                            ["same_world_as_training"])  # Only the length differs

    def test_life_expectancy_counts_rabbits_still_alive(self):
        from dataclasses import replace

        from main import Config, create_run

        base = Config(width=30, height=20, rabbits=20, foxes=3, food=5, seconds=20, graphics=False,
                      save_results=False)
        for foxes in (3, 0):
            world = create_run(replace(base, foxes=foxes))
            deaths, starts = {}, {}
            while not world.done:
                world.step()
                alive = {i.uid: i.born for i in world.lives.values()}
                for uid in starts.keys() - alive.keys() - deaths.keys():
                    deaths[uid] = world.time
                starts.update(alive)
            result = world.finish()
            if not foxes:
                self.assertIsNone(result["life_expectancy"])  # Nobody died
                continue
            lived = sum(deaths.get(uid, world.time) - born for uid, born in starts.items())
            self.assertGreater(result["caught"], 0)
            self.assertAlmostEqual(result["life_expectancy"], lived / result["caught"], delta=0.4)

    def test_test_on_another_world_is_flagged(self):
        import run_test
        import train

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "training"
            train.main(["--runs", "1", "--validate-every", "0", "--out", str(out), *TINY])
            self.assertFalse((out / "model_best.pt").exists())  # No validation, no best
            test_out = run_test.main([str(out), "--split", "same", "--seeds-per-food", "1",
                                      "--foxes", "2", "--out", str(Path(folder) / "t")])
            summary = json.loads((test_out / "test_summary.json").read_text())
            self.assertFalse(summary["same_world_as_training"])
            self.assertEqual(sorted(r["food"] for r in summary["summary"]), [30, 50, 70])

    def test_start_from_an_earlier_training(self):
        import train

        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "first"
            train.main(["--runs", "1", "--validate-every", "0", "--out", str(first), *TINY])
            captured = {}

            def fake_train(base, runs, factory, **kwargs):
                captured["base"] = base
                raise RuntimeError("stop here")

            original = train.train
            train.train = fake_train
            try:
                with self.assertRaises(RuntimeError):
                    train.main(["--runs", "1", "--start-from", str(first),
                                "--out", str(Path(folder) / "second"), *TINY])
            finally:
                train.train = original
            # No model_best.pt (no validation), so it continues from model_last.pt
            self.assertEqual(captured["base"].load_weights, str(first / "model_last.pt"))
            info = json.loads((Path(folder) / "second" / "training_info.json").read_text())
            self.assertEqual(info["start_weights"], str(first / "model_last.pt"))

            with self.assertRaises(SystemExit):  # Different model type
                train.main(["--runs", "1", "--model", "placeholder", "--start-from", str(first),
                            "--out", str(Path(folder) / "third"), *TINY])

    def test_evaluate_ignores_starting_weights(self):
        """Validation and testing must score the given model, not reload the start weights."""
        import torch

        from batch_generator import evaluate
        from brain import FEATURE_COUNT
        from rabbit_model import build_model
        from splits import validation_runs

        with tempfile.TemporaryDirectory() as folder:
            torch.manual_seed(1)
            start = build_model(feature_count=FEATURE_COUNT, history=16)  # zero head = random
            path = Path(folder) / "start.pt"
            torch.save(start.state_dict(), path)
            model = build_model(feature_count=FEATURE_COUNT, history=16)
            with torch.no_grad():
                model.head.bias[3] = 5.0  # Always turn +90: very different from the start model
            import train

            base = train.world_config("easy", {"width": 16, "height": 10, "rabbits": 6,
                                               "seconds": 3})
            specs = validation_runs(1)[:1]
            plain = evaluate(model, specs, base)["results"][0]
            loaded = evaluate(model, specs, replace(base, load_weights=str(path)))["results"][0]
            for key in ("meals", "births", "caught", "direct_offspring_per_founder"):
                self.assertEqual(plain[key], loaded[key], key)  # Timings differ, outcomes don't

    def test_death_reward_reaches_training(self):
        import train

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "training"
            train.main(["--runs", "1", "--validate-every", "0", "--death-reward", "-1",
                        "--out", str(out), *TINY])
            config = json.loads((out / "config.json").read_text())
            self.assertEqual(config["death_reward"], -1.0)
            self.assertEqual(json.loads((out / "training_info.json").read_text())["death_reward"],
                             -1.0)
            # world.py hands it to the trainer when a fox catches a rabbit (test_world.py)

    def test_adaptive_difficulty_matches_evolution_and_carries_over(self):
        import batch_generator
        import train
        from evolve import difficulty_targets

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "training"
            worlds, original = [], batch_generator.create_run

            def recording(config, *args, **kwargs):
                worlds.append((config, original(config, *args, **kwargs)))
                return worlds[-1][1]

            batch_generator.create_run = recording
            try:
                train.main(["--adaptive", "--runs", "2", "--validate-every", "2",
                            "--validation-seeds", "1", "--model", "placeholder", "--out", str(out),
                            "--width", "40", "--height", "30", "--foxes", "3", "--rabbits", "6",
                            "--seconds", "31"])
            finally:
                batch_generator.create_run = original
            with open(out / "runs.csv", newline="") as f:
                first, second = csv.DictReader(f)
            # Same starting point as "main.py --evolve --adaptive"
            self.assertEqual((int(first["start_foxes"]), int(first["food"])), difficulty_targets(30))
            self.assertEqual(int(first["start_rabbits"]), 30)
            # The next run continues from where the last one ended
            self.assertEqual(second["start_foxes"], first["end_foxes"])
            self.assertEqual(second["food"], first["end_food"])
            survivors = 30 + int(first["births"]) - int(first["caught"])
            self.assertEqual(int(second["start_rabbits"]), max(25, survivors))
            # Validation keeps the fixed world
            for config, _ in worlds[2:]:
                self.assertEqual((config.rabbits, config.foxes), (6, 3))
                self.assertIn(config.food, (30, 50, 70))

    def test_adaptive_rule_runs_every_30_seconds(self):
        import train
        from batch_generator import adapt_every_30_seconds
        from main import create_run
        from evolve import difficulty_targets

        base = train.world_config("full", {"width": 40, "height": 30, "rabbits": 40, "foxes": 6,
                                           "seconds": 40})
        world = create_run(replace(base, food=150, save_results=False, rabbit_brain="neural",
                                   learning="rl", catch_radius=0, eat_radius=0),
                           train.model_factory("placeholder"))
        world.on_boundary = adapt_every_30_seconds
        while world.time < 29.9:
            world.step()
        self.assertEqual((world.c.foxes, world.c.food), (6, 150))
        while world.time < 31:
            world.step()
        self.assertEqual(difficulty_targets(40), (11, 94))
        self.assertEqual((world.c.foxes, world.c.food), (8, 140))  # At most 2 foxes, 10 carrots
        self.assertEqual(len(world.sim.foxes), 8)
