"""train.py and run_test.py end to end, on a tiny world so it takes seconds."""

import csv
import importlib.util
import json
import tempfile
import unittest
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
