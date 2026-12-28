"""run_experiment.py end to end on tiny worlds."""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TINY = {"width": 24, "height": 16, "rabbits": 8, "seconds": 7}


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch dependency")
class ExperimentTests(unittest.TestCase):
    def test_penalty_training_continues_from_the_no_fox_stage(self):
        import run_experiment
        import train

        worlds = {"easy": {**TINY, "foxes": 0}, "full": {**TINY, "foxes": 2}}
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(train.WORLDS, worlds):
            out = Path(folder) / "exp"
            command = ["--seeds", "3", "--easy-runs", "1", "--budget", "900", "--validate-every",
                       "1", "--validation-seeds", "1", "--test-seeds", "1", "--patience", "1000",
                       "--workers", "1", "--long-seconds", "12", "--long-games", "1", "--out", str(out)]
            rows = run_experiment.main(command)
            info = {name: json.loads((out / "seed3" / name / "training_info.json").read_text())
                    for name in ("no_foxes", "penalty")}
            config = {name: json.loads((out / "seed3" / name / "config.json").read_text())
                      for name in info}
            self.assertEqual([config[n]["foxes"] for n in info], [0, 2])
            self.assertEqual([config[n]["death_reward"] for n in info], [0, -1])
            self.assertIsNone(info["no_foxes"]["start_weights"])
            self.assertIn("no_foxes", info["penalty"]["start_weights"])
            self.assertFalse(info["penalty"]["adaptive"])
            self.assertEqual(info["penalty"]["arguments"]["patience"], 1000)
            self.assertEqual(info["penalty"]["stop_reason"], "decision limit")
            self.assertEqual(info["penalty"]["arguments"]["max_decisions"],
                             900 - info["no_foxes"]["total_decisions"])
            self.assertGreaterEqual(
                info["no_foxes"]["total_decisions"] + info["penalty"]["total_decisions"], 900)
            self.assertEqual({p.name for p in (out / "seed3").iterdir()}, {"no_foxes", "penalty"})
            self.assertEqual(len(rows), 5)  # One per carrot count
            with open(out / "summary.csv", newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 5)
            # The long test has its own folder and table, and really plays longer
            with open(out / "summary_12s.csv", newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 5)
            for name, seconds in (("test", 7), ("test_12s", 12)):
                saved = json.loads((out / "seed3" / "penalty" / name / "test_summary.json").read_text())
                self.assertEqual(saved["world"]["seconds"], seconds)

            # Running it again trains nothing, and other settings are refused
            with mock.patch.object(train, "train", side_effect=AssertionError("trained again")):
                self.assertEqual(run_experiment.main(command), rows)
            with self.assertRaises(SystemExit):
                run_experiment.main([*command, "--penalty", "-3"])


if __name__ == "__main__":
    unittest.main()
