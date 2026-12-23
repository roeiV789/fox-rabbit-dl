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
    def test_both_versions_share_stage_one_and_budget(self):
        import run_experiment
        import train

        worlds = {"easy": {**TINY, "foxes": 0}, "full": {**TINY, "foxes": 2}}
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(train.WORLDS, worlds):
            out = Path(folder) / "exp"
            command = ["--seeds", "3", "--easy-runs", "1", "--budget", "900", "--validate-every",
                       "1", "--validation-seeds", "1", "--test-seeds", "1", "--patience", "1000",
                       "--out", str(out)]
            rows = run_experiment.main(command)
            info = {name: json.loads((out / "seed3" / name / "training_info.json").read_text())
                    for name in ("no_foxes", "no_penalty", "penalty")}
            config = {name: json.loads((out / "seed3" / name / "config.json").read_text())
                      for name in info}
            self.assertEqual([config[n]["foxes"] for n in info], [0, 2, 2])
            self.assertEqual([config[n]["death_reward"] for n in info], [0, 0, -1])
            self.assertIsNone(info["no_foxes"]["start_weights"])
            self.assertEqual(info["penalty"]["start_weights"], info["no_penalty"]["start_weights"])
            self.assertIn("no_foxes", info["penalty"]["start_weights"])
            # The only setting that differs between the two versions is the penalty
            different = {k for k in config["penalty"]
                         if config["penalty"][k] != config["no_penalty"][k]}
            self.assertEqual(different, {"death_reward"})
            for arm in run_experiment.ARMS:
                self.assertFalse(info[arm]["adaptive"])
                self.assertEqual(info[arm]["arguments"]["patience"], 1000)
                self.assertEqual(info[arm]["stop_reason"], "decision limit")
                self.assertEqual(info[arm]["arguments"]["max_decisions"],
                                 900 - info["no_foxes"]["total_decisions"])
                self.assertGreaterEqual(
                    info["no_foxes"]["total_decisions"] + info[arm]["total_decisions"], 900)
            self.assertEqual(len(rows), 10)  # 2 versions x 5 carrot counts
            with open(out / "summary.csv", newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 10)

            # Running it again trains nothing, and other settings are refused
            with mock.patch.object(train, "train", side_effect=AssertionError("trained again")):
                self.assertEqual(run_experiment.main(command), rows)
            with self.assertRaises(SystemExit):
                run_experiment.main([*command, "--penalty", "-3"])


if __name__ == "__main__":
    unittest.main()
