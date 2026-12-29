import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch dependency")
class LongEvolutionTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_absolute_target_stop_resume_and_comparison(self):
        from main import cli
        from run_comparison_test import load_evolution
        from evolve import resume

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evolution_1.pt"
            flags = ["--evolve", "--headless", "--checkpoint", str(path), "--until-hours", "0.02"]
            with patch("long_evolution.DECISION_BUDGET", 100), \
                    patch("long_evolution.stop_at_boundary") as stop:
                stop.return_value.__enter__.return_value = lambda: True
                cli(flags + ["--seed", "1", "--foxes", "0", "--rabbits", "21", "--food", "0"])
            self.assertEqual(resume(path).time, 1)
            _, info, _ = load_evolution(path.with_name("evolution_1_3M_decisions.pt"))
            self.assertEqual(info["decisions"], 105)
            self.assertEqual(info["training"]["target_seconds"], 72)
            cli(flags + ["--resume"])
            w = resume(path)
            self.assertEqual(w.time, 72)
            self.assertEqual(w.log.decisions, 72 * 105)
            with path.with_suffix(".csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([float(r["seconds"]) for r in rows], [0, 60])
            summary = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(summary["counts"]["decisions"], w.log.decisions)
            self.assertEqual(summary["started_utc"], info["training"]["started_utc"])
            self.assertGreater(summary["wall_seconds"], info["training"]["wall_seconds"])
            _, info, history = load_evolution(path)
            self.assertEqual(info["simulated_seconds"], 72)
            self.assertEqual(len(history), 2)
            before = path.stat().st_mtime_ns
            cli(flags + ["--resume"])
            self.assertEqual(before, path.stat().st_mtime_ns)

    def test_ten_minute_output_and_full_report(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from main import cli

        def advance_second(w):
            w.tick += w.c.physics_hz
            w.log.life_curve = [(w.time, 90.0)]
            w.log.sample(w)
            if w.tick >= w.limit:
                w.done = "time_limit"
            w.on_boundary(w)

        with tempfile.TemporaryDirectory() as tmp, patch("world.World.step", advance_second):
            path = Path(tmp) / "seed42.pt"
            out = StringIO()
            with redirect_stdout(out):
                cli(["--evolve", "--headless", "--seed", "42", "--until-hours", "0.35",
                     "--rabbits", "30", "--foxes", "8", "--food", "125", "--checkpoint", str(path)])
            self.assertEqual(out.getvalue().splitlines(), [
                f"{minute} min | alive 30 | births 0 | rescued 0 | caught 0 | avg lifespan 1.50 min | foxes 8 | food 125"
                for minute in (10, 20)])
            html = path.with_suffix(".html").read_text(encoding="utf8")
            self.assertIn("0.0,30,8,125,", html)
            self.assertIn("1260.0,30,8,125,", html)
            self.assertIn("Seed 42", html)

    def test_keep_awake_restores_previous_state_on_error(self):
        from long_evolution import prevent_idle_sleep
        with patch("ctypes.windll", create=True) as dll, patch("platform.system", return_value="Windows"):
            state = dll.kernel32.SetThreadExecutionState
            state.return_value = 0x80000000
            with self.assertRaises(KeyboardInterrupt), prevent_idle_sleep(True):
                raise KeyboardInterrupt
            self.assertEqual([c.args[0] for c in state.call_args_list], [0x80000001, 0x80000000])

    def test_milestones_and_bounded_report(self):
        from evolve import new_world
        from evolution_report import render
        from long_evolution import LongRun

        w = new_world(foxes=0, rabbits=21, food=0)
        w.long_run = LongRun(w, 10800000, 1800, {})
        w.tick = 10800 * w.c.physics_hz
        self.assertEqual(w.long_run.advance(w), ["3h"])
        w.tick = 10800000 * w.c.physics_hz
        w.log.decisions = 3000001
        self.assertEqual(w.long_run.advance(w), ["3M_decisions", "3000h"])
        w.log.minutes = [(60 * i, 0, 0, None) for i in range(180001)]
        html = render(w)
        self.assertIn("180,000.00 simulated minutes", html)
        self.assertIn("0.0,21,0,0,", html)
        self.assertIn("10800000.0,21,0,0,", html)
        self.assertEqual(len(w.log.minutes), 180001)

    def test_adaptive_population_stops_on_first_tick_at_200(self):
        from evolve import new_world, resume
        from main import cli
        from run_comparison_test import load_evolution

        def ready_to_reproduce(**settings):
            w = new_world(**settings)
            rabbit = w.sim.rabbits[0]
            w.lives[rabbit].meals = w.c.meals_per_birth - 1
            w.sim.food = (rabbit.position, *w.sim.food[1:])
            return w

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evolution_1.pt"
            flags = ["--evolve", "--headless", "--until-hours", "3000", "--checkpoint", str(path)]
            with patch("evolve.new_world", side_effect=ready_to_reproduce):
                cli(flags + ["--adaptive", "--rabbits", "199", "--foxes", "0",
                             "--rabbit-limit", "200", "--stop-at-limit"])
            w = resume(path)
            self.assertEqual(w.tick, 1)
            self.assertTrue(w.c.stop_at_limit and w.c.adaptive)
            self.assertEqual(len(w.lives), 200)
            with path.with_suffix(".csv").open() as f:
                self.assertEqual([int(r["rabbits"]) for r in csv.DictReader(f)], [199, 200])
            summary = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(summary["stop_reason"], "rabbit_limit")
            self.assertEqual(summary["simulated_seconds"], 1 / w.c.physics_hz)
            players, _, _ = load_evolution(path)
            self.assertEqual(len(players.genomes), 200)
            cli(flags + ["--resume"])
            self.assertEqual(resume(path).tick, 1)
