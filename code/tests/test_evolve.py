import importlib.util
import tempfile
import unittest
from collections import Counter
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("torch"), "Optional PyTorch dependency")
class EvolutionTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_capture_then_rescue_before_next_capture(self):
        import torch
        from evolve import new_world
        w = new_world(rabbits=21, foxes=1, food=0, catch_radius=0)
        fox = w.sim.foxes[0]
        for rabbit in w.sim.rabbits[:2]:
            rabbit.x, rabbit.y = fox.position
        weights = {uid: model.head.weight.clone() for uid, model in w.trainer.models.items()}
        w._interact()
        self.assertEqual(w.log.caught, 2)
        self.assertEqual(w.log.rescue_births, 5)
        self.assertEqual(w.log.births, 0)
        parents = Counter(life.parent for life in w.lives.values() if life.parent)
        self.assertEqual(sorted(parents.values()), [1] * 5)
        self.assertNotIn(1, parents)
        self.assertEqual(set(w.trainer.models), {life.uid for life in w.lives.values()})
        for life in w.lives.values():
            if life.parent is None:
                continue
            self.assertEqual(life.generation, 1)
            child = w.trainer.models[life.uid]
            self.assertFalse(torch.equal(weights[life.parent], child.head.weight))
        w.trainer.end_interval()
        self.assertEqual(len(w.trainer.models), 24)
        self.assertFalse(w.trainer.optimizers)

    def test_third_meal(self):
        from evolve import new_world
        w = new_world(rabbits=21, foxes=0, food=0)
        rabbit = w.sim.rabbits[0]
        w._choose()
        for i in range(1, 4):
            w.sim.food = (rabbit.position,)
            w._interact()
            self.assertEqual(w.log.births, i // 3)
        self.assertEqual(w.lives[w.sim.rabbits[-1]].parent, 1)
        self.assertEqual(w.log.rescue_births, 0)

    def test_resume_matches_uninterrupted_including_rescue(self):
        import torch
        from evolve import new_world, save, resume
        w = new_world(rabbits=21, foxes=1, food=12, width=32, height=32, catch_radius=0, temperature=0.1)
        for _ in range(60):
            w.step()
        fox = w.sim.foxes[0]
        rabbit = w.sim.rabbits[0]
        rabbit.x, rabbit.y = fox.position
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot.pt"
            save(w, path)
            other = resume(path)
            for world in (w, other):
                world._interact()
                self.assertEqual(world.log.rescue_births, 5)
                for _ in range(120):
                    world.step()
                save(world, path)
                data = torch.load(path, weights_only=True)
                if world is w:
                    expected = data
                else:
                    for rng in ("turns", "mutations"):
                        self.assertTrue(torch.equal(data.pop(rng), expected.pop(rng)))
                    left, right = data.pop("rabbits"), expected.pop("rabbits")
                    self.assertEqual(data, expected)
                    for a, b in zip(left, right, strict=True):
                        self.assertEqual(a[:3], b[:3])
                        torch.testing.assert_close(a[3], b[3], rtol=0, atol=0)


    def test_rolling_lifespan_and_live_only_snapshot(self):
        import torch
        from evolve import new_world, save, resume
        w = new_world(rabbits=22, foxes=1, food=0, catch_radius=0)
        r = w.sim.rabbits[0]
        r.x, r.y = w.sim.foxes[0].position
        w.tick = 120
        w._interact()
        self.assertEqual(w.log.life_curve, [(2.0, 2.0)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pt"
            save(w, path)
            data = torch.load(path, weights_only=True)
            self.assertEqual([row[1]["uid"] for row in data["rabbits"]], list(range(2, 23)))
            other = resume(path)
            self.assertEqual(other.log.lifetimes, [2.0])
            for i in range(1, 601):
                other.log.rabbit(other.lives[other.sim.rabbits[0]], i, False)
            self.assertEqual(other.log.life_curve[-1], (600, 550.5))
            self.assertEqual(len(other.log.life_curve), 500)

    def test_main_evolve_and_resume(self):
        from main import cli
        from evolve import resume
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pt"
            flags = ["--evolve", "--headless", "--checkpoint", str(path), "--seconds", "1"]
            cli(flags + ["--rabbits", "7", "--foxes", "0", "--mutation-std", "0.004"])
            cli(flags + ["--resume"])
            world = resume(path)
            self.assertEqual(world.time, 2)
            self.assertEqual(world.c.temperature, 0.1)
            self.assertEqual(world.c.mutation_std, 0.004)
            report = path.with_suffix(".html").read_text(encoding="utf8")
            self.assertIn("Updated at 2 simulated seconds", report)

    def test_batched_actions_match_individual_models(self):
        import torch
        from evolve import new_world
        w = new_world(rabbits=16, foxes=0, food=0)
        t = w.trainer
        if not t.batch_genomes:
            self.skipTest("Batched attention requires recent PyTorch")
        for step in range(2):
            windows = {life.uid: life.brain.observe(r) for r, life in w.lives.items()}
            rng = t.turn_rng.get_state()
            batched = t.actions(windows)
            t.turn_rng.set_state(rng)
            self.assertIsNotNone(t._population)
            t.batch_genomes = False
            self.assertEqual(batched, t.actions(windows))
            t.batch_genomes = True
            if step == 0:
                r = next(iter(w.lives))
                parent = w.lives[r]
                w._rabbit(r.position, parent)
                self.assertIsNone(t._population)
        t.retire(parent.uid, parent.rank)
        self.assertIsNone(t._population)

    def test_locked_report_does_not_interrupt_checkpoints(self):
        from unittest.mock import patch
        from evolve import resume, run_evolution
        original = Path.replace

        def locked(source, target):
            if target.suffix == ".html":
                raise PermissionError("report locked")
            return original(source, target)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pt"
            report = path.with_suffix(".html")
            report.write_text("previous")
            with patch.object(Path, "replace", locked):
                run_evolution(checkpoint=path, headless=True, seconds=2, rabbits=6, foxes=0)
            self.assertEqual(resume(path).time, 2)
            self.assertEqual(report.read_text(), "previous")
            run_evolution(checkpoint=path, headless=True, seconds=1, resume_run=True)
            self.assertIn("Updated at 3 simulated seconds", report.read_text(encoding="utf8"))

    def test_resume_with_different_difficulty(self):
        import math
        import torch
        from evolve import new_world, save, resume, motion
        w = new_world(rabbits=10, foxes=2, food=6, width=24, height=20)
        w.sim.food = w.sim.food[:-2]
        w.respawns.extend([30, 60])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "phase.pt"
            save(w, path)
            harder = resume(path, foxes=15, food=5, mutation_std=0.003, rabbit_limit=150)
            self.assertEqual(harder.trainer.batch_genomes, w.trainer.batch_genomes)
            self.assertEqual(harder.trainer.c.mutation_std, 0.003)
            self.assertEqual(len(harder.sim.foxes), 15)
            self.assertEqual(list(harder.respawns), [30])
            self.assertEqual(len(harder.sim.food), 4)
            self.assertEqual([motion(f) for f in w.sim.foxes],
                             [motion(f) for f in harder.sim.foxes[:2]])
            for fox in harder.sim.foxes[2:]:
                for r in harder.lives:
                    self.assertGreater(math.dist(fox.position, r.position), harder.c.catch_radius)
            for uid, model in w.trainer.models.items():
                torch.testing.assert_close(model.state_dict(), harder.trainer.models[uid].state_dict(),
                                           rtol=0, atol=0)
            save(harder, path)
            self.assertEqual(resume(path).c, harder.c)
            easy = resume(path, foxes=0, food=20)
            self.assertEqual(len(easy.sim.foxes), 0)
            self.assertEqual(len(easy.sim.food) + len(easy.respawns), 20)
            self.assertEqual(easy.c.mutation_std, 0.003)
            easy.step()
            with self.assertRaises(ValueError):
                resume(path, foxes=-1)
            with self.assertRaises(ValueError):
                resume(path, rabbits=20)

    def test_twenty_survivors_and_legacy_checkpoint(self):
        import torch
        from evolve import new_world, save, resume
        w = new_world(rabbits=20, food=0)
        self.assertEqual(len(w.sim.foxes), 10)
        self.assertEqual(len(w.lives), 25)
        self.assertEqual(w.log.rescue_births, 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.pt"
            save(w, path)
            state = torch.load(path, weights_only=True)
            state["version"] = 1
            state["config"]["temperature"] = 0.0
            state["rabbits"] = state["rabbits"][:9]
            torch.save(state, path)
            restored = resume(path)
            self.assertEqual(restored.c.temperature, 0.1)
            restored = resume(path, temperature=0)
            self.assertEqual(len(restored.sim.rabbits), 24)
            save(restored, path)
            self.assertEqual(len(resume(path).lives), 24)
            self.assertEqual(resume(path).c.temperature, 0)

    def test_checkpoint_lock_retry_and_recovery(self):
        from unittest.mock import patch
        from evolve import new_world, save, resume, pending_path
        w = new_world(rabbits=21, foxes=0, food=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pt"
            save(w, path)
            original = Path.replace
            failures = 0

            def locked(source, target):
                nonlocal failures
                if target == path and failures:
                    failures -= 1
                    raise PermissionError("checkpoint locked")
                return original(source, target)

            with patch.object(Path, "replace", locked), patch("evolve.sleep"):
                for _ in range(60):
                    w.step()
                failures = 2
                save(w, path)
                self.assertFalse(pending_path(path).exists())
                self.assertEqual(resume(path).time, 1)
                for _ in range(60):
                    w.step()
                failures = 6
                save(w, path)
                self.assertTrue(pending_path(path).exists())
                self.assertEqual(resume(path).time, 2)
                save(w, path)
                self.assertFalse(pending_path(path).exists())
                self.assertEqual(resume(path).time, 2)

    def test_brief_chart_lock_retries_silently(self):
        from unittest.mock import patch
        from evolve import run_evolution
        from contextlib import redirect_stdout
        from io import StringIO
        original = Path.replace
        failures = 4

        def locked(source, target):
            nonlocal failures
            if target.suffix == ".html" and failures:
                failures -= 1
                raise PermissionError("brief lock")
            return original(source, target)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.pt"
            output = StringIO()
            with patch.object(Path, "replace", locked), patch("evolve.sleep") as pause, redirect_stdout(output):
                run_evolution(checkpoint=path, headless=True, seconds=3, rabbits=21, foxes=0)
            self.assertEqual(pause.call_count, 2)
            self.assertNotIn("Chart", output.getvalue())
            self.assertIn("Updated at 3 simulated seconds", path.with_suffix(".html").read_text())

    def test_rescue_mutation_mix_across_resume(self):
        from unittest.mock import patch
        from evolve import new_world, save, resume
        w = new_world(rabbits=21, foxes=1, food=0, catch_radius=0, mutation_std=0.03)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mix.pt"
            for count, expected in [(1, [0.01, 0.01, 0.04, 0.04, 0.08]),
                                    (5, [0.01, 0.04, 0.04, 0.08, 0.08])]:
                for r in w.sim.rabbits[:count]:
                    r.x, r.y = w.sim.foxes[0].position
                with patch.object(w.trainer, "add", wraps=w.trainer.add) as add:
                    w._interact()
                self.assertEqual([call.kwargs["mutation_std"] for call in add.call_args_list], expected)
                self.assertEqual(len({call.args[1] for call in add.call_args_list}), 5)
                self.assertEqual(w.trainer.c.mutation_std, 0.03)
                save(w, path)
                w = resume(path)

    def test_minute_charts_keep_zeros_and_resume_partial_minutes(self):
        from evolve import new_world, resume, save
        from evolution_report import series, render
        w = new_world(rabbits=21, foxes=0, food=0)
        w.log.event(12, "birth", 1, (0, 0))
        for _ in range(5):
            w.log.event(40, "rescue", 1, (0, 0))
        w.tick = 60 * w.c.physics_hz
        w.log.sample(w)
        w.log.event(61, "birth", 1, (0, 0))
        w.tick += w.c.physics_hz
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.pt"
            save(w, path)
            w = resume(path)
            self.assertEqual(series(w.log), [(1, None, 1, 5)])
            self.assertEqual(w.log.environment[1], (21, 0, 0))
            w.log.rabbit(next(iter(w.lives.values())), 65, False)
            for m in range(2, 11):
                w.tick = m * 60 * w.c.physics_hz
                w.log.sample(w)
            self.assertEqual(series(w.log)[1:3], [(2, 65, 1, 0), (3, 65, 0, 0)])
            report = render(w)
            self.assertEqual(report.count("<svg "), 6)
            self.assertEqual(report.count("<polyline "), 6)
            self.assertIn("Minute 1 | 5 rabbits", report)
            self.assertIn("Minute 2 | 65.00 s", report)
            for m in range(11, 21):
                w.tick = m * 60 * w.c.physics_hz
                w.log.sample(w)
            self.assertIn("(-0.5 vs previous 10 min)", render(w))

    def test_minutes_are_additional_and_output_is_cumulative(self):
        from main import cli, parse_args
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(["--minutes", "1", "--seconds", "60"])
        with tempfile.TemporaryDirectory() as tmp:
            flags = ["--evolve", "--headless", "--checkpoint", str(Path(tmp) / "run.pt")]
            output = StringIO()
            with redirect_stdout(output):
                cli(flags + ["--minutes", "0.05", "--foxes", "0", "--rabbits", "21"])
                cli(flags + ["--minutes", "0.1", "--resume"])
            self.assertIn("9s | 0.15 min | alive", output.getvalue())

    def test_adaptive_targets_and_limits(self):
        from evolve import adapt, difficulty_targets, new_world, resume, save
        self.assertEqual(difficulty_targets(20), (6, 150))
        self.assertEqual(difficulty_targets(25), (6, 150))
        self.assertEqual(difficulty_targets(30), (8, 125))
        self.assertEqual(difficulty_targets(97)[0], 30)
        self.assertEqual(difficulty_targets(127)[0], 40)
        self.assertEqual(difficulty_targets(157)[0], 50)
        self.assertEqual(difficulty_targets(200), (50, 30))
        w = new_world(adaptive=True)
        self.assertEqual((len(w.lives), len(w.sim.foxes), len(w.sim.food)), (30, 8, 125))
        w.tick = 30 * w.c.physics_hz
        w.log.series = [(i, 100) for i in range(1, 31)]
        adapt(w)
        self.assertEqual((len(w.sim.foxes), len(w.sim.food)), (10, 115))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adaptive.pt"
            save(w, path)
            self.assertTrue(resume(path).c.adaptive)
            self.assertFalse(resume(path, adaptive=False).c.adaptive)
        w.log.series = [(i, 21) for i in range(1, 31)]
        adapt(w)
        self.assertEqual((len(w.sim.foxes), len(w.sim.food)), (8, 125))
