import importlib.util
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from xml.etree import ElementTree

from main import cli, parse_args


@unittest.skipUnless(importlib.util.find_spec("torch"), "Checkpoints require PyTorch")
class NeatEvolutionTests(unittest.TestCase):
    def test_extended_neat_stops_and_restores_all_200_genomes(self):
        import csv
        from unittest.mock import patch
        from evolve import new_world, resume

        w = new_world(neat=True, rabbits=199, foxes=0, food=1, adaptive=True,
                      stop_at_limit=True, node_rate=1, seed=42)
        rabbit = w.sim.rabbits[0]
        w.lives[rabbit].meals = 2
        w.sim.food = (rabbit.position,)
        args = ["--neat", "--adaptive", "--until-minutes", "4000", "--stop-at-limit",
                "--rabbit-limit", "200", "--checkpoint", str(self.path)]
        with patch("evolve.new_world", return_value=w), patch("viewer.play", side_effect=lambda v: v.step()):
            cli(args)
        loaded = resume(self.path, neat=True)
        self.assertEqual(loaded.tick, 1)
        self.assertEqual(len(loaded.trainer.genomes), 200)
        self.assertEqual(loaded.trainer.genomes, w.trainer.genomes)
        self.assertEqual(loaded.trainer.state_dict(), w.trainer.state_dict())
        self.assertEqual(loaded.saved_run["summary"]["stop_reason"], "rabbit_limit")
        self.assertEqual(loaded.saved_run["summary"]["target_seconds"], 240000)
        with self.path.with_suffix(".csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([row["rabbits"] for row in rows], ["199", "200"])
        self.assertEqual(rows[-1]["largest"], "1")
        html = self.path.with_suffix(".html").read_text(encoding="utf8")
        self.assertIn("Network history", html)
        self.assertIn("Best living network", html)
        self.assertIn("Mean hidden neurons", html)
        self.assertIn("NEAT · Seed 42", html)

    def test_graphical_close_resume_and_historical_networks(self):
        from unittest.mock import patch
        from evolve import resume

        def simulate_close(w):
            self.assertTrue(w.c.graphics)
            w.tick = 600 * w.c.physics_hz
            w.log.sample(w)
            w.trainer.sample(w)
            w.on_boundary(w)
            w.step()

        args = ["--neat", "--adaptive", "--until-minutes", "4000", "--stop-at-limit",
                "--checkpoint", str(self.path)]
        with patch("viewer.play", side_effect=simulate_close):
            cli(args + ["--rabbits", "20", "--node-rate", "1"])
        first = resume(self.path)
        self.assertEqual(first.saved_run["summary"]["stop_reason"], "closed")
        gallery = first.saved_run["gallery"]
        self.assertEqual({r["minute"] for r in gallery.values()}, {0, 10})
        self.assertTrue(any(r["hidden"] for r in gallery.values()))
        with patch("viewer.play", side_effect=lambda w: w.step()):
            cli(args + ["--resume"])
        second = resume(self.path)
        self.assertEqual(second.saved_run["gallery"], gallery)
        self.assertGreater(second.tick, first.tick)
        self.assertEqual(second.saved_run["csv"], first.saved_run["csv"])

    def setUp(self):
        import torch
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "population.pt"

    def test_one_parent_per_natural_and_rescue_birth(self):
        from evolve import new_world
        w = new_world(neat=True, rabbits=21, foxes=1, food=0, catch_radius=0,
                      weight_rate=0, bias_rate=0, toggle_rate=0, node_rate=0, connection_rate=0)
        self.assertEqual(w.c.history, 1)
        self.assertEqual(len(w.trainer.genomes), 21)
        rabbit = w.sim.rabbits[0]
        w._choose()
        for i in range(3):
            w.sim.food = (rabbit.position,)
            w._interact()
            self.assertEqual(w.log.births, int(i == 2))
        self.assertEqual(w.lives[w.sim.rabbits[-1]].parent, 1)
        for victim in w.sim.rabbits[1:3]:
            victim.x, victim.y = w.sim.foxes[0].position
        w._interact()
        self.assertEqual(w.log.rescue_births, 5)
        self.assertEqual(sum(l.offspring for l in w.lives.values()), 1)
        self.assertEqual(len({l.parent for l in w.lives.values() if l.uid > 22}), 5)
        genomes = w.trainer.genomes
        self.assertEqual(set(genomes), {l.uid for l in w.lives.values()})
        self.assertEqual(set(genomes), set(w.trainer.species.members))
        for life in w.lives.values():
            if life.parent is not None:
                self.assertEqual(genomes[life.uid], genomes[life.parent])
                self.assertIsNot(genomes[life.uid].genes, genomes[life.parent].genes)

    def test_replay_restores_genomes_innovations_species_and_rng(self):
        import torch
        from evolve import new_world, save, resume
        w = new_world(neat=True, rabbits=21, foxes=1, food=0, width=32, height=32,
                      node_rate=1, connection_rate=1, toggle_rate=1, catch_radius=0)
        # Force a rescue, then a second one immediately after the checkpoint.
        rabbit = w.sim.rabbits[0]
        rabbit.x, rabbit.y = w.sim.foxes[0].position
        w._interact()
        for _ in range(60):
            w.step()
        for r in w.sim.rabbits[:5]:
            r.x, r.y = w.sim.foxes[0].position
        save(w, self.path)
        other = resume(self.path, neat=True)
        self.assertEqual(other.trainer.state_dict(), w.trainer.state_dict())
        self.assertEqual(other.trainer.genomes, w.trainer.genomes)
        snapshots = []
        for world in (w, other):
            world._interact()
            self.assertEqual(world.log.rescue_births, 10)
            for _ in range(2 * world.c.physics_hz):
                world.step()
            save(world, self.path)
            snapshot = torch.load(self.path, weights_only=True)
            # Wall-clock timing is deliberately independent of simulation state.
            snapshot["neat"].pop("inference_seconds")
            snapshots.append(snapshot)
        self.assertEqual(*snapshots)

    def test_command_resume_report_and_mode_guards(self):
        from evolve import resume, new_world, save
        flags = ["--neat", "--checkpoint", str(self.path), "--headless", "--seconds", "1"]
        with redirect_stdout(StringIO()):
            cli(flags + ["--adaptive", "--node-rate", "1", "--rabbits", "20"])
            cli(flags + ["--resume", "--food", "100", "--bias-rate", "0.5"])
            with self.assertRaises(SystemExit):
                cli(flags)
            with self.assertRaisesRegex(SystemExit, "--neat"):
                cli(["--evolve", "--resume", "--checkpoint", str(self.path), "--headless"])
        w = resume(self.path)
        self.assertEqual(w.time, 2)
        self.assertEqual((w.c.food, w.c.node_rate, w.c.bias_rate), (100, 1, 0.5))
        self.assertTrue(w.c.adaptive)
        self.assertEqual(w.trainer.structural_changes, w.log.births + w.log.rescue_births)
        report = self.path.with_suffix(".html").read_text(encoding="utf8")
        self.assertIn("Best living network", report)
        self.assertIn("Population by species", report)
        self.assertIn("Updated at 2 simulated seconds", report)
        save(new_world(rabbits=21), self.path)
        with self.assertRaisesRegex(ValueError, "--evolve"):
            resume(self.path, neat=True)

    def test_minute_stats_survive_resume(self):
        from evolve import new_world, save, resume
        from evolution_report import render
        w = new_world(neat=True, rabbits=20, foxes=0, food=0, node_rate=1,
                      toggle_rate=0, connection_rate=0, species_threshold=0.01)
        w.tick = 60 * w.c.physics_hz
        w.trainer.sample(w)
        w.log.sample(w)
        minute = w.trainer.minutes[1]
        self.assertEqual(minute["mutations"], 5)
        self.assertEqual(minute["largest"], 1)
        self.assertEqual(minute["hidden"], 0.2)
        self.assertEqual(minute["connections"], 104.2)
        self.assertEqual(sum(minute["population"].values()), 25)
        self.assertEqual(w.trainer.structural_changes, 0)
        save(w, self.path)
        w = resume(self.path)
        self.assertEqual(w.trainer.minutes[1], minute)
        html = render(w)
        self.assertIn("Minute 1 | 0.2 nodes", html)
        svgs = re.findall(r"<svg .*?</svg>", html, re.S)
        self.assertEqual(len(svgs), 16)
        for svg in svgs:
            ElementTree.fromstring(svg)

    def test_reject_conflicting_modes_and_invalid_rates(self):
        from evolve import new_world
        for args in (["--evolve", "--neat"], ["--neat", "--learning", "rl"],
                     ["--neat", "--weights", "a.pt"], ["--evolve", "--node-rate", "1"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(args)
        for settings in (dict(node_rate=-0.1), dict(connection_rate=2),
                         dict(weight_rate=float("nan")), dict(species_threshold=0)):
            with self.assertRaises(ValueError):
                new_world(neat=True, **settings)

    def test_picker_and_partial_minute_do_not_mutate_the_run(self):
        from evolve import new_world
        from evolution_report import render, timeline

        w = new_world(neat=True, rabbits=20, foxes=0, food=0, node_rate=1)
        w.tick = 30 * w.c.physics_hz
        before = w.trainer.state_dict()
        html = render(w)
        self.assertEqual(w.trainer.state_dict(), before)
        self.assertEqual(list(w.trainer.minutes), [0])
        self.assertEqual(timeline(w)[-1], (0.5, None, 0, 5, 25, 0, 0))
        payload = re.search(r'<script id="genomes" type="application/json">(.*?)</script>', html)
        data = json.loads(payload.group(1))
        self.assertEqual(set(map(int, data["rabbits"])), set(w.trainer.genomes))
        self.assertEqual(len(data["rabbits"]["1"]["edges"]), 104)
        self.assertEqual(len(data["rabbits"]["21"]["hidden"]), 1)
        self.assertIn("Live at 0.500 min | 5 rabbits", html)
        for chart in re.findall(r"<svg .*?</svg>", html, re.S)[1:]:
            self.assertIn('x="54.00" y="168" text-anchor="middle">0</text>', chart)
            self.assertIn('x="978.00" y="168" text-anchor="middle">0.5</text>', chart)

    def test_history_beyond_one_day_and_legacy_gaps(self):
        from evolve import new_world, resume, save
        from evolution_report import render, timeline

        w = new_world(neat=True, rabbits=21, foxes=0, food=0)
        # Exercise the real sampling and checkpoint code without a day of physics.
        for minute in range(1, 1443):
            w.tick = minute * 60 * w.c.physics_hz
            w.log.sample(w)
            w.trainer.sample(w)
        save(w, self.path)
        w = resume(self.path)
        self.assertEqual(len(w.log.minutes), 1443)
        self.assertEqual(len(w.log.environment), 1443)
        self.assertEqual(len(w.trainer.minutes), 1443)
        self.assertEqual(timeline(w)[0][4:], (21, 0, 0))
        self.assertEqual(timeline(w)[1][0], 1)
        self.assertEqual(timeline(w)[-1][0], 1442)
        # A legacy checkpoint with only the final minute cannot fill earlier gaps.
        w.log.minutes = w.log.minutes[-2:]
        w.log.environment = {1442: w.log.environment[1442]}
        w.trainer.minutes = {1442: w.trainer.minutes[1442]}
        html = render(w)
        self.assertIn("Earlier samples unavailable", html)
        self.assertNotIn("Minute 1 |", html)
        self.assertIn('x="977.36" y="14"', html)
        self.assertIn("Minute 1442 | 21 rabbits", html)
