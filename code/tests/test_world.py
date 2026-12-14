import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from animals import Fox, FoxInputs, RabbitInputs, Target
from brain import chase, encode
from main import Config, create_run
from maps import SEA, TERRAIN, world_map
from world import World


class EcosystemTests(unittest.TestCase):
    def setUp(self):
        self.c = Config(
            map_source="flat",
            width=24,
            height=12,
            rabbits=2,
            foxes=1,
            food=3,
            seconds=2,
            save_results=False,
            graphics=False,
        )

    def test_reproducibility_and_independent_clocks(self):
        a = create_run(replace(self.c, foxes=0, physics_hz=47, decision_hz=7))
        b = create_run(replace(a.c, fps=12, speed=8.0, graphics=True))
        while not a.done:
            a.step()
            b.step()
        self.assertEqual(a.tick, 94)
        self.assertEqual(a.log.decisions, 28)
        self.assertEqual([x.position for x in a.sim.animals], [x.position for x in b.sim.animals])
        self.assertEqual(a.sim.food, b.sim.food)
        a.finish()
        b.finish()

    def test_headless_does_not_import_graphics_or_torch(self):
        code = """
import sys
from main import Config,run
run(Config(graphics=False,save_results=False,seconds=0.1))
assert not {'pygame','viewer','map_draw','torch','run_map'}.intersection(sys.modules)
"""
        subprocess.run(
            [sys.executable, "-B", "-c", code],
            check=True,
            capture_output=True,
            cwd=Path(__file__).resolve().parents[1],
        )

    def test_history_and_missing_data(self):
        inp = RabbitInputs(food=Target(-90, 5), fox=Target(180, 10))
        vector = encode(inp, 10)
        self.assertTrue(all(map(math.isfinite, vector)))
        self.assertEqual(vector[2:8], (0.5, 1, 0, 0, 0, 0))
        self.assertAlmostEqual(vector[0], -1)
        self.assertEqual(vector[-2:], (1, 1))
        a = create_run(replace(self.c, foxes=0, history=2))
        while not a.done:
            a.step()
        i, j = a.lives.values()
        self.assertEqual(len(i.brain.history), 2)
        self.assertIsNot(i.brain.history, j.brain.history)
        a.finish()

    def test_fox_chases_faster_when_close(self):
        f = Fox(0, 0)
        f.inputs = FoxInputs(Target(-20, 15))
        far = chase(f, self.c)
        f.inputs = FoxInputs(Target(-20, 3))
        close = chase(f, self.c)
        self.assertGreater(close.speed, far.speed)
        self.assertEqual(close.turn_deg, -20)

    def test_only_one_rabbit_owns_a_meal_and_respawn_is_delayed(self):
        a = create_run(replace(self.c, foxes=0, rabbit_speed=0, respawn_seconds=0.5))
        r, s = a.sim.rabbits
        s.x, s.y = r.position
        a.sim.set_food([r.position])
        a.step()
        self.assertEqual(a.log.meals, 1)
        self.assertEqual(len(a.sim.food), 0)
        for _ in range(29):
            a.step()
        self.assertFalse(a.sim.food)
        a.step()
        self.assertEqual(len(a.sim.food), 1)
        a.finish()

    def test_birth_at_threshold_and_cap(self):
        a = create_run(
            replace(self.c, rabbits=1, foxes=0, rabbit_speed=0, rabbit_limit=2, respawn_seconds=3)
        )
        parent = a.sim.rabbits[0]
        for i in range(6):
            a.sim.set_food([parent.position])
            a.step()
            self.assertEqual(a.log.births, int(i >= 2))
        child = a.sim.rabbits[1]
        self.assertEqual(a.lives[child].parent, a.lives[parent].uid)
        self.assertEqual(a.lives[child].generation, 1)
        self.assertEqual(len(a.lives[child].brain.history), 0)
        self.assertEqual(a.lives[parent].total_reward, 6 * self.c.food_reward + self.c.birth_reward)
        a.finish()

    def test_no_capture_or_food_through_water(self):
        c = replace(
            self.c, rabbits=1, food=0, rabbit_speed=0, fox_speed=0, eat_radius=4, catch_radius=4
        )
        a = World(c, [[2, 0, 2]])
        r, f = a.sim.animals
        a.sim.set_food([f.position])
        a.step()
        self.assertTrue(a.sim.rabbits)
        self.assertEqual(a.log.meals, 0)
        self.assertFalse(a._on_land_between(r.position, f.position))
        a.finish()

    def test_capture_has_priority_and_is_terminal(self):
        with tempfile.TemporaryDirectory() as folder:
            a = create_run(
                replace(
                    self.c,
                    rabbits=1,
                    foxes=2,
                    save_results=True,
                    record_transitions=True,
                    output_dir=folder,
                )
            )
            r = a.sim.rabbits[0]
            for fox in a.sim.foxes:
                fox.x, fox.y = r.position
            a.sim.set_food([r.position])
            a.step()
            result = a.finish()
            self.assertEqual(result["reason"], "extinction")
            self.assertEqual(result["caught"], 1)
            self.assertEqual(result["meals"], 0)
            row = json.loads((a.log.directory / "decisions.jsonl").read_text())
            self.assertTrue(row["terminal"])
            self.assertFalse(row["truncated"])
            self.assertEqual(row["reward"], a.c.death_reward)

    def test_log_and_partial_interval(self):
        with tempfile.TemporaryDirectory() as folder:
            a = create_run(
                replace(
                    self.c,
                    foxes=0,
                    save_results=True,
                    record_transitions=True,
                    output_dir=folder,
                    seconds=0.25,
                )
            )
            while not a.done:
                a.step()
            result = a.finish()
            self.assertEqual(a.finish(), result)
            folder = a.log.directory
            self.assertEqual(json.loads((folder / "summary.json").read_text()), result)
            rows = (folder / "decisions.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 4)
            self.assertTrue(json.loads(rows[-1])["truncated"])
            self.assertNotIn("Infinity", str(rows))
            self.assertEqual(json.loads(rows[0])["observation"][-2:], [None, None])
            with (folder / "rabbits.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)
            self.assertEqual(
                result["survivors"], result["founders"] + result["births"] - result["caught"]
            )

    def test_maps_and_seeded_food_on_land(self):
        for source in (*range(1, 9), "random", "flat"):
            with self.subTest(source=source):
                c = replace(self.c, map_source=source, width=256, height=128, food=25, rabbits=15)
                a = create_run(c)
                for _ in range(80):
                    a.step()
                    for animal in a.sim.animals:
                        x, y = animal.position
                        self.assertNotEqual(a.grid[int(y), int(x), TERRAIN], SEA)
                self.assertEqual(len(set(a.sim.food)), len(a.sim.food))
                for x, y in a.sim.food:
                    self.assertNotEqual(a.grid[int(y), int(x), TERRAIN], SEA)
                a.finish()

    def test_one_tile_coast(self):
        for n in range(1, 9):
            terrain = world_map(n, 256, 128, 42)[0][:, :, 0]
            sea = terrain == SEA
            adjacent = np.zeros_like(sea)
            adjacent[:-1] |= sea[1:]
            adjacent[1:] |= sea[:-1]
            adjacent[:, :-1] |= sea[:, 1:]
            adjacent[:, 1:] |= sea[:, :-1]
            np.testing.assert_array_equal(terrain == 1, adjacent & ~sea)

    def test_compare_runs_preserves_input_and_measured_time(self):
        from metrics import compare

        with tempfile.TemporaryDirectory() as folder:
            for source in (1, 2):
                a = create_run(
                    replace(self.c, map_source=source, save_results=True, output_dir=folder)
                )
                a.step()
                a.finish()
            with compare(folder).open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({r["config_map_source"] for r in rows}, {"1", "2"})
            self.assertTrue(all(float(r["seconds"]) < float(r["config_seconds"]) for r in rows))

    def test_invalid_settings(self):
        for options in (
            {"history": 0},
            {"learning": "rl"},
            {"foxes": -1},
            {"speed": 0},
            {"physics_hz": 3, "decision_hz": 5},
            {"food": 1000},
            {"vision": -1},
        ):
            with self.assertRaises(ValueError):
                create_run(replace(self.c, **options))
