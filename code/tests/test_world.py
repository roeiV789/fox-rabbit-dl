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

from animals import RABBIT_TURNS, Fox, FoxInputs, RabbitInputs, Target, snap_turn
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
        self.assertEqual(vector[-3:], (1, 1, 0))
        a = create_run(replace(self.c, foxes=0, history=2))
        while not a.done:
            a.step()
        i, j = a.lives.values()
        self.assertEqual(len(i.brain.history), 2)
        self.assertIsNot(i.brain.history, j.brain.history)
        a.finish()

    def test_crowded_foxes_split_reproducibly(self):
        def run_pack():
            world = create_run(replace(self.c, rabbits=1, foxes=6, food=0))
            rabbit = world.sim.rabbits[0]
            rabbit.x, rabbit.y = 18.5, 6.5
            for fox in world.sim.foxes:
                fox.x, fox.y = 4.5, 6.5
            for _ in range(world.c.physics_hz):
                world.step()
            positions = [fox.position for fox in world.sim.foxes]
            world.finish()
            return positions

        positions = run_pack()
        self.assertEqual(positions, run_pack())
        self.assertTrue(all(x > 4.5 for x, y in positions))
        self.assertGreater(max(y for x, y in positions) - min(y for x, y in positions), 1)

    def test_crowded_foxes_keep_direct_course_on_narrow_land(self):
        world = World(replace(self.c, rabbits=1, foxes=2, food=0),
                      [[0] * 14, [2] * 14, [0] * 14])
        rabbit = world.sim.rabbits[0]
        rabbit.x, rabbit.y = 12.5, 1.5
        for fox in world.sim.foxes:
            fox.x, fox.y = 1.5, 1.5
        # Any sideways turn here crosses the shore within one decision.
        config = replace(world.c, decision_hz=1)
        world.sim.update_inputs()
        for fox in world.sim.foxes:
            action = chase(fox, config, world.sim.foxes, world.sim.terrain)
            self.assertEqual(action.turn_deg, fox.inputs.rabbit.direction_deg)
            fox.inputs = FoxInputs(Target(10, 0.9))
            self.assertEqual(chase(fox, config, world.sim.foxes).turn_deg, 10)
        world.finish()

    def test_fox_chases_faster_when_close(self):
        for rabbit_speed in (3.0, 4.0):
            world = create_run(replace(self.c, rabbit_speed=rabbit_speed, decision_hz=10))
            fox = world.sim.foxes[0]
            self.assertAlmostEqual(fox.max_speed, 1.5 * rabbit_speed)
            for distance, ratio in [(15, 0.8), (10, 0.8), (7.5, 0.9), (5, 1.0), (3, 1.25), (1, 1.5), (0.8, 1.5)]:
                fox.inputs = FoxInputs(Target(-20, distance))
                action = chase(fox, world.c)
                self.assertAlmostEqual(action.speed, ratio * rabbit_speed)
                self.assertEqual(action.turn_deg, -20)
            world.finish()

    def test_custom_fox_speed_curve(self):
        c = replace(self.c, fox_sprint_range=14, fox_match_distance=6,
                    fox_close_distance=2, fox_cruise_fraction=0.6, fox_sprint_multiplier=1.8)
        world = create_run(c)
        fox = world.sim.foxes[0]
        for distance, ratio in [(14, 0.6), (10, 0.8), (6, 1.0), (4, 1.4), (2, 1.8)]:
            fox.inputs = FoxInputs(Target(0, distance))
            self.assertAlmostEqual(chase(fox, c).speed, ratio * c.rabbit_speed)
        world.finish()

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
            a.sim.update_inputs()
            expected = (i + 1) % 3
            self.assertEqual(parent.inputs.carrots_eaten, expected)
            self.assertEqual(parent.inputs.as_vector()[-1], expected)
            self.assertEqual(encode(parent.inputs, parent.vision_range)[-1], expected)
        child = a.sim.rabbits[1]
        self.assertEqual(child.inputs.carrots_eaten, 0)
        self.assertEqual(a.lives[child].parent, a.lives[parent].uid)
        self.assertEqual(a.lives[child].generation, 1)
        self.assertEqual(len(a.lives[child].brain.history), 0)
        self.assertEqual(a.lives[parent].total_reward, 6 * self.c.food_reward + self.c.birth_reward)
        a.finish()

    def test_fox_wanders_until_rabbit_is_visible(self):
        world = World(replace(self.c, rabbits=1, food=0), [[2, 0, 2], [2, 2, 2]])
        rabbit, fox = world.sim.animals
        rabbit.x, rabbit.y = 2.5, 0.5
        fox.x, fox.y, fox.heading_deg = 0.5, 0.5, 90
        turns = []
        for _ in range(2):
            world.sim.update_inputs()
            self.assertTrue(math.isinf(fox.inputs.rabbit.distance))
            action = chase(fox, world.c)
            self.assertAlmostEqual(action.speed, 2.4)
            self.assertLessEqual(abs(action.turn_deg), 25)
            turns.append(action.turn_deg)
            fox.apply_action(action)
            world.sim.advance(1 / world.c.decision_hz)
        self.assertNotEqual(*turns)
        self.assertGreater(fox.y, 1)
        rabbit.y = 1.5
        world.sim.update_inputs()
        pursuit = chase(fox, world.c)
        self.assertEqual(pursuit.turn_deg, fox.inputs.rabbit.direction_deg)
        self.assertGreater(pursuit.speed, 2.4)
        world.finish()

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
        self.assertFalse(a.sim.terrain.clear_path(r.position, f.position))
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
            self.assertEqual(json.loads(rows[0])["observation"][-3:], [None, None, 0])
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
            {"fox_match_distance": 10},
            {"fox_close_distance": 5},
            {"fox_sprint_multiplier": 0.9},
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


class ScopeDecisionTests(unittest.TestCase):
    """Checks for the agreed scope: constant rabbit speed, flat map, carrot-only reward,
    scaled meal count and the founder-only offspring metric."""

    def setUp(self):
        self.c = Config(
            width=24, height=12, rabbits=3, foxes=1, food=3, seconds=2,
            save_results=False, graphics=False,
        )

    def test_defaults(self):
        c = Config()
        self.assertEqual(c.map_source, "flat")
        self.assertEqual((c.food_reward, c.birth_reward, c.death_reward), (1.0, 0.0, 0.0))
        grid, title = world_map(c.map_source, 8, 4, 0)
        self.assertFalse((grid[:, :, TERRAIN] == SEA).any())

    def test_rabbits_always_move_at_full_speed(self):
        for brain in ("random", "forage"):
            with self.subTest(brain=brain):
                w = create_run(replace(self.c, rabbit_brain=brain))
                for _ in range(30):
                    w.step()
                    for rabbit in w.sim.rabbits:
                        self.assertEqual(rabbit.speed, self.c.rabbit_speed)
                        self.assertIn(rabbit.last_action.turn_deg, RABBIT_TURNS)
                w.finish()

    def test_turns_round_to_the_nearest_allowed_turn(self):
        cases = {0: 0.0, 20: 0.0, 30: 45.0, -60: -45.0, 100: 90.0, 170: 180.0, -170: 180.0, -180: 180.0}
        for turn, expected in cases.items():
            with self.subTest(turn=turn):
                self.assertEqual(snap_turn(turn), expected)

    def test_default_run_length(self):
        self.assertEqual(Config().seconds, 120.0)

    def test_meal_count_is_scaled_in_the_network_input(self):
        inp = RabbitInputs(carrots_eaten=2)
        self.assertAlmostEqual(encode(inp, 10, meals_per_birth=3)[-1], 2 / 3)
        w = create_run(replace(self.c, rabbits=1, foxes=0, rabbit_speed=0, respawn_seconds=3))
        rabbit = w.sim.rabbits[0]
        for _ in range(2):
            w.sim.set_food([rabbit.position])
            w.step()
        w.step()  # Finish the interval so the next decision observes both meals.
        for _ in range(w.c.physics_hz // w.c.decision_hz):
            w.step()
        self.assertAlmostEqual(w.lives[rabbit].brain.history[-1][-1], 2 / 3)
        w.finish()

    def test_direct_offspring_counts_founders_only(self):
        w = create_run(
            replace(self.c, rabbits=1, foxes=0, rabbit_speed=0, meals_per_birth=1,
                    respawn_seconds=3, rabbit_limit=5)
        )
        founder = w.sim.rabbits[0]
        w.sim.set_food([founder.position])
        w.step()  # Founder eats and gives birth.
        child = w.sim.rabbits[1]
        for _ in range(w.c.physics_hz // w.c.decision_hz):
            w.step()  # Child makes its first decision.
        child.x += 5  # Born on top of its parent: move away so only the child reaches the carrot.
        w.sim.set_food([child.position])
        w.step()  # Child eats and gives birth to a grandchild.
        result = w.finish()
        self.assertEqual(result["births"], 2)
        self.assertEqual(result["founder_offspring"], 1)
        self.assertEqual(result["direct_offspring_per_founder"], 1.0)
