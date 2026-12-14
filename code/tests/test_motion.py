import math
import subprocess
import sys
import unittest
from pathlib import Path
from random import Random

from animals import Action, Fox, Rabbit


class Motion(unittest.TestCase):
    def test_pure_import(self):
        # Run in a fresh interpreter so test runners can load their own dependencies.
        script = """
import sys
import animals
import simulation
modules = {'pygame', 'maps', 'run_map', 'numpy', 'torch', 'renderer', 'map_draw'}
loaded = modules.intersection(sys.modules)
if loaded:
    raise RuntimeError(f'Unexpected dependencies: {loaded}')
"""
        subprocess.run(
            [sys.executable, "-S", "-B", "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

    def test_independence(self):
        a, b, c = Rabbit(0, 0), Rabbit(0, 0), Fox(0, 0)
        self.assertIsNot(a.rng, b.rng)
        a.apply_action(Action(1, 90))
        a.advance(0.25)
        c.apply_action(Action(1, -90))
        c.advance(0.25)
        self.assertAlmostEqual(a.y, 0.25)
        self.assertEqual(b.position, (0.0, 0.0))
        self.assertEqual(b.speed, 0.0)
        self.assertEqual(b.heading_deg, 0.0)
        self.assertAlmostEqual(c.y, -0.25)

    def test_signed_turns_once(self):
        a = Rabbit(10, 5)
        a.apply_action(Action(speed=2, turn_deg=90))
        a.advance(0.25)
        self.assertEqual(a.position, (10.0, 5.5))
        a.advance(0.25)
        self.assertEqual(a.position, (10.0, 6.0))
        self.assertEqual(a.heading_deg, 90)
        a.apply_action(Action(1, -90))
        a.advance(0.25)
        self.assertEqual(a.position, (10.25, 6.0))

    def test_rotation_without_speed(self):
        b = Fox(1.25, -0.35, heading_deg=350)
        b.apply_action(Action(0, 25))
        b.advance(100)
        self.assertEqual(b.heading_deg, 15)
        self.assertEqual(b.position, (1.25, -0.35))
        b.apply_action(Action(0, -45))
        self.assertEqual(b.heading_deg, 330)
        b.apply_action(Action(0, 180))
        self.assertEqual(b.heading_deg, 150)
        b.apply_action(Action(0, -180))
        self.assertEqual(b.heading_deg, 330)

    def test_input_limits(self):
        for body, limit in [
            (Rabbit(0, 0), 3),
            (Fox(0, 0), 4),
            (Rabbit(0, 0, max_speed=1.7), 1.7),
            (Fox(0, 0, max_speed=0), 0),
        ]:
            body.apply_action(Action(100, 200))
            self.assertEqual(body.last_action, (limit, 180))
            body.apply_action(Action(-1, -230))
            self.assertEqual(body.last_action, (0, -180))

    def test_predict_without_moving(self):
        a = Fox(2.1, 5.3)
        a.apply_action(Action(3, 45))
        p = a.position_after(1 / 60)
        self.assertEqual(a.position, (2.1, 5.3))
        self.assertAlmostEqual(math.dist(p, a.position), 0.05)
        a.advance(1 / 60)
        self.assertEqual(a.position, p)
        a.advance(0)
        self.assertEqual(a.position, p)

    def test_invalid_values(self):
        for n in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                Rabbit(0, n)
            with self.assertRaises(ValueError):
                Fox(0, 0, max_speed=n)
            a = Rabbit(1, 2)
            with self.assertRaises(ValueError):
                a.apply_action(Action(n, 3))
            with self.assertRaises(ValueError):
                a.apply_action(Action(2, n))
            with self.assertRaises(ValueError):
                a.advance(n)
            self.assertEqual((a.position, a.speed, a.heading_deg), ((1, 2), 0, 0))
        with self.assertRaises(ValueError):
            Fox(1, 2, max_speed=-0.01)
        with self.assertRaises(ValueError):
            Rabbit(1, 2).advance(-1)

    def test_random_policy(self):
        for cls in [Rabbit, Fox]:
            b = cls(0, 0, rng=Random(21))
            other = cls(0, 0, rng=Random(21))
            for _ in range(5000):
                cmd = b.act()
                speed, delta = cmd
                self.assertEqual(other.act(), cmd)
                self.assertTrue(0 <= speed <= b.max_speed)
                self.assertTrue(-180 <= delta <= 180)
            self.assertEqual((b.position, b.heading_deg, b.speed), ((0, 0), 0, 0))

    def test_step_size_invariance(self):
        bodies = [Fox(4, -2, heading_deg=340) for _ in range(4)]
        rng = Random(50)
        for _ in range(200):
            a = Action(rng.uniform(0, 4), rng.uniform(-180, 180))
            for b, count in zip(bodies, [1, 30, 60, 120]):
                b.apply_action(a)
                for _ in range(count):
                    b.advance(1 / count)
        for b in bodies[1:]:
            self.assertEqual(b.heading_deg, bodies[0].heading_deg)
            self.assertLess(math.dist(b.position, bodies[0].position), 1e-9)


if __name__ == "__main__":
    unittest.main()
