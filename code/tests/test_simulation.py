"""Run with python -m unittest -v test_simulation."""

import math
import unittest
from random import Random

from animals import Action, Fox, Rabbit, Target
from simulation import Simulation


class Inputs(unittest.TestCase):
    def test_fox_skips_blocked_prey_and_rechecks_after_movement(self):
        fox = Fox(0.5, 0.5)
        near, far = Rabbit(2.5, 0.5), Rabbit(0.5, 3.5)
        sim = Simulation([fox, near, far], [[2, 0, 2]] + [[2, 2, 2]] * 3)
        self.assertEqual(fox.inputs.rabbit, Target(90, 3))
        far.x, far.y = 1.5, 1.5  # Diagonal touches a water corner.
        sim.update_inputs()
        self.assertEqual(fox.inputs.rabbit, Target())
        near.x, near.y = 0.5, 1.5
        sim.update_inputs()
        self.assertEqual(fox.inputs.rabbit, Target(90, 1))

    def test_relative_bearing_and_order(self):
        rabbit = Rabbit(1, 1, heading_deg=90)
        fox = Fox(5, 1, heading_deg=180)
        other = Rabbit(-2, 1)
        Simulation([rabbit, fox, other], food=[(1, 5)])
        self.assertEqual(rabbit.inputs.as_vector(), (0, 4, 90, 3, -90, 4, 0))
        self.assertEqual(fox.inputs.as_vector(), (0, 4))

    def test_missing_targets_and_self_exclusion(self):
        r, f = Rabbit(0, 0), Fox(1, 2)
        Simulation([r])
        Simulation([f])
        self.assertEqual(r.inputs.as_vector(), (math.inf,) * 6 + (0,))
        self.assertEqual(f.inputs.as_vector(), (math.inf,) * 2)

    def test_distance_limit_and_fox_range(self):
        r = Rabbit(0, 0, vision_range=5)
        other = Rabbit(-5.01, 0)
        f = Fox(1000, 0, heading_deg=180)
        sim = Simulation([r, other, f], food=[(3, 4)])
        self.assertEqual(r.inputs.food.distance, 5)
        self.assertAlmostEqual(r.inputs.food.direction_deg, 53.13010235415598)
        self.assertEqual(r.inputs.rabbit, Target(math.inf, math.inf))
        self.assertEqual(r.inputs.fox, Target(math.inf, math.inf))
        self.assertEqual(f.inputs.rabbit, Target(0, 1000))
        sim.set_food([(3, 4.01)])
        self.assertEqual(r.inputs.food, Target(math.inf, math.inf))

    def test_nearest_of_each_kind(self):
        r = Rabbit(0, 0, vision_range=5)
        sim = Simulation(
            [r, Rabbit(2, 2), Rabbit(0, 1), Fox(0, 5), Fox(0, -3)], food=[(10, 0), (1, 0), (1, 4)]
        )
        self.assertEqual(r.inputs.as_vector(), (0, 1, 90, 1, -90, 3, 0))
        sim.set_food([])
        self.assertEqual(r.inputs.food, Target())

    def test_equal_range_and_same_location(self):
        a = Rabbit(0, 0, vision_range=5)
        b = Rabbit(0, 0, heading_deg=15, vision_range=0)
        Simulation([a, b, Fox(3, 4)])
        self.assertEqual(a.inputs.fox.distance, 5)
        self.assertEqual(a.inputs.rabbit, Target(0, 0))
        self.assertEqual(b.inputs.rabbit, Target(0, 0))

    def test_wrap_around(self):
        r = Rabbit(1, 2, heading_deg=350)
        Simulation([r], food=[(2, 2)])
        self.assertEqual(r.inputs.food.direction_deg, 10)

    def test_inputs_change_after_movement(self):
        a, b = Rabbit(0, 0, vision_range=2), Fox(3, 0, heading_deg=180)
        sim = Simulation([a, b])
        self.assertTrue(math.isinf(a.inputs.fox.distance))
        b.apply_action(Action(1, 0))
        sim.advance(1)
        self.assertAlmostEqual(a.inputs.fox.distance, 2)

    def test_observations_do_not_change_random_decisions(self):
        a = Rabbit(0, 0, rng=Random(123))
        b = Rabbit(0, 0, rng=Random(123))
        sim1 = Simulation([a])
        sim2 = Simulation([b, Fox(1, 2)], food=[(0, 1)])
        self.assertNotEqual(a.inputs, b.inputs)
        for _ in range(20):
            self.assertEqual(sim1.decide()[a], sim2.decide()[b])
            sim1.advance(0.1)
            sim2.advance(0.1)
            self.assertEqual(a.position, b.position)

    def test_all_inputs_before_any_turn(self):
        class Probe(Rabbit):
            def act(self, inputs):
                self.received = inputs
                return Action(1, 90)

        a, b = Probe(0, 0), Probe(1, 0)
        sim = Simulation([a, b])
        sim.decide()
        self.assertEqual(a.received.rabbit, Target(0, 1))
        self.assertAlmostEqual(abs(b.received.rabbit.direction_deg), 180)
        self.assertEqual(a.heading_deg, 90)


class MotionOnLand(unittest.TestCase):
    def test_crossing_water_to_land_in_one_tick(self):
        for animal_type in (Rabbit, Fox):
            a = animal_type(2.5, 0.5)
            sim = Simulation([a], [[2, 2, 1, 0, 1, 2]])
            a.apply_action(Action(2, 0))
            sim.advance(1)
            self.assertAlmostEqual(a.x, 1.5)
            self.assertEqual(a.heading_deg, 180)
            self.assertEqual(a.last_action, Action(2, 0))
            sim.advance(0.25)
            self.assertAlmostEqual(a.x, 1.0)

    def test_two_layers_and_beach(self):
        a = Rabbit(0.5, 0.5)
        sim = Simulation([a], [[[2, 2], [1, 0], [0, 0]]])
        a.apply_action(Action(2, 0))
        sim.advance(0.5)
        self.assertEqual(a.position, (1.5, 0.5))
        sim.advance(0.25)
        self.assertLess(a.x, 2)
        self.assertEqual(a.heading_deg, 180)

    def test_no_cut_across_diagonal(self):
        for grid in ([[2, 0], [0, 2]], [[2, 2], [2, 0]]):
            a = Fox(0.5, 0.5, heading_deg=45)
            sim = Simulation([a], grid)
            a.apply_action(Action(math.sqrt(2), 0))
            sim.advance(0.75)
            self.assertAlmostEqual(a.x, 0.75)
            self.assertAlmostEqual(a.y, 0.75)
            self.assertAlmostEqual(a.heading_deg, 225)

    def test_one_axis_blocked_at_corner(self):
        a = Rabbit(0.5, 0.5, heading_deg=45)
        sim = Simulation([a], [[2, 0], [2, 2]])
        a.apply_action(Action(math.sqrt(2), 0))
        sim.advance(0.75)
        self.assertAlmostEqual(a.x, 0.75)
        self.assertAlmostEqual(a.y, 1.25)
        self.assertAlmostEqual(a.heading_deg, 135)

    def test_no_sticking_at_exact_shore(self):
        a = Rabbit(1, 1.5, heading_deg=180)
        sim = Simulation([a], [[0, 2, 2]] * 3)
        a.apply_action(Action(1, 0))
        sim.advance(0.2)
        self.assertAlmostEqual(a.x, 1.2)
        self.assertAlmostEqual(a.heading_deg, 0)

    def test_repeated_reflections(self):
        a = Fox(0.5, 0.5)
        sim = Simulation([a], [[2]])
        a.apply_action(Action(2, 0))
        sim.advance(10.125)
        self.assertAlmostEqual(a.x, 0.75)
        self.assertEqual(a.speed, 2)
        self.assertEqual(a.heading_deg, 0)

    def test_no_map(self):
        a = Fox(0.5, 0.5, heading_deg=180)
        sim = Simulation([a])
        a.apply_action(Action(3, 0))
        sim.advance(1.5)
        self.assertAlmostEqual(a.x, -4)

    def test_step_independence(self):
        grid = [[0, 1, 1, 2, 0], [0, 1, 0, 2, 2], [0, 2, 2, 2, 0]]
        a, b = Rabbit(1.3, 0.6, heading_deg=37), Rabbit(1.3, 0.6, heading_deg=37)
        single, multi = Simulation([a], grid), Simulation([b], grid)
        for animal in (a, b):
            animal.apply_action(Action(2.9, 0))
        single.advance(5)
        for _ in range(300):
            multi.advance(1 / 60)
        self.assertLess(math.dist(a.position, b.position), 1e-10)
        self.assertAlmostEqual(a.heading_deg, b.heading_deg)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            Simulation([Rabbit(1.5, 0.5)], [[2, 0]])
        with self.assertRaises(ValueError):
            Simulation([Fox(-0.01, 0.1)], [[2, 1]])
        with self.assertRaises(ValueError):
            Rabbit(0, 0, vision_range=-1)
        with self.assertRaises(ValueError):
            Simulation([], [[2, 1], [1]])
        with self.assertRaises(ValueError):
            Simulation([Fox(1, 1)]).advance(-1)


if __name__ == "__main__":
    unittest.main()
