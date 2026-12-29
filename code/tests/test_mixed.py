import csv
import importlib.util
import tempfile
import unittest
from collections import Counter

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "Mixed games require PyTorch")
class MixedTests(unittest.TestCase):
    def setUp(self):
        import torch
        from mixed import mixed_world

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.world = mixed_world(42, headless=True, output=folder.name)
        self.addCleanup(self.world.finish)

    def test_start_and_adaptation_without_rescue(self):
        from maps import TERRAIN, SEA
        from mixed import GROUPS

        w = self.world
        t = w.teams
        self.assertEqual(t.alive, {group: 40 for group in GROUPS})
        self.assertTrue(np.any(w.grid[:, :, TERRAIN] == SEA))
        self.assertEqual((w.c.foxes, w.c.food), (38, 31))
        self.assertEqual(len(t.neat_genomes), 40)
        self.assertEqual(sum(group == "Neuroevolution" for group, _ in t.pool), 40)
        seeds = Counter(seed for group, seed in t.sources.values() if group == "RL")
        self.assertEqual(sorted(seeds.values()), [13, 13, 14])
        self.assertFalse(t.learn or t.optimizers or w.c.rescue)
        for _ in range(30 * w.c.physics_hz):
            w.step()
        self.assertLess(w.c.foxes, 38)
        self.assertGreater(w.c.food, 31)
        self.assertEqual(len(w.sim.food) + len(w.respawns), w.c.food)
        self.assertEqual(len(w.sim.foxes), w.c.foxes)
        self.assertEqual(sum(t.alive.values()), len(w.lives))
        for group in GROUPS:
            self.assertEqual(t.alive[group], 40 + t.births[group] - t.caught[group])
        result = w.finish()
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertEqual(result["rescue_births"], 0)
        with (w.log.directory / "teams.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 31)
        self.assertEqual(int(rows[-1]["RL_alive"]), t.alive["RL"])
        with (w.log.directory / "policies.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 120 + result["births"])

    def test_children_share_frozen_policy_and_get_fresh_histories(self):
        import torch
        from mixed import GROUPS
        from evolve import reconfigure

        w = self.world
        t = w.teams
        reconfigure(w, {"foxes": 0, "food": 3})
        parents = [next(r for r, life in w.lives.items() if t.sources[life.uid][0] == g)
                   for g in GROUPS]
        before = {s: [p.detach().clone() for p in net.parameters()] for s, net in t.pool.items()
                  if s[0] != "NEAT"}
        neat_before = {s: net.weights.copy() for s, net in t.pool.items() if s[0] == "NEAT"}
        for r in parents:
            w.lives[r].meals = 2
        w.sim.food = tuple(r.position for r in parents)
        w._choose()
        w._interact()
        self.assertEqual(t.births, {group: 1 for group in GROUPS})
        for life in w.lives.values():
            if life.parent is not None:
                self.assertEqual(t.sources[life.uid], t.sources[life.parent])
                self.assertFalse(life.brain.history)
                if life.uid in t.models:
                    self.assertIs(t.models[life.uid], t.models[life.parent])
        for _ in range(w.c.physics_hz):
            w.step()
        for source, weights in before.items():
            for saved, now in zip(weights, t.pool[source].parameters(), strict=True):
                self.assertFalse(now.requires_grad)
                self.assertTrue(torch.equal(saved, now))
        for source, weights in neat_before.items():
            np.testing.assert_array_equal(weights, t.pool[source].weights)
