import unittest
from math import tanh
from random import Random

import numpy as np

from animals import RABBIT_TURNS
from main import Config
from neat_genome import Connection, Genome, Innovations, INPUTS, OUTPUTS
from neat_network import Network
from neat_trainer import NeatTrainer


class NetworkTests(unittest.TestCase):
    def test_dense_forward(self):
        genome = Genome.founder(Innovations(), Random(19))
        x = tuple(i / 13 for i in INPUTS)
        expected = [sum(x[g.source] * g.weight for g in genome.genes.values() if g.target == n)
                    for n in OUTPUTS]
        np.testing.assert_allclose(Network(genome)(x), expected)

    def test_topological_forward_skips_disabled_edges(self):
        biases = {n: 0.0 for n in OUTPUTS}
        biases.update({21: 0.1, 22: 0.2, 13: 0.3})
        genes = {0: Connection(0, 13, 100.0, False), 1: Connection(0, 22, 0.4),
                 2: Connection(22, 21, 0.5), 3: Connection(21, 13, -1.5)}
        result = Network(Genome(biases, genes))([1.0] * 13)
        expected = 0.3 - 1.5 * tanh(0.1 + 0.5 * tanh(0.6))
        np.testing.assert_allclose(result, [expected] + [0.0] * 7)

    def test_argmax_and_sampling_use_separate_random_streams(self):
        for temperature in (0, 0.1):
            trainer = NeatTrainer(Config(temperature=temperature))
            trainer.add(8)
            state = trainer.generator.getstate()
            turns = trainer.turn_rng.getstate()
            result = trainer.actions({8: [(0.0,) * 13]})[8]
            self.assertIn(result.turn_deg, RABBIT_TURNS)
            self.assertEqual(result.speed, trainer.c.rabbit_speed)
            self.assertEqual(trainer.generator.getstate(), state)
            self.assertEqual(trainer.turn_rng.getstate() == turns, temperature == 0)
            if temperature == 0:
                self.assertEqual(result.turn_deg, 0.0)
