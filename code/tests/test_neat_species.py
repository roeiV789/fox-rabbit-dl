import unittest
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

from neat_genome import Genome, Innovations
from neat_species import Species, distance, fitness


class SpeciesTests(unittest.TestCase):
    def test_compatibility_and_replacement_after_death(self):
        registry = Innovations()
        first = Genome.founder(registry, Random(4))
        second = Genome.founder(registry, Random(4))
        second.split_edge(registry, Random(9))
        self.assertEqual(distance(first, first), 0)
        self.assertAlmostEqual(distance(first, second), 12 / 106)
        self.assertEqual(distance(first, second), distance(second, first))
        groups = Species()
        genomes = {1: first, 2: second, 3: first}
        for uid in genomes:
            groups.assign(uid, genomes, 0.1)
        self.assertEqual(groups.members, {1: 1, 2: 2, 3: 1})
        groups.remove(1)
        del genomes[1]
        groups.refresh(genomes, 0.1)
        self.assertEqual(groups.representatives, {1: 3, 2: 2})
        groups.remove(2)
        self.assertEqual(groups.representatives, {1: 3})

    def test_fitness_sharing_for_rescue_only(self):
        groups = Species()
        groups.members = {1: 1, 2: 2, 3: 1}
        lives = [SimpleNamespace(uid=i, meals=4, offspring=1, born=10) for i in groups.members]
        rng = Mock()
        self.assertEqual(fitness(lives[0], 110), 8)
        order = groups.rescue_order(lives, 110, rng)
        rng.choices.side_effect = lambda pool, weights: [weights.index(max(weights))]
        self.assertEqual(next(order).uid, 2)
        self.assertEqual([v.uid for v in order], [1, 3])
        for life in lives:
            life.meals = life.offspring = 0
        self.assertEqual(len(list(groups.rescue_order(lives, 10, Random(7)))), 3)
