import unittest
from random import Random

from main import Config
from neat_genome import FIRST_HIDDEN, Genome, Innovations, INPUTS, OUTPUTS


class GenomeTests(unittest.TestCase):
    def setUp(self):
        self.registry = Innovations()
        self.parent = Genome.founder(self.registry, Random(1))

    def test_founders_dense_independent_and_homologous(self):
        other = Genome.founder(self.registry, Random(2))
        self.assertEqual(len(self.parent.genes), 104)
        self.assertEqual(len(self.parent.biases), 8)
        self.assertEqual(self.parent.hidden_order(), ())
        self.assertEqual(set(self.registry.edges), {(i, j) for i in INPUTS for j in OUTPUTS})
        for k, edge in self.parent.genes.items():
            self.assertTrue(edge.enabled)
            self.assertEqual(edge[:2], other.genes[k][:2])
            self.assertNotEqual(edge.weight, other.genes[k].weight)
        self.assertFalse(self.parent.add_edge(self.registry, Random(0)))

    def test_split_reuses_innovations_and_keeps_disabled_gene(self):
        settings = Config(weight_rate=0, bias_rate=0, toggle_rate=0, node_rate=1, connection_rate=0)
        child, changes = self.parent.offspring(self.registry, Random(44), settings)
        sibling, _ = self.parent.offspring(self.registry, Random(44), settings)
        self.assertEqual(child, sibling)
        self.assertEqual(changes, 1)
        self.assertEqual(len(self.registry.edges), 106)
        self.assertEqual(len(self.registry.splits), 1)
        k, node = next(iter(self.registry.splits.items()))
        edge = self.parent.genes[k]
        self.assertTrue(edge.enabled)
        self.assertFalse(child.genes[k].enabled)
        self.assertEqual(node, FIRST_HIDDEN)
        self.assertEqual(child.genes[self.registry.edges[edge.source, node]].weight, 1.0)
        self.assertEqual(child.genes[self.registry.edges[node, edge.target]].weight, edge.weight)
        self.assertEqual(child, Genome.from_state(child.state_dict()))

    def test_parametric_mutations_and_toggling_never_change_parent(self):
        settings = Config(weight_rate=1, bias_rate=1, toggle_rate=1, node_rate=0, connection_rate=0)
        child, changes = self.parent.offspring(self.registry, Random(13), settings)
        self.assertEqual(changes, 1)
        self.assertEqual(sum(not g.enabled for g in child.genes.values()), 1)
        self.assertNotEqual(child.biases, self.parent.biases)
        self.assertTrue(all(g.weight != self.parent.genes[k].weight for k, g in child.genes.items()))
        self.assertEqual(self.parent, Genome.founder(self.registry, Random(1)))

    def test_many_splits_and_toggles_stay_acyclic(self):
        rng = Random(92)
        genome = self.parent
        settings = Config(node_rate=1, connection_rate=1, toggle_rate=1)
        for _ in range(40):
            genome, changes = genome.offspring(self.registry, rng, settings)
            self.assertEqual(changes, 3)
            order = (*INPUTS, *genome.hidden_order(), *OUTPUTS)
            for k, g in genome.genes.items():
                self.assertLess(order.index(g.source), order.index(g.target))
                self.assertEqual(self.registry.edges[g.source, g.target], k)
