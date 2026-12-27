"""Asexual NEAT genomes. Node IDs are shared across one continuous population."""
from dataclasses import dataclass, field
from graphlib import TopologicalSorter
from math import sqrt
from typing import NamedTuple

from animals import RABBIT_TURNS
from brain import FEATURE_COUNT

INPUTS = range(FEATURE_COUNT)
OUTPUTS = range(FEATURE_COUNT, FEATURE_COUNT + len(RABBIT_TURNS))
FIRST_HIDDEN = OUTPUTS.stop


@dataclass
class Innovations:
    """Persistent IDs for homologous edges and splits, including extinct lineages."""
    edges: dict = field(default_factory=dict)
    splits: dict = field(default_factory=dict)

    def edge(self, source, target):
        return self.edges.setdefault((source, target), len(self.edges))

    def split(self, innovation):
        return self.splits.setdefault(innovation, FIRST_HIDDEN + len(self.splits))


class Connection(NamedTuple):
    source: int
    target: int
    weight: float
    enabled: bool = True


@dataclass
class Genome:
    # Node type is implicit in its ID. Inputs have no bias.
    biases: dict[int, float]
    genes: dict[int, Connection]

    @classmethod
    def founder(cls, registry, rng):
        sigma = 1 / sqrt(len(INPUTS))
        genes = {registry.edge(i, j): Connection(i, j, rng.gauss(0, sigma))
                 for i in INPUTS for j in OUTPUTS}
        return cls({j: 0.0 for j in OUTPUTS}, genes)

    def state_dict(self):
        # Only plain containers and numbers for torch's weights-only loader.
        return self.biases, {k: tuple(v) for k, v in self.genes.items()}

    @classmethod
    def from_state(cls, state):
        biases, genes = state
        return cls(biases, {k: Connection(*v) for k, v in genes.items()})

    def hidden_order(self):
        # Keep disabled genes in the DAG so reactivation can never introduce a cycle.
        graph = {n: [] for n in self.biases if n >= FIRST_HIDDEN}
        for g in self.genes.values():
            if g.target in graph and g.source in graph:
                graph[g.target].append(g.source)
        return tuple(TopologicalSorter(graph).static_order())

    def split_edge(self, registry, rng):
        options = [k for k, g in self.genes.items()
                   if g.enabled and registry.splits.get(k) not in self.biases]
        if not options:
            return False
        k = rng.choice(options)
        g = self.genes[k]
        node = registry.split(k)
        self.biases[node] = 0.0
        self.genes[k] = g._replace(enabled=False)
        self.genes[registry.edge(g.source, node)] = Connection(g.source, node, 1.0)
        self.genes[registry.edge(node, g.target)] = Connection(node, g.target, g.weight)
        return True

    def add_edge(self, registry, rng):
        hidden = self.hidden_order()
        existing = {(g.source, g.target) for g in self.genes.values()}
        # Only forward edges. A fully connected founder has no free slots.
        if not hidden:
            return False
        order = {n: i for i, n in enumerate((*INPUTS, *hidden, *OUTPUTS))}
        options = [(i, j) for i in (*INPUTS, *hidden) for j in (*hidden, *OUTPUTS)
                   if order[i] < order[j] and (i, j) not in existing]
        if not options:
            return False
        i, j = rng.choice(options)
        self.genes[registry.edge(i, j)] = Connection(i, j, rng.gauss(0, 1 / sqrt(len(INPUTS))))
        return True

    def offspring(self, registry, rng, config):
        """Copy one parent. Immutable connection tuples can safely be shared."""
        child = Genome(self.biases.copy(), self.genes.copy())
        sigma = config.mutation_std
        if rng.random() < config.weight_rate:
            for k, g in self.genes.items():
                child.genes[k] = g._replace(weight=g.weight + rng.gauss(0, sigma))
        if rng.random() < config.bias_rate:
            for n in self.biases:
                child.biases[n] += rng.gauss(0, sigma)
        changes = 0
        if rng.random() < config.toggle_rate:
            k = rng.choice(list(child.genes))
            g = child.genes[k]
            child.genes[k] = g._replace(enabled=not g.enabled)
            changes += 1
        if rng.random() < config.node_rate:
            changes += child.split_edge(registry, rng)
        if rng.random() < config.connection_rate:
            changes += child.add_edge(registry, rng)
        return child, changes
