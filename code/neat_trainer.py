"""Population of independent, asexually inherited NEAT controllers."""
from collections import Counter
from random import Random
from time import perf_counter

import numpy as np

from animals import Action, RABBIT_TURNS
from neat_genome import Genome, Innovations, OUTPUTS
from neat_network import Network
from neat_species import Species, fitness


class NeatTrainer:
    individual = True
    updates = 0
    update_seconds = 0.0

    def __init__(self, config):
        self.c = config
        self.generator = Random(config.seed)
        self.turn_rng = Random(config.seed ^ 0x5455524E)
        self.registry = Innovations()
        self.species = Species()
        self.genomes = {}
        self.networks = {}
        self.minutes = {}
        self.structural_changes = 0
        self.inference_seconds = 0.0
        self.decisions = 0

    def add(self, uid, parent=None, *, mutation_std=None):
        if parent is None:
            genome = Genome.founder(self.registry, self.generator)
        else:
            genome, changes = self.genomes[parent].offspring(self.registry, self.generator, self.c)
            self.structural_changes += changes
        self.genomes[uid] = genome
        self.networks[uid] = Network(genome)
        self.species.assign(uid, self.genomes, self.c.species_threshold)

    def retire(self, uid, rank):
        self.species.remove(uid)
        del self.networks[uid], self.genomes[uid]

    def actions(self, windows):
        if not windows:
            return {}
        start = perf_counter()
        logits = np.array([self.networks[uid](window[-1]) for uid, window in windows.items()])
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite NEAT turn scores")
        if self.c.temperature:
            weights = np.exp((logits - logits.max(axis=1, keepdims=True)) / self.c.temperature)
            cumulative = weights.cumsum(axis=1)
            samples = np.array([self.turn_rng.random() for _ in windows]) * cumulative[:, -1]
            choices = (samples[:, None] >= cumulative).sum(axis=1)
        else:
            choices = logits.argmax(axis=1)
        self.inference_seconds += perf_counter() - start
        self.decisions += len(windows)
        return {uid: Action(self.c.rabbit_speed, RABBIT_TURNS[i])
                for uid, i in zip(windows, choices, strict=True)}

    def outcome(self, uid, reward):
        """No gradient updates. The world records meals, births and age."""

    def end_interval(self, final=False):
        """The policy remains fixed throughout a rabbit's life."""

    def save(self, directory, ranks):
        """Continuous snapshots are handled by evolve.save at decision boundaries."""

    def sample(self, world):
        self.species.refresh(self.genomes, self.c.species_threshold)
        if world.tick % (60 * self.c.physics_hz):
            return
        minute = world.tick // (60 * self.c.physics_hz)
        self.minutes[minute] = self.snapshot(world)
        self.structural_changes = self.decisions = 0
        self.inference_seconds = 0.0

    def snapshot(self, world):
        """Read live values without changing a partial minute or its random streams."""
        hidden = [len(g.biases) - len(OUTPUTS) for g in self.genomes.values()]
        enabled = sum(e.enabled for g in self.genomes.values() for e in g.genes.values())
        scores = [fitness(life, world.time) for life in world.lives.values()]
        n = len(scores)
        return dict(
            hidden=round(sum(hidden) / n, 2), largest=max(hidden),
            connections=round(enabled / n, 2), species=len(self.species.representatives),
            population=dict(Counter(self.species.members.values())),
            mean=round(sum(scores) / n, 2), best=round(max(scores), 2),
            mutations=self.structural_changes,
            inference=round(1e6 * self.inference_seconds / self.decisions, 2) if self.decisions else None)

    def state_dict(self):
        return dict(edges=self.registry.edges, splits=self.registry.splits,
                    members=self.species.members, representatives=self.species.representatives,
                    next_id=self.species.next_id, minutes=self.minutes,
                    structural_changes=self.structural_changes, decisions=self.decisions,
                    inference_seconds=self.inference_seconds,
                    mutations=self.generator.getstate(), turns=self.turn_rng.getstate())

    def restore(self, state, genomes):
        self.registry = Innovations(state["edges"], state["splits"])
        self.species.members = state["members"]
        self.species.representatives = state["representatives"]
        self.species.next_id = state["next_id"]
        self.genomes = {uid: Genome.from_state(data) for uid, data in genomes.items()}
        self.networks = {uid: Network(g) for uid, g in self.genomes.items()}
        self.minutes = state["minutes"]
        self.structural_changes = state["structural_changes"]
        self.decisions = state["decisions"]
        self.inference_seconds = state["inference_seconds"]
        self.generator.setstate(state["mutations"])
        self.turn_rng.setstate(state["turns"])
