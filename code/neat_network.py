"""Compile each immutable lifetime policy once, including its hidden-node order."""
from math import tanh

import numpy as np

from neat_genome import INPUTS, OUTPUTS


class Network:
    def __init__(self, genome):
        hidden = genome.hidden_order()
        order = {n: i for i, n in enumerate((*INPUTS, *hidden))}
        incoming = {n: [] for n in hidden}
        self.weights = np.zeros((len(OUTPUTS), len(order)))
        self.bias = np.array([genome.biases[n] for n in OUTPUTS])
        for gene in genome.genes.values():
            if not gene.enabled:
                continue
            i = order[gene.source]
            if gene.target in OUTPUTS:
                self.weights[gene.target - OUTPUTS.start, i] = gene.weight
            else:
                incoming[gene.target].append((i, gene.weight))
        self.hidden = [(genome.biases[n], incoming[n]) for n in hidden]

    def __call__(self, features):
        if self.hidden:
            features = list(features)
            for bias, links in self.hidden:
                features.append(tanh(bias + sum(features[i] * w for i, w in links)))
        return self.weights @ np.asarray(features) + self.bias
