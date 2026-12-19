"""A stand-in network until the real architecture is chosen. Not the project's model.

It reads only the newest observation (13 numbers) and maps it to 8 turn scores with
one linear layer. The weights start at zero, so at first every turn is equally likely
and the rabbits behave like random rabbits. It is small and fast, so the batch
generator, training loop and tests can run before the Transformer exists.

Replace it by implementing build_model() in rabbit_model.py and passing that to the
batch generator instead.
"""

import torch

from training import ACTION_SIZE


class PlaceholderModel(torch.nn.Module):
    def __init__(self, feature_count, history):
        super().__init__()
        self.linear = torch.nn.Linear(feature_count, ACTION_SIZE)
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)

    def forward(self, observations, valid_steps):
        # observations: [batch, history, features]. The newest step is always valid.
        return self.linear(observations[:, -1])


def build_placeholder(*, feature_count, history):
    """Same signature as rabbit_model.build_model."""
    return PlaceholderModel(feature_count, history)
