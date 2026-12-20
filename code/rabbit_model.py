"""The rabbit's network: a small encoder Transformer, as in the course (DL8, Sequential Tasks).

Each time step of a rabbit's history is one "token" (13 numbers). The model reads the
last `history` steps and outputs one score per allowed turn, like sentiment
classification: a whole sequence in, one decision out.

    observations [batch, history, 13]       valid_steps [batch, history]  (False = padding)
        │
        ├─ embedding: Linear 13 → WIDTH, per step                    (slide 6)
        ├─ + sinusoidal positional encoding, fixed, no weights        (slides 43-44)
        ├─ encoder block × LAYERS                                     (slide 48)
        │     multi-head self-attention, padding steps masked out     (slides 41, 52)
        │     add & LayerNorm  →  per-token MNN (WIDTH → FEEDFORWARD → WIDTH)  →  add & LayerNorm
        ├─ take the newest step's output (it attended to every step)
        └─ Linear WIDTH → 8: one score (logit) per turn in animals.RABBIT_TURNS   (slide 9)

The trainer turns the scores into a turn: it samples from their softmax while learning
and takes the highest score when frozen (slide 12: "sample from the softmax; τ → 0: argmax").

Contract with training.py: build_model(feature_count=..., history=...) returns a fresh
torch.nn.Module; forward(observations, valid_steps) returns a float tensor [batch, 8].
The newest step is always valid, so no row is fully masked. There is no dropout, so the
forward pass is deterministic.
"""

import math

import torch

WIDTH = 32  # Embedding size d
HEADS = 2  # Attention heads (each of size WIDTH / HEADS = 16)
LAYERS = 1  # Encoder blocks
FEEDFORWARD = 64  # Hidden size of the per-token MNN
TURNS = 8  # Must match len(animals.RABBIT_TURNS)


def sinusoidal_encoding(length, width):
    """The original Transformer's positional encoding (Vaswani et al. 2017):
    PE[t, 2i] = sin(t / 10000^(2i/d)),  PE[t, 2i+1] = cos(t / 10000^(2i/d))."""
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    frequency = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
    encoding = torch.zeros(length, width)
    encoding[:, 0::2] = torch.sin(position * frequency)
    encoding[:, 1::2] = torch.cos(position * frequency)
    return encoding


class RabbitTransformer(torch.nn.Module):
    def __init__(self, feature_count, history, width=WIDTH, heads=HEADS, layers=LAYERS,
                 feedforward=FEEDFORWARD, turns=TURNS):
        super().__init__()
        self.embed = torch.nn.Linear(feature_count, width)
        # Fixed, not learned: a buffer is saved with the module but has no weights to train.
        self.register_buffer("position", sinusoidal_encoding(history, width).unsqueeze(0),
                             persistent=False)
        block = torch.nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=feedforward,
            dropout=0.0,
            activation="relu",
            batch_first=True,
            norm_first=False,  # Add & LayerNorm after each sub-layer, as in Vaswani et al.
        )
        self.encoder = torch.nn.TransformerEncoder(block, num_layers=layers,
                                                   enable_nested_tensor=False)
        self.head = torch.nn.Linear(width, turns)
        # Start with all turns equally likely: RL begins as a random rabbit.
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)

    def forward(self, observations, valid_steps):
        x = self.embed(observations) + self.position[:, : observations.shape[1]]
        x = self.encoder(x, src_key_padding_mask=~valid_steps)  # True = ignore this step
        return self.head(x[:, -1])  # Newest step → 8 turn scores


def build_model(*, feature_count: int, history: int):
    return RabbitTransformer(feature_count, history)
