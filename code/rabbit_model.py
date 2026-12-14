"""The single extension point for the future network. No architecture is specified here.

Replace build_model with a factory returning a fresh torch.nn.Module. It is called
with keyword arguments feature_count and history. The module receives two tensors:

    observations     float32  [batch, history, feature_count]
    valid_steps      bool     [batch, history]    True = real, False = left padding

Return one floating-point tensor of shape [batch, 2]. These are unrestricted means
in action space before speed sigmoid and turn tanh. The policy adapter handles
scaling, exploration and learning. A model that uses only the newest observation
can read observations[:, -1]. No sequence architecture or value head is required.

All modules run on CPU by default. Keep the forward pass deterministic in eval mode.
"""


def build_model(*, feature_count: int, history: int):
    raise RuntimeError(
        "Rabbit model intentionally undefined. Implement build_model in rabbit_model.py "
        "or choose --rabbit random / --rabbit forage with --learning none."
    )
