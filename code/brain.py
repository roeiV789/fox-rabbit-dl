"""Decision policies and per-rabbit memory. No model, map, display or trainer imports."""

from collections import deque
from math import cos, isfinite, radians, sin

from animals import Action, Fox

FEATURE_COUNT = 12


def encode(inputs, vision):
    """Food, another rabbit, fox. Each target contributes four finite features."""
    features = []
    for angle, distance in inputs:
        if not isfinite(distance):
            features.extend((0.0, 0.0, 0.0, 0.0))
        else:
            theta = radians(angle)
            scale = vision if 0 < vision < float("inf") else 1 + distance
            features.extend((sin(theta), cos(theta), min(1.0, distance / scale), 1.0))
    return tuple(features)


class Brain:
    """One short observation history per rabbit, independent of its model's weights."""

    def __init__(self, history):
        self.history = deque(maxlen=history)

    def observe(self, rabbit):
        self.history.append(encode(rabbit.inputs, rabbit.vision_range))
        return tuple(self.history)


def chase(fox, config):
    target = fox.inputs.rabbit
    if not isfinite(target.distance):
        return Action(0.0, 0.0)
    cruise = config.fox_cruise_fraction
    closeness = max(0.0, 1.0 - target.distance / config.fox_sprint_range)
    speed = fox.max_speed * (cruise + (1.0 - cruise) * closeness)
    # Once close, avoid overshooting the last observed location by a long distance.
    return Action(min(speed, target.distance * config.decision_hz), target.direction_deg)


def forage(rabbit, config):
    """Optional hand-coded baseline for testing food and reproduction."""
    food, _, fox = rabbit.inputs
    if fox.distance <= config.flee_range:
        turn = (fox.direction_deg % 360.0) - 180.0
        return Action(rabbit.max_speed, turn)
    if isfinite(food.distance):
        return Action(min(rabbit.max_speed, food.distance * config.decision_hz), food.direction_deg)
    return Action(0.75 * rabbit.max_speed, rabbit.rng.uniform(-18, 18))


def decide(animals, config):
    """Collect all commands against one snapshot. Neural actions are batched separately."""
    commands = {}
    for animal in animals:
        is_fox = isinstance(animal, Fox)
        policy = config.fox_brain if is_fox else config.rabbit_brain
        if policy == "random":
            commands[animal] = animal.act(animal.inputs)
        elif policy == "chase":
            commands[animal] = chase(animal, config)
        elif policy == "forage":
            commands[animal] = forage(animal, config)
        elif policy != "neural":
            raise ValueError(f"Unknown policy {policy!r}")
    return commands
