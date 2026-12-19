"""Decision policies and per-rabbit memory. No model, map, display or trainer imports."""

from collections import deque
from math import cos, hypot, isfinite, radians, sin

from animals import Action, Fox

FEATURE_COUNT = 13


def encode(inputs, vision, meals_per_birth=1):
    """Food, another rabbit, fox, then progress to the next birth.

    Each target contributes four finite features. The last feature is carrots eaten
    since the last birth divided by meals_per_birth, so it stays in [0, 1).
    """
    features = []
    for angle, distance in (inputs.food, inputs.rabbit, inputs.fox):
        if not isfinite(distance):
            features.extend((0.0, 0.0, 0.0, 0.0))
        else:
            theta = radians(angle)
            scale = vision if 0 < vision < float("inf") else 1 + distance
            features.extend((sin(theta), cos(theta), min(1.0, distance / scale), 1.0))
    features.append(inputs.carrots_eaten / meals_per_birth)
    return tuple(features)


class Brain:
    """One short observation history per rabbit, independent of its model's weights."""

    def __init__(self, history, meals_per_birth=1):
        self.history = deque(maxlen=history)
        self.meals_per_birth = meals_per_birth

    def observe(self, rabbit):
        self.history.append(encode(rabbit.inputs, rabbit.vision_range, self.meals_per_birth))
        return tuple(self.history)


def spread_turn(fox, foxes, terrain, step):
    """Steer away from a nearby fox, breaking ties randomly when aligned."""
    target = fox.inputs.rabbit
    radius = 2.0
    if target.distance <= 1.0:
        return target.direction_deg
    heading = radians(fox.heading_deg + target.direction_deg)
    ux, uy = cos(heading), sin(heading)
    nearest = radius
    for other in foxes:
        if other is fox:
            continue
        dx, dy = other.x - fox.x, other.y - fox.y
        distance = hypot(dx, dy)
        if distance < nearest:
            nearest = distance
            lateral = ux * dy - uy * dx
    if nearest == radius:
        return target.direction_deg

    side = fox.rng.choice((-1, 1)) if abs(lateral) < 0.1 else (-1 if lateral > 0 else 1)
    strength = (1 - nearest / radius) * min(1.0, target.distance - 1.0)
    offset = side * fox.rng.uniform(30, 65) * strength
    if terrain is not None:
        angle = heading + radians(offset)
        end = fox.x + step * cos(angle), fox.y + step * sin(angle)
        prey = fox.x + target.distance * ux, fox.y + target.distance * uy
        if not terrain.clear_path(fox.position, end) or not terrain.clear_path(end, prey):
            return target.direction_deg
    return (target.direction_deg + offset + 180) % 360 - 180


def chase(fox, config, foxes=(), terrain=None):
    target = fox.inputs.rabbit
    cruise = config.rabbit_speed * config.fox_cruise_fraction
    if not isfinite(target.distance):
        # Wander forward with gradual turns. Terrain movement reflects at shores.
        return Action(min(fox.max_speed, cruise), fox.rng.uniform(-25, 25))
    # Interpolate on either side of the distance where both speeds match.
    far = config.fox_sprint_range
    match = config.fox_match_distance
    close = config.fox_close_distance
    if target.distance >= match:
        t = max(0.0, (far - target.distance) / (far - match))
        speed = cruise + t * (config.rabbit_speed - cruise)
    else:
        t = min(1.0, (match - target.distance) / (match - close))
        speed = config.rabbit_speed + t * (config.fox_chase_speed - config.rabbit_speed)
    # Once close, avoid overshooting the last observed location by a long distance.
    speed = min(fox.max_speed, speed, target.distance * config.decision_hz)
    return Action(speed, spread_turn(fox, foxes, terrain, speed / config.decision_hz))


def forage(rabbit, config):
    """Optional hand-coded baseline for testing food and reproduction."""
    food, fox = rabbit.inputs.food, rabbit.inputs.fox
    if fox.distance <= config.flee_range:
        turn = (fox.direction_deg % 360.0) - 180.0
        return Action(rabbit.max_speed, turn)
    if isfinite(food.distance):
        return Action(min(rabbit.max_speed, food.distance * config.decision_hz), food.direction_deg)
    return Action(0.75 * rabbit.max_speed, rabbit.rng.uniform(-18, 18))


def decide(animals, config, terrain=None):
    """Collect all commands against one snapshot. Neural actions are batched separately."""
    animals = tuple(animals)
    foxes = [animal for animal in animals if isinstance(animal, Fox)]
    commands = {}
    for animal in animals:
        is_fox = isinstance(animal, Fox)
        policy = config.fox_brain if is_fox else config.rabbit_brain
        if policy == "random":
            commands[animal] = animal.act(animal.inputs)
        elif policy == "chase":
            commands[animal] = chase(animal, config, foxes, terrain)
        elif policy == "forage":
            commands[animal] = forage(animal, config)
        elif policy != "neural":
            raise ValueError(f"Unknown policy {policy!r}")
    return commands
