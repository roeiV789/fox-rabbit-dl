"""Which simulations we train, validate and test on. Shared by RL and evolution.

A run is defined by a seed (start positions and carrot placements) and a carrot count
(the food ratio, with the default 100 rabbits). The seed ranges never overlap, so
validation and test runs always use placements the network has never trained on.
"""

from dataclasses import dataclass, replace
from random import Random

TRAIN_SEEDS = range(0, 1000)
VALIDATION_SEEDS = range(1000, 1050)
TEST_SEEDS = range(2000, 2050)

TRAIN_FOOD = (30, 70)  # Inclusive range, drawn per training run
VALIDATION_FOOD = (30, 50, 70)
TEST_FOOD_SAME_RANGE = (30, 50, 70)
TEST_FOOD_OUTSIDE_RANGE = (15, 100)


@dataclass(frozen=True)
class RunSpec:
    """One simulation: which split it belongs to, its seed and its carrot count."""

    split: str
    seed: int
    food: int

    def config(self, base):
        return replace(base, seed=self.seed, food=self.food)


def train_runs(count, stream=0):
    """A fixed, repeatable list of training runs.

    The stream number picks a different order of seeds and carrot counts, so repeated
    trainings (for error bars) see different runs, while each one is reproducible.
    """
    rng = Random(f"train/{stream}")
    seeds = list(TRAIN_SEEDS)
    rng.shuffle(seeds)
    low, high = TRAIN_FOOD
    return [
        RunSpec("train", seeds[i % len(seeds)], rng.randint(low, high)) for i in range(count)
    ]


def _grid(split, seeds, foods):
    return [RunSpec(split, seed, food) for food in foods for seed in seeds]


def validation_runs(seeds_per_food=len(VALIDATION_SEEDS)):
    return _grid("validation", list(VALIDATION_SEEDS)[:seeds_per_food], VALIDATION_FOOD)


def test_runs(seeds_per_food=len(TEST_SEEDS)):
    seeds = list(TEST_SEEDS)[:seeds_per_food]
    return _grid("test_same_range", seeds, TEST_FOOD_SAME_RANGE) + _grid(
        "test_outside_range", seeds, TEST_FOOD_OUTSIDE_RANGE
    )
