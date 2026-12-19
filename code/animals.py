"""Continuous 2D motion for rabbits and foxes. Run with 'py animals.py' for a demo.

Positions are in world units and time is in simulated seconds. Positive x points
right and positive y points down. Heading 0 points right and +90 points down.
"""

from dataclasses import dataclass, field
from math import cos, inf, isfinite, radians, sin
from random import Random
from typing import NamedTuple

# -------------------------- Settings --------------------------
RABBIT_MAX_SPEED = 3.0  # World units per second
FOX_MAX_SPEED = 4.0
RABBIT_VISION_RANGE = 25.0  # One world unit is one tile when using a grid.

# Demo only. The motion model itself accepts any nonnegative dt.
DECISION_INTERVAL = 1.0  # Simulated seconds between decisions
STEPS_PER_DECISION = 60
DEMO_SEED = 42
# --------------------------------------------------------------


class Target(NamedTuple):
    """Signed bearing from the observer's heading, then straight-line distance."""

    direction_deg: float = inf
    distance: float = inf


class RabbitInputs(NamedTuple):
    food: Target = Target()
    rabbit: Target = Target()
    fox: Target = Target()
    carrots_eaten: int = 0  # Progress in the current reproduction cycle.

    def as_vector(self) -> tuple[float, ...]:
        return (*self.food, *self.rabbit, *self.fox, self.carrots_eaten)


class FoxInputs(NamedTuple):
    rabbit: Target = Target()

    def as_vector(self) -> tuple[float, ...]:
        return tuple(self.rabbit)


# Rabbits choose one of 8 relative turns (degrees, right is positive). Index 0 = straight.
RABBIT_TURNS = (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)


def snap_turn(turn_deg: float) -> float:
    """Round any turn to the nearest allowed rabbit turn. -180 and 180 are the same turn."""
    return min(RABBIT_TURNS, key=lambda t: abs((turn_deg - t + 180.0) % 360.0 - 180.0))


class Action(NamedTuple):
    """The two values produced at one decision."""

    speed: float  # Absolute speed in [0, max_speed]
    turn_deg: float  # Relative turn in [-180, 180]. Right is positive.


@dataclass(eq=False, slots=True)
class Animal:
    """Independent state for one animal moving freely in the plane."""

    x: float
    y: float
    heading_deg: float = 0.0
    max_speed: float = field(kw_only=True)
    rng: Random = field(default_factory=Random, repr=False, kw_only=True)
    last_action: Action = field(default=Action(0.0, 0.0), init=False)

    def __post_init__(self):
        self.x, self.y = float(self.x), float(self.y)
        self.heading_deg = float(self.heading_deg)
        self.max_speed = float(self.max_speed)
        if not all(isfinite(v) for v in (self.x, self.y, self.heading_deg, self.max_speed)):
            raise ValueError("Position, heading and speed limit must be finite")
        if self.max_speed < 0:
            raise ValueError("max_speed must be nonnegative")
        self.heading_deg %= 360.0

    @property
    def position(self) -> tuple[float, float]:
        return self.x, self.y

    @property
    def speed(self) -> float:
        return self.last_action.speed

    def act(self, inputs: RabbitInputs | FoxInputs | None = None) -> Action:
        """Accept observations now. The random policy deliberately ignores them."""
        return Action(
            speed=self.rng.uniform(0.0, self.max_speed),
            turn_deg=self.rng.uniform(-180.0, 180.0),
        )

    def apply_action(self, action: Action) -> None:
        """Set speed and apply a relative turn once, even when stationary."""
        speed, turn = action
        speed, turn = float(speed), float(turn)
        if not isfinite(speed) or not isfinite(turn):
            raise ValueError("Action values must be finite")

        # Bound external commands before changing the state.
        speed = max(0.0, min(self.max_speed, speed))
        turn = max(-180.0, min(180.0, turn))
        self.last_action = Action(speed, turn)
        self.heading_deg = (self.heading_deg + turn) % 360.0

    def position_after(self, dt: float) -> tuple[float, float]:
        """Predict a position without changing state. A world can check it later."""
        dt = float(dt)
        if not isfinite(dt) or dt < 0.0:
            raise ValueError("dt must be finite and nonnegative")
        angle = radians(self.heading_deg)
        distance = self.speed * dt
        return self.x + distance * cos(angle), self.y + distance * sin(angle)

    def advance(self, dt: float) -> None:
        """Free motion. Use Simulation.advance(dt) when a terrain grid is present."""
        self.x, self.y = self.position_after(dt)


@dataclass(eq=False, slots=True)
class Rabbit(Animal):
    max_speed: float = RABBIT_MAX_SPEED
    vision_range: float = field(default=RABBIT_VISION_RANGE, kw_only=True)
    inputs: RabbitInputs = field(default_factory=RabbitInputs, init=False)

    def __post_init__(self):
        Animal.__post_init__(self)
        self.vision_range = float(self.vision_range)
        if not 0.0 <= self.vision_range <= inf:
            raise ValueError("vision_range must be nonnegative")


@dataclass(eq=False, slots=True)
class Fox(Animal):
    max_speed: float = FOX_MAX_SPEED
    inputs: FoxInputs = field(default_factory=FoxInputs, init=False)


def demo() -> None:
    """Simulate three decision intervals and print a few intermediate positions."""
    rabbit = Rabbit(x=10, y=5, rng=Random(DEMO_SEED))
    fox = Fox(x=18, y=9, heading_deg=180, rng=Random(DEMO_SEED + 1))
    animals = [rabbit, fox]
    dt = DECISION_INTERVAL / STEPS_PER_DECISION

    for decision in range(3):
        # All animals decide before any animal moves.
        actions = [animal.act(animal.inputs) for animal in animals]
        print(f"\nDecision {decision + 1}   (speed, turn_deg)")
        for animal, action in zip(animals, actions):
            animal.apply_action(action)
            print(f"  {type(animal).__name__:6}  ({action.speed:.3f}, {action.turn_deg:+.2f})")

        print("  time (s)       rabbit (x, y)           fox (x, y)")
        for step in range(1, STEPS_PER_DECISION + 1):
            for animal in animals:
                animal.advance(dt)
            if (
                step == 1
                or step % max(1, STEPS_PER_DECISION // 4) == 0
                or step == STEPS_PER_DECISION
            ):
                t = decision * DECISION_INTERVAL + step * dt
                print(
                    f"  {t:7.3f}    ({rabbit.x:7.3f}, {rabbit.y:7.3f})"
                    f"    ({fox.x:7.3f}, {fox.y:7.3f})"
                )


if __name__ == "__main__":
    demo()
