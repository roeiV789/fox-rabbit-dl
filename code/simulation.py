"""Headless movement and sensing. Run 'py simulation.py' for a numerical demo.

Simulation(animals) uses an unbounded plane. Pass grid=... to enable terrain.
Coordinates are (x, y) in tile units and the map is indexed as grid[row, column].
This module needs only animals.py and the Python standard library.
"""

from collections.abc import Iterable
from math import atan2, cos, degrees, floor, hypot, inf, isfinite, nextafter, radians, sin
from random import Random

from animals import Action, Animal, Fox, FoxInputs, Rabbit, Target

Point = tuple[float, float]
SEA, SAND, GRASS = 0, 1, 2


def nearest(observer: Animal, positions: Iterable[Point], radius: float = inf, *, terrain=None) -> Target:
    """Return the nearest visible target. Equal distances keep the first candidate."""
    best = None
    best_distance = inf
    for x, y in positions:
        dx, dy = x - observer.x, y - observer.y
        distance = hypot(dx, dy)
        if distance <= radius and distance < best_distance:
            if terrain is not None and not terrain.clear_path(observer.position, (x, y)):
                continue
            best, best_distance = (dx, dy), distance

    if best is None:
        return Target()  # (inf, inf)
    if best_distance == 0:
        return Target(0.0, 0.0)  # No preferred bearing for coincident positions.
    dx, dy = best
    bearing = degrees(atan2(dy, dx))
    return Target((bearing - observer.heading_deg + 180.0) % 360.0 - 180.0, best_distance)


class Terrain:
    """Read a 2D terrain array or a map with [terrain, decoration] cells once."""

    def __init__(self, grid):
        if hasattr(grid, "tolist"):
            grid = grid.tolist()
        self.land = []
        for row in grid:
            line = []
            for cell in row:
                kind = cell[0] if isinstance(cell, (tuple, list)) else cell
                if kind not in (SEA, SAND, GRASS):
                    raise ValueError(f"Unknown terrain code {kind!r}")
                line.append(kind != SEA)
            self.land.append(line)
        if not self.land or not self.land[0]:
            raise ValueError("The terrain must be nonempty")
        self.open_field = all(map(all, self.land))
        self.width, self.height = len(self.land[0]), len(self.land)
        if any(len(row) != self.width for row in self.land):
            raise ValueError("Terrain rows must have the same width")

    def is_land(self, col: int, row: int) -> bool:
        return 0 <= col < self.width and 0 <= row < self.height and self.land[row][col]

    def clear_path(self, p: Point, q: Point) -> bool:
        """Check every crossed cell, including both sides of a diagonal corner."""
        x, y = p
        if (self.open_field and 0 <= x < self.width and 0 <= y < self.height
                and 0 <= q[0] < self.width and 0 <= q[1] < self.height):
            return True
        dx, dy = q[0] - x, q[1] - y
        col, row = floor(x), floor(y)
        to_col, to_row = floor(q[0]), floor(q[1])
        sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
        land = self.is_land
        while (col, row) != (to_col, to_row):
            tx = (col + (sx > 0) - x) / dx if col != to_col else inf
            ty = (row + (sy > 0) - y) / dy if row != to_row else inf
            if tx <= ty + 1e-12:
                if not land(col + sx, row):
                    return False
                if abs(tx - ty) <= 1e-12 and not land(col, row + sy):
                    return False
                col += sx
            if ty <= tx + 1e-12:
                row += sy
                if not land(col, row):
                    return False
        return True

    def check_position(self, animal: Animal) -> None:
        if not self.is_land(floor(animal.x), floor(animal.y)):
            raise ValueError(f"{type(animal).__name__} must start on land, got {animal.position}")

    def move(self, animal: Animal, dt: float) -> None:
        """Trace the animal's center across cell edges, reflecting at water or borders."""
        self.check_position(animal)
        remaining = animal.speed * dt
        if not isfinite(remaining) or remaining < 0:
            raise ValueError("Travel distance must be finite and nonnegative")
        if remaining == 0:
            return

        x, y = animal.position
        col, row = floor(x), floor(y)
        angle = radians(animal.heading_deg)
        ux, uy = cos(angle), sin(angle)
        # Suppress floating-point noise in cardinal directions such as cos(90°).
        if abs(ux) < 1e-15:
            ux = 0.0
        if abs(uy) < 1e-15:
            uy = 0.0
        # An interior step cannot hit a boundary. Avoid tracing and clamping
        # the segment unless the endpoint actually reaches a cell edge.
        end_x, end_y = x + remaining * ux, y + remaining * uy
        if col < end_x < col + 1 and row < end_y < row + 1:
            animal.x, animal.y = end_x, end_y
            return
        reflected = False

        while remaining > 0:
            sx = 1 if ux > 0 else -1
            sy = 1 if uy > 0 else -1
            edge_x = col + (sx > 0)
            edge_y = row + (sy > 0)
            # Distances to the next vertical and horizontal grid lines.
            tx = (edge_x - x) / ux if ux else inf
            ty = (edge_y - y) / uy if uy else inf
            travel = min(tx, ty)
            if travel > remaining:
                x += remaining * ux
                y += remaining * uy
                break

            cross_x = tx <= travel + 1e-12
            cross_y = ty <= travel + 1e-12
            x = float(edge_x) if cross_x else x + travel * ux
            y = float(edge_y) if cross_y else y + travel * uy
            remaining -= travel

            block_x = cross_x and not self.is_land(col + sx, row)
            block_y = cross_y and not self.is_land(col, row + sy)
            # At a corner both edges and the diagonal must be safe to cross.
            diagonal = cross_x and cross_y and not block_x and not block_y
            if diagonal and not self.is_land(col + sx, row + sy):
                block_x = block_y = True

            if block_x:
                ux = -ux
            elif cross_x:
                col += sx
            if block_y:
                uy = -uy
            elif cross_y:
                row += sy
            reflected |= block_x or block_y
            # Keep moving with the remaining distance, even after a collision.

        # An endpoint exactly on an edge belongs to the last safe cell.
        animal.x = min(max(float(col), x), nextafter(col + 1.0, -inf))
        animal.y = min(max(float(row), y), nextafter(row + 1.0, -inf))
        if reflected:
            animal.heading_deg = degrees(atan2(uy, ux)) % 360.0


class Simulation:
    """Keep sensing and terrain outside the agents' decision policy."""

    def __init__(self, animals: Iterable[Rabbit | Fox], grid=None, food: Iterable[Point] = ()):
        self.terrain = Terrain(grid) if grid is not None else None
        self.set_animals(animals)
        self.time = 0.0
        self.set_food(food)

    def set_animals(self, animals: Iterable[Rabbit | Fox]) -> None:
        """Update membership after a birth or death. Call update_inputs before deciding."""
        self.animals = tuple(animals)
        self.rabbits = tuple(a for a in self.animals if isinstance(a, Rabbit))
        self.foxes = tuple(a for a in self.animals if isinstance(a, Fox))
        if len(self.rabbits) + len(self.foxes) != len(self.animals):
            raise TypeError("Use Rabbit and Fox instances")
        if len(set(self.animals)) != len(self.animals):
            raise ValueError("Each animal instance must appear only once")
        if self.terrain is not None:
            for animal in self.animals:
                self.terrain.check_position(animal)

    def set_food(self, positions: Iterable[Point]) -> None:
        """Supply explicit coordinates for now. Nothing spawns or disappears automatically."""
        points = tuple((float(x), float(y)) for x, y in positions)
        if any(not isfinite(x) or not isfinite(y) for x, y in points):
            raise ValueError("Food coordinates must be finite")
        self.food = points
        self.update_inputs()

    def update_inputs(self) -> None:
        """Sense one shared state. Rabbit vision is a 360-degree radius."""
        rabbits = [(r, r.position) for r in self.rabbits]
        foxes = [f.position for f in self.foxes]
        for r in self.rabbits:
            others = (pos for other, pos in rabbits if other is not r)
            r.inputs = r.inputs._replace(
                food=nearest(r, self.food, r.vision_range),
                rabbit=nearest(r, others, r.vision_range),
                fox=nearest(r, foxes, r.vision_range),
            )
        for f in self.foxes:
            positions = (pos for _, pos in rabbits)
            f.inputs = FoxInputs(rabbit=nearest(f, positions, terrain=self.terrain))

    def decide(self) -> dict[Animal, Action]:
        """Collect every action before applying any relative turn."""
        self.update_inputs()
        actions = {a: a.act(a.inputs) for a in self.animals}
        for animal, action in actions.items():
            animal.apply_action(action)
        return actions

    def advance(self, dt: float, *, sense: bool = True) -> None:
        """Hold current commands for dt simulated seconds, optionally refresh inputs."""
        dt = float(dt)
        if not isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        for animal in self.animals:
            if self.terrain is None:
                animal.advance(dt)
            else:
                self.terrain.move(animal, dt)
        self.time += dt
        if sense:
            self.update_inputs()


def demo() -> None:
    # A straight shore at x=5. A water tile separates two strips of land.
    grid = [[2, 2, 2, 2, 1, 0, 1, 2] for _ in range(5)]
    rabbit = Rabbit(4.5, 2.5, vision_range=3.0, rng=Random(11))
    other = Rabbit(2.5, 3.5, rng=Random(12))
    fox = Fox(0.5, 2.5, rng=Random(13))
    sim = Simulation([rabbit, other, fox], grid=grid)
    print("Rabbit inputs (food, other rabbit, fox)", rabbit.inputs)
    print("Fox inputs (nearest rabbit)", fox.inputs)
    sim.set_food([(3.5, 1.5)])  # One manual test point.
    print("Rabbit with food", rabbit.inputs.as_vector())

    rabbit.apply_action(Action(speed=2.0, turn_deg=0.0))
    print("\nShore at x=5.0")
    print("time     x      y      heading")
    for _ in range(6):
        sim.advance(0.2)
        print(f"{sim.time:4.1f}   {rabbit.x:5.2f}  {rabbit.y:5.2f}   {rabbit.heading_deg:6.1f}")

    print("\nRandom decisions (inputs are passed but ignored)")
    for animal, action in sim.decide().items():
        print(type(animal).__name__, action)


if __name__ == "__main__":
    demo()
