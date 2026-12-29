"""Fixed-step ecosystem. Simulation owns kinematics. World owns the life cycle."""

import math
from collections import deque
from dataclasses import dataclass
from random import Random
from time import perf_counter

import numpy as np

from animals import Action, Fox, Rabbit, snap_turn
from brain import Brain, decide
from maps import SEA, TERRAIN, as_map
from metrics import RunLog
from simulation import Simulation
from training import Trainer


@dataclass
class Life:
    uid: int
    brain: Brain
    born: float
    parent: int | None = None
    generation: int = 0
    meals: int = 0
    offspring: int = 0
    total_reward: float = 0.0
    since: float = 0.0
    reward: float = 0.0
    raw: tuple = ()
    action: Action | None = None

    @property
    def rank(self):
        # Deterministic champion selection. Prefer the smaller ID on exact ties.
        return (self.offspring, self.meals, -self.uid)


def contacts(left, right, radius):
    """All close pairs, closest first. Stable ordering breaks exact ties."""
    if not len(left) or not len(right):
        return ()
    dx = left[:, None, 0] - right[None, :, 0]
    dy = left[:, None, 1] - right[None, :, 1]
    d2 = dx * dx + dy * dy
    rows, cols = np.nonzero(d2 <= radius * radius)
    order = np.argsort(d2[rows, cols], kind="stable")
    return zip(rows[order], cols[order])


class World:
    def __init__(self, config, grid, title="Custom", model_factory=None, trainer=None):
        self.c = c = config
        self.grid = as_map(grid)
        self.title = title
        self.tick = 0
        self.on_boundary = None
        self.limit = max(1, math.ceil(c.seconds * c.physics_hz))
        self.done = None
        self.result = None
        self.in_interval = False
        # Subdivide fast steps for contact detection. Terrain motion checks every edge.
        radii = [r for r in (c.catch_radius, c.eat_radius) if r > 0]
        fox_speed = c.fox_chase_speed if c.fox_brain == 'chase' else c.fox_speed
        distance = (c.rabbit_speed + fox_speed) / c.physics_hz
        self.parts = max(1, math.ceil(distance / min(radii, default=1.0)))
        self.next_uid = 1
        self.lives = {}
        self.respawns = deque()
        self.food_rng = Random(f"food/{c.seed}")
        self.spawn_rng = Random(f"spawn/{c.seed}")
        self.cells = [
            (x + 0.5, y + 0.5) for y, x in np.argwhere(self.grid[:, :, TERRAIN] != SEA).tolist()
        ]
        if c.rabbits + c.foxes + c.food > len(self.cells):
            raise ValueError(
                f"Need {c.rabbits + c.foxes + c.food} distinct land cells. Map has {len(self.cells)}"
            )
        if c.learning == "neat":
            from neat_trainer import NeatTrainer

            if trainer is not None or model_factory is not None:
                raise ValueError("NEAT creates its own per-rabbit networks")
            self.trainer = NeatTrainer(c)
        elif trainer is not None:
            # Reusing a trainer keeps one network learning across many runs.
            if c.rabbit_brain != "neural":
                raise ValueError("A trainer can only be reused with rabbit_brain='neural'")
            if trainer.individual:
                # Per-rabbit networks are keyed by rabbit ID, which restarts every run.
                raise ValueError("Reusing a trainer across runs is supported for 'rl' and 'none' only")
            if trainer.pending or trainer.buffers:
                raise ValueError("The trainer still holds data from an unfinished run")
            self.trainer = trainer
        else:
            self.trainer = Trainer(c, model_factory) if c.rabbit_brain == "neural" else None
        positions = self.spawn_rng.sample(self.cells, c.rabbits + c.foxes + c.food)
        rabbits = [self._rabbit(pos) for pos in positions[: c.rabbits]]
        foxes = []
        for i, pos in enumerate(positions[c.rabbits : c.rabbits + c.foxes]):
            rng = Random(f"fox/{c.seed}/{i}")
            foxes.append(Fox(*pos, heading_deg=rng.uniform(0, 360), max_speed=fox_speed, rng=rng))
        self.fox_ids = {f: i + 1 for i, f in enumerate(foxes)}
        self.sim = Simulation(rabbits + foxes, self.grid, positions[c.rabbits + c.foxes :])
        self.log = RunLog(c, title, self.grid)
        if self.rescue_if_needed():
            self.sim.set_animals([*self.lives, *foxes])
        self.log.sample(self)
        if c.learning == "neat" and c.rescue:
            self.trainer.minutes[0] = self.trainer.snapshot(self)

    @property
    def time(self):
        return self.tick / self.c.physics_hz

    def _rabbit(self, position, parent=None, *, mutation_std=None, register=True):
        uid = self.next_uid
        self.next_uid += 1
        rng = Random(f"rabbit/{self.c.seed}/{uid}")
        a = Rabbit(
            *position,
            heading_deg=rng.uniform(0, 360),
            max_speed=self.c.rabbit_speed,
            vision_range=self.c.vision,
            rng=rng,
        )
        info = Life(uid, Brain(self.c.history, self.c.meals_per_birth), self.time)
        if parent is not None:
            info.parent = parent.uid
            info.generation = parent.generation + 1
        self.lives[a] = info
        if self.trainer and register:
            self.trainer.add(uid, info.parent, mutation_std=mutation_std)
        return a

    def _choose(self):
        start = perf_counter()
        self.sim.update_inputs()
        windows = {}
        for rabbit, info in self.lives.items():
            info.raw = rabbit.inputs.as_vector()
            windows[info.uid] = info.brain.observe(rabbit)
            info.since = self.time
        commands = decide(self.sim.animals, self.c, self.sim.terrain)
        if self.trainer:
            actions = self.trainer.actions(windows)
            for rabbit, info in self.lives.items():
                commands[rabbit] = actions[info.uid]
        # Nothing moves or changes heading until all commands are ready.
        for a, action in commands.items():
            if isinstance(a, Rabbit):
                # Same action space for every rabbit policy: full speed, one of 8 turns.
                action = Action(a.max_speed, snap_turn(action.turn_deg))
            a.apply_action(action)
            if isinstance(a, Rabbit):
                self.lives[a].action = a.last_action
        self.log.decisions += len(windows)
        self.log.brain_seconds += perf_counter() - start
        self.in_interval = True

    def _outcome(self, info, terminal=False, truncated=False):
        if info.action is None:  # A newborn may not have had its first decision yet.
            return
        self.log.action(info, self.time, terminal, truncated)
        if self.trainer:
            self.trainer.outcome(info.uid, info.reward)
        info.action = None
        info.reward = 0.0

    def _end_interval(self, final=False):
        for info in self.lives.values():
            self._outcome(info, truncated=final)
        if self.trainer:
            self.trainer.end_interval(final)
        self.in_interval = False

    def _reward(self, info, value):
        info.reward += value
        info.total_reward += value

    def _replenish(self):
        if not self.respawns or self.respawns[0] > self.tick:
            return
        occupied = set(self.sim.food)
        points = list(self.sim.food)
        while self.respawns and self.respawns[0] <= self.tick:
            self.respawns.popleft()
            # Prefer empty cells, with a bounded fallback on crowded maps.
            for _ in range(30):
                p = self.food_rng.choice(self.cells)
                if p not in occupied:
                    break
            else:
                p = self.food_rng.choice([p for p in self.cells if p not in occupied])
            points.append(p)
            occupied.add(p)
        self.sim.food = tuple(points)

    def rescue_if_needed(self):
        if not self.c.rescue or not 0 < len(self.lives) <= self.c.RESCUE_THRESHOLD:
            return False
        # Choose distinct parents before spawning. Older saves may need multiple
        # groups to cross the threshold. Only the original survivors reproduce.
        groups = 1 + (self.c.RESCUE_THRESHOLD - len(self.lives)) // self.c.RESCUE_SIZE
        parents = list(self.lives.values())
        if self.c.learning == "neat":
            parents = list(self.trainer.species.rescue_order(parents, self.time, self.spawn_rng))
        else:
            self.spawn_rng.shuffle(parents)
        for i in range(groups * self.c.RESCUE_SIZE):
            parent = parents[i % len(parents)]
            for _ in range(64):
                pos = self.spawn_rng.choice(self.cells)
                if all(math.dist(pos, f.position) > self.c.catch_radius for f in self.sim.foxes):
                    break
            # The saved rescue count keeps the cycle aligned across resumes.
            rates = self.c.RESCUE_MUTATIONS
            sigma = None if self.c.learning == "neat" else rates[self.log.rescue_births % len(rates)]
            child = self._rabbit(pos, parent, mutation_std=sigma)
            self.log.event(self.time, "rescue", parent.uid, pos, self.lives[child].uid)

        return True

    def _interact(self):
        sim, c = self.sim, self.c
        rabbits, foxes, food = sim.rabbits, sim.foxes, sim.food
        positions = np.asarray([r.position for r in rabbits])
        predators = np.asarray([f.position for f in foxes])
        removed = set()
        eaten = set()
        births = []
        # Resolve captures before food. Each rabbit can die once, each carrot has one owner.
        for i, j in contacts(positions, predators, c.catch_radius):
            a, fox = rabbits[i], foxes[j]
            if a in removed or not sim.terrain.clear_path(a.position, fox.position):
                continue
            info = self.lives.pop(a)
            removed.add(a)
            self._reward(info, c.death_reward)
            self._outcome(info, terminal=True)
            if self.trainer:
                self.trainer.retire(info.uid, info.rank)
            self.log.event(self.time, "caught", info.uid, a.position, self.fox_ids[fox])
            self.log.rabbit(info, self.time, False)
            # Check after each capture so simultaneous contacts cannot skip the threshold.
            self.rescue_if_needed()

        for i, j in contacts(positions, np.asarray(food), c.eat_radius):
            a = rabbits[i]
            if a in removed or j in eaten or not sim.terrain.clear_path(a.position, food[j]):
                continue
            info = self.lives[a]
            if info.action is None:
                continue  # Newborns start foraging with their first decision.
            info.meals += 1
            a.inputs = a.inputs._replace(carrots_eaten=info.meals % c.meals_per_birth)
            eaten.add(j)
            self._reward(info, c.food_reward)
            self.log.event(self.time, "meal", info.uid, food[j])
            self.respawns.append(self.tick + math.ceil(c.respawn_seconds * c.physics_hz))
            if info.meals % c.meals_per_birth == 0 and len(self.lives) < c.rabbit_limit:
                info.offspring += 1
                self._reward(info, c.birth_reward)
                child = self._rabbit(a.position, info)
                births.append(child)
                self.log.event(self.time, "birth", info.uid, a.position, self.lives[child].uid)
        if eaten:
            sim.food = tuple(p for j, p in enumerate(food) if j not in eaten)
        if removed or births:
            sim.set_animals([*self.lives, *foxes])
        self._replenish()

    def step(self):
        """One fixed physics tick. Rendering and wall-clock delays never affect decisions."""
        if self.done or self.result is not None:
            return
        if not self.in_interval:
            self._choose()
        c = self.c
        self.tick += 1
        for _ in range(self.parts):
            self.sim.advance(1 / (self.parts * c.physics_hz), sense=False)
            self._interact()
            if c.stop_at_limit and len(self.lives) >= c.rabbit_limit:
                self.done = "rabbit_limit"
                break
            if not self.lives:
                self.done = "extinction"
                break
        if not self.done and self.tick >= self.limit:
            self.done = "time_limit"
        # Integer scheduling avoids timer drift, even for non-divisible rates.
        boundary = (
            self.tick * c.decision_hz // c.physics_hz
            != (self.tick - 1) * c.decision_hz // c.physics_hz
        )
        if boundary or self.done:
            self._end_interval(final=bool(self.done))
        if self.tick % c.physics_hz == 0 or self.done:
            self.log.sample(self)
            if c.learning == "neat" and self.lives and self.tick % (30 * c.physics_hz) == 0:
                self.trainer.sample(self)
        if self.on_boundary and not self.in_interval:
            self.on_boundary(self)

    def finish(self, reason="stopped"):
        if self.result is not None:
            return self.result
        try:
            if not self.done:
                self._end_interval(final=True)
                self.done = reason
            for life in self.lives.values():
                self.log.rabbit(life, self.time, True)
            if self.trainer:
                self.trainer.save(self.log.directory, {i.uid: i.rank for i in self.lives.values()})
            self.result = self.log.finish(self, self.done)
            return self.result
        finally:
            self.log.files.close()
