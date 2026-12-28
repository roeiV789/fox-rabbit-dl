"""Per-run logging. A disabled logger never creates any directories or files."""

import csv
import json
import math
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import perf_counter, process_time


class RunLog:
    def __init__(self, config, map_title, grid):
        self.directory = None
        self.files = ExitStack()
        self.births = self.caught = self.meals = self.decisions = 0
        self.rescue_births = 0
        self.founder_births = 0  # Births by the starting rabbits only, no grandchildren
        self.brain_seconds = 0.0
        self.start = perf_counter()
        self.cpu_start = process_time()
        self.transitions = None
        self.series = []
        self.lifetimes = []
        self.life_curve = []
        # Cumulative counters at complete minute boundaries, before any initial rescue.
        self.minutes = [(0.0, 0, 0, None)]
        self.environment = {}
        self.initial = config.rabbits
        if not config.save_results:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.directory = (
            Path(config.output_dir) / f"{stamp}_{config.rabbit_brain}_{config.learning}"
        )
        self.directory.mkdir(exist_ok=False, parents=True)
        try:
            self._json("config.json", asdict(config))
            import numpy as np

            np.save(self.directory / "map.npy", grid, allow_pickle=False)
            self.events = self._csv("events.csv", "seconds,event,rabbit_id,other_id,x,y")
            self.population = self._csv(
                "population.csv", "seconds,rabbits,foxes,food,births,caught,meals"
            )
            self.lineage = self._csv(
                "rabbits.csv", "id,parent,generation,born,end,alive,meals,offspring,reward"
            )
            if config.record_transitions:
                self.transitions = self._open("decisions.jsonl")
        except Exception:
            self.files.close()
            raise

    def _open(self, name):
        return self.files.enter_context(
            (self.directory / name).open("w", encoding="utf-8", newline="")
        )

    def _csv(self, name, header):
        writer = csv.writer(self._open(name))
        writer.writerow(header.split(","))
        return writer

    def _json(self, name, data):
        (self.directory / name).write_text(
            json.dumps(data, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8"
        )

    def event(self, when, kind, uid, position, other=None):
        if kind == "caught":
            self.caught += 1
        elif kind == "rescue":
            self.rescue_births += 1
        elif kind == "meal":
            self.meals += 1
        elif kind == "birth":
            self.births += 1
            # Founders are created first, so they hold IDs 1..initial.
            if uid <= self.initial:
                self.founder_births += 1
        if self.directory:
            self.events.writerow((round(when, 6), kind, uid, other, *position))

    def action(self, info, when, terminal, truncated):
        if self.transitions is None:
            return
        row = {
            "rabbit": info.uid,
            "start": info.since,
            "end": when,
            "observation": [v if math.isfinite(v) else None for v in info.raw],
            "features": info.brain.history[-1],
            "action": info.action,
            "reward": info.reward,
            "terminal": terminal,
            "truncated": truncated,
        }
        self.transitions.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")

    def rabbit(self, info, when, alive):
        if not alive:
            self.lifetimes.append(when - info.born)
            del self.lifetimes[:-100]
            mean = sum(self.lifetimes) / len(self.lifetimes)
            self.life_curve.append((when, mean))
            del self.life_curve[:-500]
        if self.directory:
            self.lineage.writerow(
                (
                    info.uid,
                    info.parent,
                    info.generation,
                    info.born,
                    when,
                    int(alive),
                    info.meals,
                    info.offspring,
                    info.total_reward,
                )
            )

    def sample(self, world):
        if self.series and self.series[-1][0] == world.time:
            return
        sim = world.sim
        self.series.append((world.time, len(sim.rabbits)))
        if world.c.rescue:
            del self.series[:-120]
            if world.tick == 0:
                self.environment[0] = (len(sim.rabbits), len(sim.foxes), world.c.food)
            elif world.tick % (60 * world.c.physics_hz) == 0:
                lifespan = self.life_curve[-1][1] if self.life_curve else None
                self.minutes.append((world.time, self.births, self.rescue_births, lifespan))
                minute = world.tick // (60 * world.c.physics_hz)
                self.environment[minute] = (len(sim.rabbits), len(sim.foxes), world.c.food)
        if self.directory:
            self.population.writerow(
                (
                    world.time,
                    len(sim.rabbits),
                    len(sim.foxes),
                    len(sim.food),
                    self.births,
                    self.caught,
                    self.meals,
                )
            )

    def finish(self, world, reason):
        self.sample(world)
        trainer = world.trainer
        result = {
            "map": world.title,
            "seed": world.c.seed,
            "reason": reason,
            "seconds": world.time,
            "founders": self.initial,
            "survivors": len(world.sim.rabbits),
            "births": self.births,
            "rescue_births": self.rescue_births,
            "offspring_per_rabbit": self.births / (self.initial + self.births + self.rescue_births),
            "offspring_per_founder": self.births / self.initial,
            # Main comparison metric: direct offspring per starting rabbit.
            "founder_offspring": self.founder_births,
            "direct_offspring_per_founder": self.founder_births / self.initial,
            "caught": self.caught,
            # Rabbits only die by being caught, and some are still alive at the end. Total time
            # lived / deaths counts them too. Averaging only the dead would be too low.
            # Undefined (None) when nobody was caught.
            "life_expectancy": (self.decisions / world.c.decision_hz / self.caught
                                if self.caught else None),
            "meals": self.meals,
            "rabbit_decisions": self.decisions,
            "wall_seconds": perf_counter() - self.start,
            "cpu_seconds": process_time() - self.cpu_start,
            "policy_seconds": self.brain_seconds,
            "optimizer_updates": trainer.updates if trainer else 0,
            "update_seconds": trainer.update_seconds if trainer else 0.0,
        }
        if self.directory:
            self._json("summary.json", result)
        return result


def compare(directory):
    """Export one row per finished run. Keep all settings for controlled comparisons."""
    directory = Path(directory)
    rows = []
    for path in sorted(directory.glob("*/summary.json")):
        config_path = path.with_name("config.json")
        if not config_path.is_file():
            continue
        settings = json.loads(config_path.read_text(encoding="utf-8"))
        result = json.loads(path.read_text(encoding="utf-8"))
        row = {"run": path.parent.name, **result}
        for k, v in settings.items():
            row["config_" + k] = v
        rows.append(row)
    if not rows:
        raise ValueError(f"No run summaries in {directory}")
    output = directory / ("comparison_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv")
    with output.open("x", encoding="utf-8-sig", newline="") as stream:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect experiment results into a comparison CSV")
    parser.add_argument("directory", nargs="?", default="runs")
    try:
        print(compare(parser.parse_args().directory).resolve())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
