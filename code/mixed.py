"""One island shared by three frozen rabbit populations."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from random import Random, SystemRandom

import numpy as np
import torch

from animals import Action, RABBIT_TURNS
from evolve import adapt, difficulty_targets
from main import Config, create_run, validate
from neat_genome import Genome
from neat_network import Network
from training import Trainer

CODE = Path(__file__).resolve().parent
RESULTS = CODE.parent / "results"
GROUPS = ("RL", "Neuroevolution", "NEAT")
PER_GROUP = 40


class FrozenTeams(Trainer):
    """No optimizer. Each rabbit refers to one immutable policy in the shared pool."""

    def __init__(self, config):
        if config.learning != "none" or config.rescue or config.save_weights:
            raise ValueError("Mixed games require frozen policies and no rescue")
        super().__init__(config)
        self.models.clear()
        self.pool = {}
        self.neat_genomes = {}
        self.species_ids = {}
        self.sources = {}
        self.births = Counter()
        self.caught = Counter()
        self.alive = Counter()
        self.paths = []
        rng = Random(f"teams/{config.seed}")

        def load(relative):
            self.paths.append(relative)
            return torch.load(RESULTS / relative, map_location="cpu", weights_only=True)

        def transformer(weights):
            model = deepcopy(self.base)
            model.load_state_dict(weights)
            return model.eval().requires_grad_(False)

        seeds = rng.sample(range(3), 3)
        for seed in seeds:
            weights = load(f"final/data/rl/seed{seed}/penalty/model_best.pt")
            self.pool["RL", seed] = transformer(weights)
        founders = [("RL", seeds[i % 3]) for i in range(PER_GROUP)]
        for group, path, method in (
            ("Neuroevolution", "neuroevolution/evolution_seed42.pt", "evolution"),
            ("NEAT", "neat/neat_seed42_headless.pt", "neat"),
        ):
            state = load("adaptive_seed42/" + path)
            if state["config"]["learning"] != method or len(state["rabbits"]) < PER_GROUP:
                raise ValueError(f"Expected at least {PER_GROUP} trained {group} rabbits")
            for _, life, _, weights in rng.sample(state["rabbits"], PER_GROUP):
                source = group, life["uid"]
                founders.append(source)
                if method == "neat":
                    genome = Genome.from_state(weights)
                    self.neat_genomes[source] = genome
                    self.species_ids[source] = state["neat"]["members"][life["uid"]]
                    self.pool[source] = Network(genome)
                else:
                    self.pool[source] = transformer(weights)
        rng.shuffle(founders)
        self.founders = iter(founders)

    def add(self, uid, parent=None, *, mutation_std=None):
        source = next(self.founders) if parent is None else self.sources[parent]
        self.sources[uid] = source
        group = source[0]
        self.alive[group] += 1
        if parent is not None:
            self.births[group] += 1
        if group != "NEAT":
            self._register(uid, self.pool[source])

    def retire(self, uid, rank):
        group = self.sources[uid][0]
        self.alive[group] -= 1
        self.caught[group] += 1
        if uid in self.models:
            del self.models[uid]
            self._population = None

    @torch.no_grad()
    def actions(self, windows):
        ids = [uid for uid in windows if uid in self.models]
        choices = {}
        if ids:
            if self.batch_genomes and len(ids) >= 8:
                scores = self._population_logits(ids, windows)
            else:
                scores = torch.cat([self._logits(uid, [windows[uid]]) for uid in ids])
            choices.update(zip(ids, scores.argmax(dim=1).tolist(), strict=True))
        for uid, history in windows.items():
            if uid not in self.models:
                scores = self.pool[self.sources[uid]](history[-1])
                if not np.isfinite(scores).all():
                    raise ValueError("Non-finite NEAT turn scores")
                choices[uid] = int(scores.argmax())
        return {uid: Action(self.c.rabbit_speed, RABBIT_TURNS[i]) for uid, i in choices.items()}

    def totals(self):
        return {g: dict(alive=self.alive[g], births=self.births[g], caught=self.caught[g])
                for g in GROUPS}


def mixed_world(seed, minutes=30, speed=1, headless=False, limit=200, output=CODE / "runs" / "mixed"):
    count = PER_GROUP * len(GROUPS)
    foxes, food = difficulty_targets(count)
    config = Config(seed=seed, map_source="random", rabbits=count, rabbit_limit=limit,
                    rabbit_brain="neural", learning="none", mutation_std=0, rescue=False,
                    foxes=foxes, food=food, adaptive=True, seconds=minutes * 60,
                    graphics=not headless, speed=speed, save_weights=False,
                    output_dir=str(output) if output else "", save_results=bool(output))
    validate(config)
    teams = FrozenTeams(config)
    world = create_run(config, trainer=teams)
    world.teams = teams
    log = world.log
    if log.directory:
        log._json("policies.json", dict(checkpoints=teams.paths, groups=GROUPS,
                                        founders_per_group=PER_GROUP, turns="argmax"))
        stats = log._csv("teams.csv", "seconds,foxes,food," + ",".join(
            f"{group}_{key}" for group in GROUPS for key in ("alive", "births", "caught")))
        lineage = log._csv("policies.csv", "rabbit_id,group,source_seed_or_uid")
    recorded = 0
    last_tick = -1

    def record(w):
        nonlocal recorded, last_tick
        if not log.directory or w.tick == last_tick:
            return
        for uid in range(recorded + 1, w.next_uid):
            lineage.writerow((uid, *teams.sources[uid]))
        recorded, last_tick = w.next_uid - 1, w.tick
        stats.writerow([w.time, w.c.foxes, w.c.food,
                        *(v for row in teams.totals().values() for v in row.values())])

    def boundary(w):
        if not w.done and w.tick % (30 * w.c.physics_hz) == 0:
            adapt(w)
        if w.done or w.tick % w.c.physics_hz == 0:
            record(w)

    record(world)
    world.on_boundary = boundary
    world.record_teams = record
    return world


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SystemRandom().randrange(1_000_000_000))
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--rabbit-limit", type=int, default=200)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    world = mixed_world(args.seed, args.minutes, args.speed, args.headless, args.rabbit_limit)
    print(f"Island seed {args.seed} | 40 per team | {world.log.directory}", flush=True)
    reason = "interrupted"
    try:
        if args.headless:
            while not world.done:
                world.step()
            reason = world.done
        else:
            from viewer import play
            reason = play(world)
    except KeyboardInterrupt:
        pass
    finally:
        world.record_teams(world)
        world.log._json("team_summary.json", world.teams.totals())
        world.finish(reason)
    for team, counts in world.teams.totals().items():
        print(team, counts)


if __name__ == "__main__":
    main()
