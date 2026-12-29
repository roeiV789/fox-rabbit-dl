"""Play the RL test games with other rabbits: an evolved population, or the hand-coded rabbit.

    python run_comparison_test.py genome/evolution.pt --name evolution_1
    python run_comparison_test.py --forage

Same games as run_test.py and run_experiment.py: 100 rabbits, 30 foxes, unseen seeds 2000+,
15/30/50/70/100 carrots; 10 short games (120 s) and 5 long games (1800 s) per carrot count.
Results go to runs/comparison/<name>/test and runs/comparison/<name>/test_1800s.

Evolved populations (Transformer checkpoints from "main.py --evolve", not NEAT):
    - The 100 starting rabbits get networks drawn from the living rabbits in the checkpoint.
      Every network is used before any is used twice. The draw depends only on the game's seed.
    - Nothing evolves during a test: babies copy their parent exactly, and there is no rescue.
    - Every rabbit takes its highest-scoring turn, exactly like the RL test.
    - The training history in the checkpoint is saved as training_history.csv for the plots.
"""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from random import Random

import torch

from main import create_run
from run_test import run_and_save
from train import world_config

OUT = Path(__file__).parent / "runs" / "comparison"
HISTORY_FIELDS = ["minute", "births", "rescue_births", "mean_lifespan", "rabbits", "foxes", "carrots"]


class HandCodedRabbits:
    """The forage rabbit: eats the nearest carrot and always flees from a close fox first."""

    name = "forage"

    def create_world(self, config):
        return create_run(replace(config, rabbit_brain="forage", learning="none"))


class EvolvedPopulation:
    """Many different frozen networks, one per rabbit."""

    name = "evolution"

    def __init__(self, genomes):
        self.genomes = genomes

    def draw(self, count, seed):
        rng = Random(f"founders/{seed}")
        order = []
        while len(order) < count:
            order += rng.sample(range(len(self.genomes)), len(self.genomes))
        return order[:count]

    def create_world(self, config):
        # learning="evolution" gives every rabbit its own network. No noise = exact copies.
        world = create_run(replace(config, rabbit_brain="neural", learning="evolution",
                                   mutation_std=0.0, rescue=False, load_weights=None))
        founders = [life.uid for life in world.lives.values()]
        for uid, genome in zip(founders, self.draw(len(founders), config.seed), strict=True):
            world.trainer.models[uid].load_state_dict(self.genomes[genome])
        # Only the trainer is told this: it then evaluates all networks in one batch, as evolution
        # does. The world itself keeps rescue=False, so no rabbits are ever added.
        world.trainer.c = replace(world.c, rescue=True)
        return world


def load_evolution(path):
    """The living population and the training history from an evolution checkpoint."""
    from evolve import latest_checkpoint
    path = latest_checkpoint(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = state.get("config", {})
    if config.get("learning") != "evolution":
        raise SystemExit(f"{path} is not a Transformer evolution checkpoint "
                         f"(it says {config.get('learning')!r})")
    default = world_config("full")
    if config["history"] != default.history:
        raise SystemExit(f"The checkpoint uses {config['history']} observations, not {default.history}")
    environment = state.get("environment", {})
    history = []
    for seconds, births, rescues, lifespan in state.get("minutes", []):
        minute = round(seconds / 60)
        rabbits, foxes, carrots = environment.get(minute, (None, None, None))
        history.append(dict(zip(HISTORY_FIELDS, (minute, births, rescues, lifespan, rabbits,
                                                 foxes, carrots), strict=True)))
    info = {
        "checkpoint": str(path),
        "simulated_seconds": state["time"],
        "decisions": state["counts"]["decisions"],
        "births": state["counts"]["births"],
        "rescue_births": state["counts"]["rescue_births"],
        "living_rabbits": len(state["rabbits"]),
        "config": config,
    }
    if "long_run" in state:
        info["training"] = state["long_run"]["summary"]
    return EvolvedPopulation([weights for *_, weights in state["rabbits"]]), info, history


def main(argv=None):
    p = argparse.ArgumentParser(description="Test evolved or hand-coded rabbits on the RL test games")
    p.add_argument("checkpoint", nargs="?", help="Evolution checkpoint, e.g. genome/evolution.pt")
    p.add_argument("--forage", action="store_true", help="Test the hand-coded rabbit instead")
    p.add_argument("--name", help="Name of the result folder (default: the checkpoint's file name)")
    p.add_argument("--short-games", type=int, default=10, help="Per carrot count (default 10)")
    p.add_argument("--long-games", type=int, default=5, help="Per carrot count (default 5)")
    p.add_argument("--long-seconds", type=float, default=1800, help="0 skips the long test")
    p.add_argument("--workers", type=int, default=4, help="Games at the same time (default 4)")
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args(argv)
    if args.forage == bool(args.checkpoint):
        p.error("Give either a checkpoint or --forage")
    torch.set_num_threads(1)
    history = None
    if args.forage:
        players, info = HandCodedRabbits(), {}
    else:
        players, info, history = load_evolution(args.checkpoint)
    out = Path(args.out) / (args.name or (players.name if args.forage else Path(args.checkpoint).stem))
    out.mkdir(parents=True, exist_ok=True)
    (out / "info.json").write_text(json.dumps({"player": players.name, **info}, indent=1))
    if history is not None:
        with open(out / "training_history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(history)
    base = world_config("full")
    print(f"=== {out.name}: short test ===", flush=True)
    run_and_save(players, base, args.short_games, out / "test", args.workers, {"model": players.name})
    if args.long_seconds:
        print(f"\n=== {out.name}: long test ({args.long_seconds:g} s per game) ===", flush=True)
        run_and_save(players, replace(base, seconds=args.long_seconds), args.long_games,
                     out / f"test_{args.long_seconds:g}s", args.workers, {"model": players.name})
    return out


if __name__ == "__main__":
    main()
