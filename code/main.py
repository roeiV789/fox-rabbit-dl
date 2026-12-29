"""Meadow Lab. Run py main.py, or py main.py --headless --seconds 30."""

from dataclasses import dataclass, replace


EVOLUTION_TEMPERATURE = 0.1
EVOLUTION_FOXES = 10
ADAPTIVE_MAX_FOXES = 50
NEAT_RATES = ("weight_rate", "bias_rate", "node_rate", "connection_rate", "toggle_rate")


@dataclass(frozen=True)
class Config:
    # ----- Map and population -----
    map_source: int | str = "flat"  # "flat" (all land), 1..8, "random", or a .npy / .csv path
    seed: int = 42
    width: int = 512
    height: int = 256
    rabbits: int = 100
    foxes: int = 30
    food: int = 50
    rabbit_limit: int = 200  # Safety bound for long experiments

    # ----- Rules (distances in cells, time in simulated seconds) -----
    rabbit_speed: float = 3.0  # Constant: rabbits always move at this speed
    fox_speed: float = 4.0  # Random fox policy only
    vision: float = 25.0
    catch_radius: float = 1
    eat_radius: float = 1
    meals_per_birth: int = 3
    respawn_seconds: float = 1.5
    flee_range: float = 7.0  # Used only by the optional forage policy

    # ----- Fox chase speed (distances in tiles, speeds relative to rabbit_speed) -----
    fox_sprint_range: float = 10.0  # At or beyond this distance, cruise
    fox_match_distance: float = 5.0  # Match rabbit speed here
    fox_close_distance: float = 1.0  # At or below this distance, sprint
    fox_cruise_fraction: float = 0.8  # Far away and wandering
    fox_sprint_multiplier: float = 1.5  # Close to prey

    # ----- Independent clocks and display -----
    graphics: bool = True
    seconds: float = 120.0  # Ends before a good policy fills rabbit_limit (~165 s for forage)
    physics_hz: int = 60
    decision_hz: int = 5
    fps: int = 60
    speed: float = 1.0  # Display speed only
    tile_size: int = 5
    show_grid: bool = True
    start_paused: bool = False

    # ----- Policies and learning -----
    rabbit_brain: str = "forage"  # random | forage | neural
    fox_brain: str = "chase"  # chase | random
    learning: str = "none"  # none | evolution | rl | hybrid | neat
    history: int = 16
    # Reward = carrots only. Births follow from meals and death ends future meals,
    # so neither gets an extra bonus or penalty by default.
    food_reward: float = 1.0
    birth_reward: float = 0.0
    death_reward: float = 0.0
    learning_rate: float = 0.001
    mutation_std: float = 0.01
    rescue: bool = False
    adaptive: bool = False
    stop_at_limit: bool = False
    RESCUE_THRESHOLD = 20
    RESCUE_SIZE = 5
    # Alternate 2/2/1 and 1/2/2 across consecutive five-child rescues.
    RESCUE_MUTATIONS = (0.01, 0.01, 0.04, 0.04, 0.08,
                        0.01, 0.04, 0.04, 0.08, 0.08)
    temperature: float = 0.0  # Continuous evolution only. Zero selects argmax.
    discount: float = 0.99
    rollout_steps: int = 32
    load_weights: str | None = None
    save_weights: bool = True

    # ----- Experiment output -----
    save_results: bool = True
    record_transitions: bool = False  # One JSON line per rabbit decision, can be large
    output_dir: str = "runs"

    # NEAT mutation probabilities per child, shared by natural and rescue births.
    weight_rate: float = 0.8
    bias_rate: float = 0.2
    node_rate: float = 0.03
    connection_rate: float = 0.05
    toggle_rate: float = 0.01
    species_threshold: float = 0.36

    @property
    def fox_chase_speed(self):
        return self.fox_sprint_multiplier * self.rabbit_speed


# No Pygame or PyTorch import is needed to run a normal headless experiment.
def validate(c):
    import math

    for key, value in vars(c).items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
    for key in (
        "width",
        "height",
        "rabbits",
        "rabbit_limit",
        "meals_per_birth",
        "physics_hz",
        "decision_hz",
        "fps",
        "tile_size",
        "history",
        "rollout_steps",
    ):
        value = getattr(c, key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("seed", "foxes", "food"):
        if type(getattr(c, key)) is not int or getattr(c, key) < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("seconds", "speed", "fox_sprint_range", "learning_rate"):
        if getattr(c, key) <= 0:
            raise ValueError(f"{key} must be positive")
    for key in (
        "rabbit_speed",
        "fox_speed",
        "vision",
        "eat_radius",
        "catch_radius",
        "respawn_seconds",
        "mutation_std",
        "flee_range",
    ):
        if getattr(c, key) < 0:
            raise ValueError(f"{key} must be nonnegative")
    if c.adaptive:
        frozen = c.learning == "none" and c.rabbit_brain == "neural"
        if not (c.rescue or frozen):
            raise ValueError("Adaptive difficulty requires evolution or frozen neural policies")
        if c.width * c.height < max(c.foxes, ADAPTIVE_MAX_FOXES) + max(c.food, 150) + 1:
            raise ValueError("Adaptive evolution requires sufficient space for foxes and food")
    if c.temperature < 0 or (c.temperature and not c.rescue):
        raise ValueError("Use a nonnegative --temperature with --evolve or --neat")
    if c.rescue and (c.learning not in ("evolution", "neat") or c.rabbits < 4 or c.rabbit_limit < c.RESCUE_THRESHOLD + c.RESCUE_SIZE):
        raise ValueError("Rescue needs evolution, at least 4 founders and capacity for 25")
    if c.rabbits > c.rabbit_limit:
        raise ValueError("rabbit_limit must be at least the initial rabbit count")
    if c.decision_hz > c.physics_hz:
        raise ValueError("decision_hz must be at most physics_hz")
    if not (0 <= c.discount <= 1 and 0 <= c.fox_cruise_fraction <= 1):
        raise ValueError("discount and fox_cruise_fraction must be between 0 and 1")
    if not 0 <= c.fox_close_distance < c.fox_match_distance < c.fox_sprint_range:
        raise ValueError("Require 0 <= fox_close_distance < fox_match_distance < fox_sprint_range")
    if c.fox_sprint_multiplier < 1:
        raise ValueError("fox_sprint_multiplier must be at least 1")
    if c.rabbit_brain not in ("random", "forage", "neural") or c.fox_brain not in (
        "random",
        "chase",
    ):
        raise ValueError("Unknown brain. See Config in main.py")
    if c.learning == "neat":
        if c.load_weights or c.history != 1:
            raise ValueError("NEAT uses a single observation and its own checkpoints")
        if any(not 0 <= getattr(c, key) <= 1 for key in NEAT_RATES) or c.species_threshold <= 0:
            raise ValueError("NEAT rates must be in [0, 1] and --species-threshold must be positive")
    if c.learning not in ("none", "rl", "evolution", "hybrid", "neat"):
        raise ValueError("Unknown learning method")
    if (c.learning != "none" or c.load_weights) and c.rabbit_brain != "neural":
        raise ValueError("Learning and weight loading require rabbit_brain='neural' and a model")
    if c.seed >= 2**63:
        raise ValueError("seed must fit in a nonnegative signed 64-bit integer")


def create_run(config, model_factory=None, trainer=None):
    """Construct one experiment. A custom model factory can be injected by a notebook.

    Pass an existing trainer to keep the same network (and optimizer) across runs.
    """
    from maps import world_map
    from world import World

    validate(config)
    grid, title = world_map(config.map_source, config.width, config.height, config.seed)
    return World(config, grid, title, model_factory, trainer=trainer)


def run(config, model_factory=None):
    while True:
        result, again = _run_once(config, model_factory)
        if not again:
            return result


def _run_once(config, model_factory):
    world = create_run(config, model_factory)
    reason = "interrupted"
    try:
        if config.graphics:
            from viewer import play

            reason = play(world)
        else:
            while not world.done:
                world.step()
            reason = world.done
    finally:
        result = world.finish(reason)
    print(
        f"{world.title} | {reason} | {world.time:.2f}s | "
        f"rabbits {result['survivors']} | births {result['births']} | "
        f"caught {result['caught']} | meals {result['meals']}"
    )
    if world.log.directory:
        print("Results", world.log.directory.resolve())
    return result, reason == "restart"


def parse_args(argv=None):
    import argparse

    p = argparse.ArgumentParser(description="Run the Meadow Lab predator-prey simulation.")
    p.add_argument("--headless", action="store_true", help="Run as fast as possible without Pygame")
    p.add_argument("--map", dest="map_source", help="1..8, random, flat, .npy or .csv")
    p.add_argument("--seed", type=int)
    duration = p.add_mutually_exclusive_group()
    duration.add_argument("--minutes", type=float, help="Simulated minutes to run, added to saved time on resume")
    duration.add_argument("--seconds", type=float, help="Run duration in simulated seconds")
    duration.add_argument("--until-hours", type=float, help="Absolute evolution target in simulated hours")
    duration.add_argument("--until-minutes", type=float, help="Absolute evolution target in simulated minutes")
    p.add_argument("--rabbits", type=int)
    p.add_argument("--foxes", type=int)
    p.add_argument("--food", type=int)
    p.add_argument("--rabbit", dest="rabbit_brain", choices=("random", "forage", "neural"))
    p.add_argument("--fox", dest="fox_brain", choices=("random", "chase"))
    p.add_argument("--learning", choices=("none", "rl", "evolution", "hybrid", "neat"))
    p.add_argument("--weights", dest="load_weights")
    p.add_argument("--record", action="store_true", help="Log all rabbit decisions as JSONL")
    p.add_argument("--no-save", action="store_true", help="Do not create any run files")
    p.add_argument("--output-dir")
    p.add_argument(
        "--all-maps", action="store_true", help="Run eight separate headless evaluations"
    )
    p.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=None,
                   help="Adjust foxes and food every 30 simulation seconds with --evolve or --neat")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--evolve", action="store_true", help="Continuous Transformer evolution with rescue and autosave")
    mode.add_argument("--neat", action="store_true", help="Continuous asexual NEAT with rescue and autosave")
    for key in NEAT_RATES:
        p.add_argument("--" + key.replace("_", "-"), type=float,
                       help=f"NEAT probability per child (default {getattr(Config, key)})")
    p.add_argument("--species-threshold", type=float, help="NEAT compatibility threshold (default 0.36)")
    p.add_argument("--mutation-std", type=float, help="Noise for NEAT children (0.1) or Transformer founders and natural births (0.01)")
    p.add_argument("--temperature", type=float, help=f"Evolution turn sampling (default {EVOLUTION_TEMPERATURE}, 0 = argmax)")
    p.add_argument("--rabbit-limit", type=int)
    p.add_argument("--stop-at-limit", action="store_true", default=None,
                   help="Save and stop extended evolution at the first full population")
    p.add_argument("--keep-awake", action="store_true",
                   help="Ask Windows to prevent idle sleep during this --until-hours run")
    p.add_argument("--meals-per-birth", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--speed", type=float, help="Display speed multiplier")
    p.add_argument("--resume", action="store_true",
                   help="Continue evolution, optionally changing --foxes, --food, --mutation-std or --rabbit-limit")
    p.add_argument("--checkpoint", help="Snapshot (default code/genome/evolution.pt or code/genome/neat.pt)")
    p.add_argument("--every", type=int, help="Autosave interval in simulated seconds")
    args = vars(p.parse_args(argv))
    target_minutes = args.pop("until_minutes")
    if target_minutes is not None:
        args["until_hours"] = target_minutes / 60
    minutes = args.pop("minutes")
    if minutes is not None:
        args["seconds"] = round(minutes * 60, 10)
    evolve = args.pop("evolve")
    neat = args.pop("neat") or args["learning"] == "neat"
    if not args["keep_awake"]:
        args.pop("keep_awake")
    elif args["until_hours"] is None:
        p.error("--keep-awake requires --until-hours or --until-minutes")
    if args["stop_at_limit"] and args["until_hours"] is None:
        p.error("--stop-at-limit requires --until-hours or --until-minutes")
    if not (evolve or neat):
        args.pop("stop_at_limit")
        if args.pop("until_hours") is not None:
            p.error("--until-hours and --until-minutes require --evolve or --neat")
    if neat and evolve:
        p.error("Choose either --neat or --evolve")
    if not neat and any(args[k] is not None for k in (*NEAT_RATES, "species_threshold")):
        p.error("NEAT mutation rates and species threshold require --neat")
    if evolve or neat:
        flag = "--neat" if neat else "--evolve"
        for key in ("all_maps", "record", "no_save", "output_dir", "load_weights"):
            if args.pop(key):
                p.error(f"--{key.replace('_', '-')} is incompatible with {flag}")
        for key, expected in (("map_source", "flat"), ("rabbit_brain", "neural"),
                              ("learning", "neat" if neat else "evolution")):
            if args.pop(key) not in (None, expected):
                p.error(f"{flag} requires {key}={expected}")
        if neat:
            args["neat"] = True
        args["resume_run"] = args.pop("resume")
        return {k: v for k, v in args.items() if v is not None}, False
    if args.pop("adaptive") is not None:
        p.error("--adaptive requires --evolve or --neat")
    if args.pop("resume") or args.pop("checkpoint") or args.pop("every") is not None:
        p.error("--resume, --checkpoint and --every require --evolve or --neat")
    all_maps = args.pop("all_maps")
    if args.pop("headless") or all_maps:
        args["graphics"] = False
    if args.pop("no_save"):
        args["save_results"] = False
    if args.pop("record"):
        args["record_transitions"] = True
    if args["map_source"] and args["map_source"].isdigit():
        args["map_source"] = int(args["map_source"])
    config = Config(**{k: v for k, v in args.items() if v is not None})
    if all_maps and config.learning != "none":
        p.error(
            "--all-maps evaluates a fixed policy. Set --learning none and provide weights as needed"
        )
    return config, all_maps


def cli(argv=None):
    try:
        config, batch = parse_args(argv)
        if isinstance(config, dict):
            from evolve import run_evolution

            run_evolution(**config)
        elif batch:
            for number in range(1, 9):
                run(replace(config, map_source=number))
        else:
            run(config)
    except KeyboardInterrupt:
        print("Stopped.")
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        raise SystemExit(f"Meadow Lab: {exc}") from None


if __name__ == "__main__":
    cli()
