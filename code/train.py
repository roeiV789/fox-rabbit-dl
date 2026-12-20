"""Train one RL network and validate it along the way.

Examples (run from the code folder):
    python train.py --world easy --runs 40 --out runs/training/transformer_easy
    python train.py --world full --runs 100 --validate-every 20
    python train.py --help

What it does:
    1. Plays the training runs from splits.py (seeds 0-999, 30-70 carrots) with one network.
    2. Every --validate-every runs, tests a frozen copy on the validation runs
       (seeds 1000+, 30/50/70 carrots) and keeps the best one as model_best.pt.
    3. Writes everything to the output folder, including training_info.json, which
       run_test.py reads so the test uses the same world and model type.
"""

import argparse
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch

from batch_generator import train
from main import Config
from splits import train_runs, validation_runs

# Named worlds. Anything set here can still be overridden with --width, --foxes, etc.
WORLDS = {
    "easy": {"width": 128, "height": 64, "foxes": 0},
    "full": {},  # The defaults in main.Config: 512 x 256 field, 30 foxes
}
WORLD_SETTINGS = ("width", "height", "rabbits", "foxes", "seconds")


def model_factory(name):
    """The model by name. Both names are stored in training_info.json for run_test.py."""
    if name == "rabbit_model":
        from rabbit_model import build_model

        return build_model
    if name == "placeholder":
        from placeholder_model import build_placeholder

        return build_placeholder
    raise ValueError(f"Unknown model {name!r}")


def world_config(world, overrides=None, seed=0):
    """Config for a named world plus any overrides."""
    settings = {**WORLDS[world], **{k: v for k, v in (overrides or {}).items() if v is not None}}
    return replace(Config(), seed=seed, graphics=False, **settings)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train one RL network and validate it")
    p.add_argument("--model", choices=("rabbit_model", "placeholder"), default="rabbit_model",
                   help="rabbit_model = the Transformer (default), placeholder = linear baseline")
    p.add_argument("--world", choices=tuple(WORLDS), default="easy",
                   help="easy = 128x64 field, no foxes (default); full = 512x256, 30 foxes")
    p.add_argument("--runs", type=int, default=40, help="Training runs to play (default 40)")
    p.add_argument("--max-decisions", type=int, help="Stop early after this many rabbit decisions")
    p.add_argument("--validate-every", type=int, default=10,
                   help="Validate after every N runs (default 10, 0 = never)")
    p.add_argument("--validation-seeds", type=int, default=5,
                   help="Validation seeds per carrot count; 3 carrot counts (default 5, max 50)")
    p.add_argument("--stream", type=int, default=0,
                   help="Which fixed order of training runs; change it for repeated trainings")
    p.add_argument("--seed", type=int, default=0, help="Seed for the network's starting weights")
    p.add_argument("--save-batches", action="store_true", help="Also save every batch as .npz")
    p.add_argument("--out", help="Output folder (default runs/training/<date_time>)")
    p.add_argument("--threads", type=int, default=2,
                   help="CPU threads for PyTorch (default 2; more can freeze the computer)")
    for name in ("width", "height", "rabbits", "foxes"):
        p.add_argument(f"--{name}", type=int, help=f"Override the world's {name}")
    p.add_argument("--seconds", type=float, help="Override the length of each run")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    overrides = {k: getattr(args, k) for k in WORLD_SETTINGS}
    base = world_config(args.world, overrides, seed=args.seed)
    out = Path(args.out) if args.out else Path("runs") / "training" / datetime.now().strftime(
        "%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    info = {
        "model": args.model,
        "world": args.world,
        "world_settings": {k: getattr(base, k) for k in WORLD_SETTINGS},
        "arguments": vars(args),
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    (out / "training_info.json").write_text(json.dumps(info, indent=1))

    validation = validation_runs(args.validation_seeds) if args.validate_every else None
    print(f"Training {args.model} on the {args.world} world {info['world_settings']}")
    print(f"{args.runs} runs, validation every {args.validate_every or '-'} runs. Output: {out}\n")
    summary = train(base, train_runs(args.runs, args.stream), model_factory(args.model),
                    max_decisions=args.max_decisions, out_dir=out,
                    save_batches=args.save_batches, validate_every=args.validate_every or None,
                    validation=validation)

    info["finished"] = datetime.now().isoformat(timespec="seconds")
    info["runs_played"] = len(summary["runs"])
    info["total_decisions"] = summary["total_decisions"]
    info["wall_seconds"] = round(summary["wall_seconds"], 1)
    if summary["validation"]:
        best = max(summary["validation"], key=lambda v: v["mean_direct_offspring_per_founder"])
        info["best_validation"] = best
    (out / "training_info.json").write_text(json.dumps(info, indent=1))

    print(f"\nDone: {len(summary['runs'])} runs, {summary['batches']} batches, "
          f"{summary['total_decisions']:,} decisions, {summary['wall_seconds']:.0f}s.")
    if summary["validation"]:
        print(f"Best validation: {best['mean_direct_offspring_per_founder']:.3f} offspring per "
              f"starting rabbit, after run {best['after_run']} (saved as model_best.pt)")
    print(f"Results: {out}")
    print(f"Next: python run_test.py {out}")
    return out


if __name__ == "__main__":
    main()
