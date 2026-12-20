"""Test a trained network on the test runs: frozen, never-seen seeds.

Examples (run from the code folder):
    python run_test.py runs/training/transformer_easy
    python run_test.py runs/training/transformer_easy --weights last --seeds-per-food 20
    python run_test.py --help

What it does:
    1. Reads the training folder: training_info.json (model type, world) and
       model_best.pt (or model_last.pt).
    2. Runs the frozen network (no learning, always the highest-scoring turn) on the test
       runs from splits.py: seeds 2000+, with 30/50/70 carrots (same range as training)
       and 15/100 carrots (outside the training range). Same world as training unless
       --world or an override says otherwise.
    3. Prints a table and saves test_runs.csv (one row per run) and test_summary.csv /
       test_summary.json (averages per carrot count) in <training folder>/test/.
"""

import argparse
import csv
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from batch_generator import evaluate
from brain import FEATURE_COUNT
from main import Config
from splits import test_runs
from train import WORLD_SETTINGS, model_factory, world_config

RUN_FIELDS = [
    "split", "seed", "food", "reason", "seconds", "founders", "founder_offspring",
    "direct_offspring_per_founder", "carrots", "carrots_per_founder", "caught",
    "caught_fraction", "births", "rabbit_decisions", "cpu_seconds",
]
SUMMARY_FIELDS = [
    "split", "food", "runs", "offspring_per_founder_mean", "offspring_per_founder_std",
    "carrots_per_founder_mean", "carrots_per_founder_std", "caught_fraction_mean",
    "extinct_runs",
]


def load_training(folder, weights="best"):
    """The trained model and the world it was trained on."""
    folder = Path(folder)
    info = json.loads((folder / "training_info.json").read_text())
    saved = json.loads((folder / "config.json").read_text())
    known = {f.name for f in fields(Config)}
    config = Config(**{k: v for k, v in saved.items() if k in known})
    path = folder / f"model_{weights}.pt"
    if weights == "best" and not path.is_file():
        print("No model_best.pt (training ran without validation): using model_last.pt")
        path = folder / "model_last.pt"

    model = model_factory(info["model"])(feature_count=FEATURE_COUNT, history=config.history)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model, config, info, path


def run_row(spec, r):
    everyone = r["founders"] + r["births"]
    return {
        "split": spec.split,
        "seed": spec.seed,
        "food": spec.food,
        "reason": r["reason"],
        "seconds": round(r["seconds"], 3),
        "founders": r["founders"],
        "founder_offspring": r["founder_offspring"],
        "direct_offspring_per_founder": r["direct_offspring_per_founder"],
        "carrots": r["meals"],
        "carrots_per_founder": r["meals"] / r["founders"],
        "caught": r["caught"],
        "caught_fraction": r["caught"] / everyone,
        "births": r["births"],
        "rabbit_decisions": r["rabbit_decisions"],
        "cpu_seconds": round(r["cpu_seconds"], 3),
    }


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["split"], row["food"]), []).append(row)
    out = []
    for (split, food), group in groups.items():
        offspring = [g["direct_offspring_per_founder"] for g in group]
        carrots = [g["carrots_per_founder"] for g in group]
        out.append({
            "split": split,
            "food": food,
            "runs": len(group),
            "offspring_per_founder_mean": float(np.mean(offspring)),
            "offspring_per_founder_std": float(np.std(offspring)),
            "carrots_per_founder_mean": float(np.mean(carrots)),
            "carrots_per_founder_std": float(np.std(carrots)),
            "caught_fraction_mean": float(np.mean([g["caught_fraction"] for g in group])),
            "extinct_runs": sum(g["reason"] == "extinction" for g in group),
        })
    return out


def test_model(model, base, seeds_per_food=10, splits=("test_same_range", "test_outside_range"),
               log=print):
    """Run the frozen model on the test runs. Returns (per-run rows, summary rows)."""
    specs = [s for s in test_runs(seeds_per_food) if s.split in splits]
    rows = []
    for split in splits:
        for food in sorted({s.food for s in specs if s.split == split}):
            group = [s for s in specs if s.split == split and s.food == food]
            result = evaluate(model, group, base)
            rows += [run_row(s, r) for s, r in zip(group, result["results"])]
            last = summarize([r for r in rows if r["split"] == split and r["food"] == food])[0]
            log(f"  {split:20} carrots {food:3}  ({len(group)} runs)  offspring/founder "
                f"{last['offspring_per_founder_mean']:.3f} +/- {last['offspring_per_founder_std']:.3f}  "
                f"carrots/founder {last['carrots_per_founder_mean']:.2f}  "
                f"caught {last['caught_fraction_mean']:.2f}")
    return rows, summarize(rows)


def _write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Test a trained network on the test runs")
    p.add_argument("training_folder", help="The folder train.py wrote, e.g. runs/training/x")
    p.add_argument("--weights", choices=("best", "last"), default="best",
                   help="best = best on validation (default), last = end of training")
    p.add_argument("--seeds-per-food", type=int, default=10,
                   help="Test seeds per carrot count; 5 carrot counts (default 10, max 50)")
    p.add_argument("--split", choices=("all", "same", "outside"), default="all",
                   help="same = 30/50/70 carrots, outside = 15/100 carrots, all = both")
    p.add_argument("--world", choices=("easy", "full"),
                   help="Test on another world than the one used for training")
    for name in ("width", "height", "rabbits", "foxes"):
        p.add_argument(f"--{name}", type=int, help=f"Override the test world's {name}")
    p.add_argument("--seconds", type=float, help="Override the length of each test run")
    p.add_argument("--out", help="Output folder (default <training folder>/test)")
    p.add_argument("--threads", type=int, default=2,
                   help="CPU threads for PyTorch (default 2; more can freeze the computer)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    model, trained_config, info, weights_path = load_training(args.training_folder, args.weights)
    overrides = {k: getattr(args, k) for k in WORLD_SETTINGS}
    if args.world:
        base = world_config(args.world, overrides)
    else:
        base = world_config("full", {**{k: getattr(trained_config, k) for k in WORLD_SETTINGS},
                                     **{k: v for k, v in overrides.items() if v is not None}})
    world = {k: getattr(base, k) for k in WORLD_SETTINGS}
    same_world = world == info["world_settings"]
    splits = {"all": ("test_same_range", "test_outside_range"),
              "same": ("test_same_range",), "outside": ("test_outside_range",)}[args.split]

    print(f"Testing {info['model']} from {weights_path}")
    print(f"World: {world}" + ("  (same as training)" if same_world else
                               f"  (DIFFERENT from training: {info['world_settings']})"))
    print(f"Frozen network, test seeds 2000+, {args.seeds_per_food} seeds per carrot count\n")
    rows, summary = test_model(model, base, args.seeds_per_food, splits)

    out = Path(args.out) if args.out else Path(args.training_folder) / "test"
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "test_runs.csv", RUN_FIELDS, rows)
    _write_csv(out / "test_summary.csv", SUMMARY_FIELDS, summary)
    (out / "test_summary.json").write_text(json.dumps({
        "model": info["model"],
        "weights": str(weights_path),
        "world": world,
        "same_world_as_training": same_world,
        "seeds_per_food": args.seeds_per_food,
        "summary": summary,
    }, indent=1))
    print(f"\nSaved: {out / 'test_runs.csv'}, {out / 'test_summary.csv'}, {out / 'test_summary.json'}")
    return out


if __name__ == "__main__":
    main()
