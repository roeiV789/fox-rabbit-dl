"""Test a trained network on the test runs: frozen, never-seen seeds.

Examples (run from the code folder):
    python run_test.py runs/training/transformer_easy
    python run_test.py runs/training/transformer_easy --weights last --seeds-per-food 20
    python run_test.py runs/training/transformer_easy --seconds 1800 --seeds-per-food 5   (long test)
    python run_test.py --help

What it does:
    1. Reads the training folder: training_info.json (model type, world) and
       model_best.pt (or model_last.pt).
    2. Runs the frozen network (no learning, always the highest-scoring turn) on the test
       runs from splits.py: seeds 2000+, with 30/50/70 carrots (same range as training)
       and 15/100 carrots (outside the training range). Same world as training unless
       --world or an override says otherwise.
    3. Prints a table and saves test_runs.csv (one row per run) and test_summary.csv /
       test_summary.json (averages per carrot count) in <training folder>/test/. A test with
       another run length than the training goes to its own folder, such as test_1800s/.

Life expectancy = seconds lived by all rabbits / rabbits caught. Rabbits still alive at the
end count too, so it does not depend on the run length the way a plain average would.
"""

import argparse
import csv
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from batch_generator import evaluate, pooled_life_expectancy
from brain import FEATURE_COUNT
from main import Config
from splits import test_runs
from train import WORLD_SETTINGS, model_factory, world_config

RUN_FIELDS = [
    "split", "seed", "food", "reason", "seconds", "founders", "founder_offspring",
    "direct_offspring_per_founder", "carrots", "carrots_per_founder", "caught",
    "caught_fraction", "births", "rabbit_decisions", "cpu_seconds",
    "life_expectancy", "survivors", "limit_fraction",
]
SUMMARY_FIELDS = [
    "split", "food", "runs", "offspring_per_founder_mean", "offspring_per_founder_std",
    "carrots_per_founder_mean", "carrots_per_founder_std", "caught_fraction_mean",
    "extinct_runs", "life_expectancy", "life_expectancy_std", "seconds_mean", "survivors_mean",
    "limit_fraction_mean",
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
        "life_expectancy": r["life_expectancy"],
        "survivors": r["survivors"],
        "limit_fraction": r["limit_fraction"],
    }


def summarize(rows, decision_hz=Config.decision_hz):
    groups = {}
    for row in rows:
        groups.setdefault((row["split"], row["food"]), []).append(row)
    out = []
    for (split, food), group in groups.items():
        offspring = [g["direct_offspring_per_founder"] for g in group]
        carrots = [g["carrots_per_founder"] for g in group]
        lives = [g["life_expectancy"] for g in group if g["life_expectancy"] is not None]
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
            "life_expectancy": pooled_life_expectancy(group, decision_hz),
            "life_expectancy_std": float(np.std(lives)) if lives else None,
            "seconds_mean": float(np.mean([g["seconds"] for g in group])),
            "survivors_mean": float(np.mean([g["survivors"] for g in group])),
            "limit_fraction_mean": float(np.mean([g["limit_fraction"] for g in group])),
        })
    return out


def _start_worker(model_bytes, base):
    global _worker
    torch.set_num_threads(1)
    _worker = pickle.loads(model_bytes), base


def _play_in_worker(spec):
    model, base = _worker
    return evaluate(model, [spec], base)["results"][0]


def play_games(model, specs, base, workers=1):
    """Yield one result per game, in order. Games are independent, so workers only save time."""
    if workers <= 1:
        for spec in specs:
            yield evaluate(model, [spec], base)["results"][0]
        return
    with ProcessPoolExecutor(min(workers, len(specs)), initializer=_start_worker,
                             initargs=(pickle.dumps(model), base)) as pool:
        yield from pool.map(_play_in_worker, specs)


def test_model(model, base, seeds_per_food=10, splits=("test_same_range", "test_outside_range"),
               log=print, workers=1, population=None):
    """Run the frozen model on the test runs. Returns (per-run rows, summary rows).

    Pass a list as population to also collect the number of living rabbits every 10 s.
    """
    specs = [s for s in test_runs(seeds_per_food) if s.split in splits]
    games = play_games(model, specs, base, workers)
    rows = []
    for split in splits:
        for food in sorted({s.food for s in specs if s.split == split}):
            group = [s for s in specs if s.split == split and s.food == food]
            for spec in group:
                result = next(games)
                rows.append(run_row(spec, result))
                if population is not None:
                    population += [{"food": food, "seed": spec.seed, "seconds": t, "rabbits": n}
                                   for t, n in result["population"]]
            last = summarize([r for r in rows if r["split"] == split and r["food"] == food],
                             base.decision_hz)[0]
            life = last["life_expectancy"]
            log(f"  {split:20} carrots {food:3}  ({len(group)} runs)  offspring/founder "
                f"{last['offspring_per_founder_mean']:.3f} +/- {last['offspring_per_founder_std']:.3f}  "
                f"carrots/founder {last['carrots_per_founder_mean']:.2f}  "
                f"caught {last['caught_fraction_mean']:.2f}  "
                f"life expectancy {'-' if life is None else f'{life:.0f}s'}  "
                f"alive at end {last['survivors_mean']:.0f}  extinct {last['extinct_runs']}")
    return rows, summarize(rows, base.decision_hz)


def _write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_and_save(model, base, seeds_per_food, out, workers=1, details=None,
                 splits=("test_same_range", "test_outside_range")):
    """Play the test games and write test_runs, test_summary and population files to out."""
    population = []
    log = lambda text: print(text, flush=True)
    rows, summary = test_model(model, base, seeds_per_food, splits, log, workers, population)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "test_runs.csv", RUN_FIELDS, rows)
    _write_csv(out / "population.csv", ["food", "seed", "seconds", "rabbits"], population)
    _write_csv(out / "test_summary.csv", SUMMARY_FIELDS, summary)
    (out / "test_summary.json").write_text(json.dumps({
        **(details or {}),
        "world": {k: getattr(base, k) for k in WORLD_SETTINGS},
        "seeds_per_food": seeds_per_food,
        "summary": summary,
    }, indent=1))
    print(f"\nSaved: {out / 'test_runs.csv'}, {out / 'test_summary.csv'}, {out / 'test_summary.json'}")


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
    p.add_argument("--out", help="Output folder (default <training folder>/test, or test_1800s "
                   "for a test of another length than the training runs)")
    p.add_argument("--workers", type=int, default=1,
                   help="Games to play at the same time (default 1). Same results, less waiting")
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
    same_length = base.seconds == trained_config.seconds
    same_world = {**world, "seconds": 0} == {**info["world_settings"], "seconds": 0}
    splits = {"all": ("test_same_range", "test_outside_range"),
              "same": ("test_same_range",), "outside": ("test_outside_range",)}[args.split]

    print(f"Testing {info['model']} from {weights_path}")
    print(f"World: {world}" + ("  (same as training)" if same_world else
                               f"  (DIFFERENT from training: {info['world_settings']})"))
    print(f"Frozen network, test seeds 2000+, {args.seeds_per_food} seeds per carrot count, "
          f"{base.seconds:g} s per game\n")
    folder = "test" if same_length else f"test_{base.seconds:g}s"
    out = Path(args.out) if args.out else Path(args.training_folder) / folder
    run_and_save(model, base, args.seeds_per_food, out, args.workers, {
        "model": info["model"], "weights": str(weights_path), "same_world_as_training": same_world,
    }, splits)
    return out


if __name__ == "__main__":
    main()
