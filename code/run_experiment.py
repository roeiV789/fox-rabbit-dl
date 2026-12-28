"""The whole RL experiment in one command: no foxes first, then foxes with a penalty when caught.

    python run_experiment.py                    3 seeds, results in runs/experiments/fox_penalty
    python run_experiment.py --seeds 0          One seed only
    python run_experiment.py --help

For every seed:
    1. no_foxes   Train from scratch on the small field without foxes: learn to eat.
    2. penalty    That network continues on the full field with 30 foxes. Being caught gives
                  --penalty (default -1).
    3. Test the best version (chosen by validation) on the fixed test runs, and then in long
       games (--long-seconds, default 1800 = 30 simulated minutes) at every carrot count.
       The network is frozen in both tests: a long game measures, it does not train.

Stage 2 uses early stopping: it ends after --patience validations in a row without a new
best score. --budget is the most a model may use, INCLUDING the no-fox stage.
Finished steps are skipped, so after an interruption run the same command again.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import run_test
import train

FOODS = (15, 30, 50, 70, 100)
MAX_RUNS = 5000  # Never reached: the decision budget stops the training first
SUMMARY_FIELDS = ["carrots", "seeds", "offspring_per_founder", "std_between_seeds",
                  "caught_fraction", "carrots_per_founder", "life_expectancy",
                  "seconds_survived", "alive_at_end", "extinct_games", "games", "limit_fraction"]
# These do not affect the trained networks, so they can change between commands
NOT_TRAINING = ("seeds", "threads", "out", "workers", "long_seconds", "long_games")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train without foxes, then with foxes and a penalty")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                   help="One full repeat per seed (default 0 1 2)")
    p.add_argument("--budget", type=int, default=3_000_000,
                   help="Most rabbit decisions per final model, both stages together "
                   "(default 3000000)")
    p.add_argument("--patience", type=int, default=5,
                   help="Stop after N validations in a row without a new best (default 5)")
    p.add_argument("--easy-runs", type=int, default=5, help="Runs without foxes (default 5)")
    p.add_argument("--penalty", type=float, default=-1.0,
                   help="Reward when caught (default -1)")
    p.add_argument("--validate-every", type=int, default=10,
                   help="Validate every N runs in the fox stage (default 10)")
    p.add_argument("--validation-seeds", type=int, default=5, help="Per carrot count (default 5)")
    p.add_argument("--test-seeds", type=int, default=10, help="Per carrot count (default 10)")
    p.add_argument("--long-seconds", type=float, default=1800,
                   help="Length of each long test game in simulated seconds (default 1800, 0 = skip)")
    p.add_argument("--long-games", type=int, default=5, help="Per carrot count (default 5)")
    p.add_argument("--workers", type=int, default=4,
                   help="Test games to play at the same time (default 4)")
    p.add_argument("--threads", type=int, default=2, help="CPU threads for PyTorch (default 2)")
    p.add_argument("--out", default="runs/experiments/fox_penalty", help="Output folder")
    args = p.parse_args(argv)
    if args.penalty >= 0:
        p.error("--penalty must be negative")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("--seeds must be different")
    return args


def check_settings(out, args):
    """Never mix results made with different settings in one folder. Seeds can be added later."""
    settings = {k: v for k, v in vars(args).items() if k not in NOT_TRAINING}
    path = out / "experiment.json"
    if path.is_file():
        earlier = json.loads(path.read_text())
        if earlier != settings:
            raise SystemExit(f"{out} was made with other settings: {earlier}. Use a new --out folder")
    else:
        out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=1))


def train_once(folder, title, arguments):
    """Train unless this step already finished. Returns its training_info.json."""
    info_file = folder / "training_info.json"
    info = json.loads(info_file.read_text()) if info_file.is_file() else {}
    print(f"\n=== {title} ===", flush=True)
    if "finished" in info:
        print(f"Already done: {folder}")
        return info
    train.main([*map(str, arguments), "--out", str(folder)])
    return json.loads(info_file.read_text())


def run_seed(seed, args, out):
    folder = out / f"seed{seed}"
    common = ["--seed", seed, "--stream", seed, "--threads", args.threads]
    first = train_once(folder / "no_foxes", f"Seed {seed}, stage 1: no foxes", [
        "--world", "easy", "--runs", args.easy_runs, "--validate-every", 0, *common])
    left = args.budget - first["total_decisions"]
    if left <= 0:
        raise SystemExit(f"The no-fox stage used the whole budget ({first['total_decisions']:,} "
                         f"of {args.budget:,}). Raise --budget or lower --easy-runs")
    final = folder / "penalty"
    train_once(final, f"Seed {seed}, stage 2: 30 foxes, {args.penalty:+g} when caught", [
        "--world", "full", "--start-from", folder / "no_foxes", "--death-reward", args.penalty,
        "--runs", MAX_RUNS, "--max-decisions", left, "--validate-every", args.validate_every,
        "--validation-seeds", args.validation_seeds, "--patience", args.patience, *common])
    test_once(final, f"Seed {seed}, test", args.test_seeds, args)
    if args.long_seconds:
        test_once(final, f"Seed {seed}, long test ({args.long_seconds:g} s per game)",
                  args.long_games, args, args.long_seconds)


def long_folder(seconds):
    return f"test_{seconds:g}s"


def test_once(folder, title, games, args, seconds=None):
    """Test unless this test already finished with the same number of games."""
    print(f"\n=== {title} ===", flush=True)
    out = folder / (long_folder(seconds) if seconds else "test")
    path = out / "test_summary.json"
    if path.is_file() and json.loads(path.read_text())["seeds_per_food"] == games:
        print("Already done")
        return
    length = ["--seconds", str(seconds)] if seconds else []
    run_test.main([str(folder), "--seeds-per-food", str(games), "--threads", str(args.threads),
                   "--workers", str(args.workers), "--out", str(out), *length])


def mean_or_none(values):
    """Tests from before a measure existed, or games without a death, have no value for it."""
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def summarize(out, test="test", title="FINAL RESULTS", save="summary.csv"):
    """Average every finished seed in the folder. The spread is between trainings, not games."""
    tests = {}  # carrots -> one test row per seed
    for path in sorted(out.glob(f"seed*/penalty/{test}/test_summary.json")):
        for row in json.loads(path.read_text())["summary"]:
            tests.setdefault(row["food"], []).append(row)
    rows = []
    for food in FOODS:
        found = tests.get(food)
        if not found:
            continue
        scores = [r["offspring_per_founder_mean"] for r in found]
        rows.append({
            "carrots": food, "seeds": len(found),
            "offspring_per_founder": statistics.mean(scores),
            "std_between_seeds": statistics.stdev(scores) if len(scores) > 1 else None,
            "caught_fraction": statistics.mean(r["caught_fraction_mean"] for r in found),
            "carrots_per_founder": statistics.mean(r["carrots_per_founder_mean"] for r in found),
            "life_expectancy": mean_or_none(r.get("life_expectancy") for r in found),
            "seconds_survived": mean_or_none(r.get("seconds_mean") for r in found),
            "alive_at_end": mean_or_none(r.get("survivors_mean") for r in found),
            "extinct_games": sum(r["extinct_runs"] for r in found),
            "games": sum(r["runs"] for r in found),
            "limit_fraction": mean_or_none(r.get("limit_fraction_mean") for r in found),
        })
    with open(out / save, "w", newline="") as f:
        writer = csv.DictWriter(f, SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== {title} (30 foxes, unseen test runs) ===")
    print("Offspring = per starting rabbit, mean +/- spread between seeds\n")
    print(f"{'carrots':>8}{'offspring':>18}{'caught':>9}{'life expectancy':>18}"
          f"{'alive at end':>15}{'died out':>12}")
    for r in rows:
        spread, life, alive = r["std_between_seeds"], r["life_expectancy"], r["alive_at_end"]
        offspring = f"{r['offspring_per_founder']:.3f}" + (
            f" +/- {spread:.3f}" if spread is not None else "")  # Unknown with a single seed
        died_out = f"{r['extinct_games']} of {r['games']}"
        print(f"{r['carrots']:>8}{offspring:>18}{r['caught_fraction']:>9.0%}"
              f"{'-' if life is None else f'{life:.0f} s':>18}"
              f"{'-' if alive is None else f'{alive:.0f}':>15}{died_out:>12}")
    print(f"Saved: {out / save}")
    return rows


def print_training(out):
    print("\nTraining used (decisions in both stages, best model found at, why it stopped):")
    for path in sorted(out.glob("seed*/penalty/training_info.json")):
        info = json.loads(path.read_text())
        if "finished" in info:
            first = json.loads((path.parents[1] / "no_foxes" / "training_info.json").read_text())
            best = info.get("best_validation")
            total = first["total_decisions"] + info["total_decisions"]
            at = f"{first['total_decisions'] + best['total_decisions']:,}" if best else "-"
            print(f"  {path.parents[1].name}  {total:>10,}  best at {at:>10}  {info['stop_reason']}")


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    check_settings(out, args)
    for seed in args.seeds:
        run_seed(seed, args, out)
    print_training(out)
    rows = summarize(out)
    if args.long_seconds:
        summarize(out, long_folder(args.long_seconds), f"LONG TEST, {args.long_seconds:g} s per game",
                  f"summary_{args.long_seconds:g}s.csv")
    return rows


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Run the same command again to continue: finished steps are "
                         "kept, the interrupted one restarts") from None
