"""The whole RL experiment in one command: no foxes first, then foxes with and without a penalty.

    python run_experiment.py                    3 seeds, results in runs/experiments/fox_penalty
    python run_experiment.py --seeds 0          One seed only
    python run_experiment.py --help

For every seed:
    1. no_foxes     Train from scratch on the small field without foxes: learn to eat.
    2. Two copies of that SAME network continue on the full field with 30 foxes:
         no_penalty   being caught gives 0
         penalty      being caught gives --penalty (default -1)
       Everything else is identical, so a difference between them comes from the penalty
       (or from luck, which is why there are several seeds).
    3. Test the best version of each (chosen by validation) on the fixed test runs.

Stage 2 uses early stopping: it ends after --patience validations in a row without a new
best score. --budget is the most any model may use, INCLUDING the no-fox stage. Both versions
follow the same rule but may stop at different times, so the decisions used are reported.
Finished steps are skipped, so after an interruption run the same command again.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import run_test
import train

ARMS = ("no_penalty", "penalty")
FOODS = (15, 30, 50, 70, 100)
MAX_RUNS = 5000  # Never reached: the decision budget stops the training first
SUMMARY_FIELDS = ["arm", "carrots", "seeds", "offspring_per_founder", "std_between_seeds",
                  "caught_fraction", "carrots_per_founder"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train without foxes, then with and without a penalty")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                   help="One full repeat per seed (default 0 1 2)")
    p.add_argument("--budget", type=int, default=3_000_000,
                   help="Most rabbit decisions per final model, both stages together "
                   "(default 3000000)")
    p.add_argument("--patience", type=int, default=5,
                   help="Stop after N validations in a row without a new best (default 5)")
    p.add_argument("--easy-runs", type=int, default=5, help="Runs without foxes (default 5)")
    p.add_argument("--penalty", type=float, default=-1.0,
                   help="Reward when caught in the penalty version (default -1)")
    p.add_argument("--validate-every", type=int, default=10,
                   help="Validate every N runs in the fox stage (default 10)")
    p.add_argument("--validation-seeds", type=int, default=5, help="Per carrot count (default 5)")
    p.add_argument("--test-seeds", type=int, default=10, help="Per carrot count (default 10)")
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
    settings = {k: v for k, v in vars(args).items() if k not in ("seeds", "threads", "out")}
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
    for arm in ARMS:
        reward = args.penalty if arm == "penalty" else 0
        train_once(folder / arm, f"Seed {seed}, stage 2: 30 foxes, {reward:+g} when caught", [
            "--world", "full", "--start-from", folder / "no_foxes", "--death-reward", reward,
            "--runs", MAX_RUNS, "--max-decisions", left, "--validate-every", args.validate_every,
            "--validation-seeds", args.validation_seeds, "--patience", args.patience, *common])
        print(f"\n=== Seed {seed}, test: {arm} ===", flush=True)
        if (folder / arm / "test" / "test_summary.json").is_file():
            print("Already done")
        else:
            run_test.main([str(folder / arm), "--seeds-per-food", str(args.test_seeds),
                           "--threads", str(args.threads)])


def summarize(out):
    """Average every finished seed in the folder. The spread is between trainings, not games."""
    tests = {}  # (arm, carrots) -> {seed: test row}
    for arm in ARMS:
        for path in sorted(out.glob(f"seed*/{arm}/test/test_summary.json")):
            seed = int(path.parts[-4].removeprefix("seed"))
            for row in json.loads(path.read_text())["summary"]:
                tests.setdefault((arm, row["food"]), {})[seed] = row
    rows = []
    for arm in ARMS:
        for food in FOODS:
            found = list(tests.get((arm, food), {}).values())
            if not found:
                continue
            scores = [r["offspring_per_founder_mean"] for r in found]
            rows.append({
                "arm": arm, "carrots": food, "seeds": len(found),
                "offspring_per_founder": statistics.mean(scores),
                "std_between_seeds": statistics.stdev(scores) if len(scores) > 1 else None,
                "caught_fraction": statistics.mean(r["caught_fraction_mean"] for r in found),
                "carrots_per_founder": statistics.mean(r["carrots_per_founder_mean"] for r in found),
            })
    with open(out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== FINAL RESULTS (30 foxes, unseen test runs) ===")
    print("Offspring per starting rabbit: mean +/- spread between seeds (rabbits caught)\n")
    print(f"{'carrots':>8}  {'no penalty':>24}  {'penalty':>24}")
    cells = {(r["arm"], r["carrots"]): r for r in rows}
    for food in FOODS:
        text = []
        for arm in ARMS:
            r = cells.get((arm, food))
            if not r:
                text.append("-")
                continue
            spread = r["std_between_seeds"]  # Unknown with a single seed
            text.append(f"{r['offspring_per_founder']:.3f}"
                        + (f" +/- {spread:.3f}" if spread is not None else "")
                        + f" ({r['caught_fraction']:.0%})")
        print(f"{food:>8}  {text[0]:>24}  {text[1]:>24}")
    print("\nTraining used (decisions in both stages, best model found at, why it stopped):")
    for path in sorted(out.glob("seed*/*/training_info.json")):
        info = json.loads(path.read_text())
        if path.parent.name in ARMS and "finished" in info:
            first = json.loads((path.parents[1] / "no_foxes" / "training_info.json").read_text())
            best = info.get("best_validation")
            total = first["total_decisions"] + info["total_decisions"]
            at = f"{first['total_decisions'] + best['total_decisions']:,}" if best else "-"
            print(f"  {path.parents[1].name} {path.parent.name:10}  {total:>10,}  "
                  f"best at {at:>10}  {info['stop_reason']}")
    wins, seeds = 0, sorted(tests.get(("no_penalty", 50), {}).keys()
                            & tests.get(("penalty", 50), {}).keys())
    for seed in seeds:  # Average over all carrot counts, compared within the same seed
        a, b = (statistics.mean(tests[arm, food][seed]["offspring_per_founder_mean"]
                                for food in FOODS) for arm in ARMS)
        wins += b > a
    print(f"\nThe penalty version scored higher in {wins} of {len(seeds)} seeds "
          "(average over all carrot counts)")
    print(f"Saved: {out / 'summary.csv'}")
    return rows


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    check_settings(out, args)
    for seed in args.seeds:
        run_seed(seed, args, out)
    return summarize(out)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Run the same command again to continue: finished steps are "
                         "kept, the interrupted one restarts") from None
