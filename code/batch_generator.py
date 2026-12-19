"""Batch generator: runs many simulations with ONE network and produces RL training batches.

    for each training run (seed, carrots) from splits.py:
        build the world with the SAME trainer (network + optimizer)
        step until the run ends; every rollout_steps decisions the trainer forms a batch,
        we log it (and optionally save it), then the trainer updates the network
    every few runs: validate a frozen copy on the validation runs

Nothing fancy yet: no curriculum and no critic. The model is a placeholder until the
architecture is chosen (see placeholder_model.py).

Run from the code folder, for example:
    python batch_generator.py --runs 10 --save-batches
"""

import argparse
import csv
import json
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from brain import FEATURE_COUNT
from main import Config, create_run
from splits import train_runs, validation_runs
from training import Trainer

RUN_FIELDS = [
    "run", "seed", "food", "reason", "seconds", "decisions", "total_decisions", "batches",
    "carrots", "caught", "births", "founder_offspring", "direct_offspring_per_founder",
    "updates", "cpu_seconds", "update_seconds",
]
BATCH_FIELDS = ["batch", "run", "seed", "food", "records", "rabbits", "carrots", "mean_return"]
VALIDATION_FIELDS = [
    "after_run", "total_decisions", "runs", "mean_direct_offspring_per_founder",
    "mean_carrots_per_founder", "mean_caught_fraction",
]


def to_arrays(rabbits, windows, choices, rewards, returns, history):
    """Stack one batch into fixed-size arrays. Short histories are left-padded with zeros."""
    n = len(windows)
    observations = np.zeros((n, history, FEATURE_COUNT), dtype=np.float32)
    valid_steps = np.zeros((n, history), dtype=bool)
    for i, window in enumerate(windows):
        observations[i, -len(window):] = window
        valid_steps[i, -len(window):] = True
    return {
        "observations": observations,
        "valid_steps": valid_steps,
        "turn_index": np.asarray(choices, dtype=np.int64),
        "reward": np.asarray(rewards, dtype=np.float32),
        "return": np.asarray(returns, dtype=np.float32),
        "rabbit": np.asarray(rabbits, dtype=np.int64),
    }


class BatchLog:
    """Receives each batch from the trainer, writes one CSV row, optionally saves the arrays."""

    def __init__(self, history, out_dir=None, save_batches=False):
        self.history = history
        self.count = 0
        self.run_info = {}
        self.batches_this_run = 0
        self.carrots_this_run = 0
        self.dir = out_dir
        self.save = save_batches and out_dir is not None
        self.writer = None
        if out_dir is not None:
            self.file = open(out_dir / "batches.csv", "w", newline="")
            self.writer = csv.DictWriter(self.file, BATCH_FIELDS)
            self.writer.writeheader()
            if self.save:
                (out_dir / "batches").mkdir(exist_ok=True)

    def start_run(self, run_index, spec):
        self.run_info = {"run": run_index, "seed": spec.seed, "food": spec.food}
        self.batches_this_run = 0
        self.carrots_this_run = 0

    def __call__(self, rabbits, windows, choices, rewards, returns):
        self.count += 1
        self.batches_this_run += 1
        carrots = int(sum(r > 0 for r in rewards))
        self.carrots_this_run += carrots
        row = {
            "batch": self.count,
            **self.run_info,
            "records": len(windows),
            "rabbits": len(set(rabbits)),
            "carrots": carrots,
            "mean_return": round(float(np.mean(returns)), 6),
        }
        if self.writer:
            self.writer.writerow(row)
        if self.save:
            arrays = to_arrays(rabbits, windows, choices, rewards, returns, self.history)
            np.savez_compressed(
                self.dir / "batches" / f"batch_{self.count:06d}.npz",
                **arrays,
                run=self.run_info["run"],
                seed=self.run_info["seed"],
                food=self.run_info["food"],
            )

    def close(self):
        if self.writer:
            self.file.close()


def play(world):
    while not world.done:
        world.step()
    return world.finish()


def evaluate(model, specs, base_config):
    """Run a frozen copy of the network on the given runs: no learning, highest-scoring turn."""
    config = replace(base_config, rabbit_brain="neural", learning="none", save_results=False)
    results = []
    for spec in specs:
        frozen = deepcopy(model)
        world = create_run(spec.config(config), lambda **_: frozen)
        results.append(play(world))
    founders = [r["founders"] for r in results]
    return {
        "runs": len(results),
        "mean_direct_offspring_per_founder": float(
            np.mean([r["direct_offspring_per_founder"] for r in results])
        ),
        "mean_carrots_per_founder": float(np.mean([r["meals"] / f for r, f in zip(results, founders)])),
        "mean_caught_fraction": float(
            np.mean([r["caught"] / (f + r["births"]) for r, f in zip(results, founders)])
        ),
        "results": results,
    }


def train(
    base_config,
    runs,
    model_factory,
    max_decisions=None,
    out_dir=None,
    save_batches=False,
    validate_every=None,
    validation=None,
    log=print,
):
    """Train one network on a list of runs (see splits.train_runs). Returns a summary dict."""
    config = replace(base_config, rabbit_brain="neural", learning="rl", save_results=False,
                     graphics=False)
    out_dir = Path(out_dir) if out_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=1, default=str))
    trainer = Trainer(config, model_factory)
    batch_log = BatchLog(config.history, out_dir, save_batches)
    trainer.on_batch = batch_log

    run_rows, validation_rows = [], []
    run_file = val_file = None
    if out_dir is not None:
        run_file = open(out_dir / "runs.csv", "w", newline="")
        run_writer = csv.DictWriter(run_file, RUN_FIELDS)
        run_writer.writeheader()
        if validation:
            val_file = open(out_dir / "validation.csv", "w", newline="")
            val_writer = csv.DictWriter(val_file, VALIDATION_FIELDS)
            val_writer.writeheader()

    total_decisions = 0
    best = None
    start = perf_counter()
    try:
        for index, spec in enumerate(runs, 1):
            batch_log.start_run(index, spec)
            updates_before, update_seconds_before = trainer.updates, trainer.update_seconds
            world = create_run(spec.config(config), trainer=trainer)
            result = play(world)
            total_decisions += result["rabbit_decisions"]
            row = {
                "run": index,
                "seed": spec.seed,
                "food": spec.food,
                "reason": result["reason"],
                "seconds": round(result["seconds"], 3),
                "decisions": result["rabbit_decisions"],
                "total_decisions": total_decisions,
                "batches": batch_log.batches_this_run,
                "carrots": result["meals"],
                "caught": result["caught"],
                "births": result["births"],
                "founder_offspring": result["founder_offspring"],
                "direct_offspring_per_founder": result["direct_offspring_per_founder"],
                "updates": trainer.updates - updates_before,
                "cpu_seconds": round(result["cpu_seconds"], 3),
                "update_seconds": round(trainer.update_seconds - update_seconds_before, 3),
            }
            run_rows.append(row)
            if run_file:
                run_writer.writerow(row)
                run_file.flush()
            log(
                f"run {index:4}  seed {spec.seed:4}  carrots {spec.food:3}  "
                f"{row['reason']:10} {row['seconds']:6.1f}s  batches {row['batches']:3}  "
                f"carrots eaten {row['carrots']:4}  offspring/founder "
                f"{row['direct_offspring_per_founder']:.2f}  decisions so far {total_decisions:,}"
            )

            if validation and validate_every and index % validate_every == 0:
                v = evaluate(trainer.base, validation, base_config)
                vrow = {"after_run": index, "total_decisions": total_decisions,
                        **{k: v[k] for k in VALIDATION_FIELDS[2:]}}
                validation_rows.append(vrow)
                log(f"  validation: offspring/founder {v['mean_direct_offspring_per_founder']:.3f}, "
                    f"carrots/founder {v['mean_carrots_per_founder']:.3f}")
                if val_file:
                    val_writer.writerow(vrow)
                    val_file.flush()
                score = v["mean_direct_offspring_per_founder"]
                if best is None or score > best:
                    best = score
                    if out_dir is not None:
                        _save(trainer, out_dir / "model_best.pt")

            if max_decisions is not None and total_decisions >= max_decisions:
                log(f"decision budget reached ({total_decisions:,} >= {max_decisions:,})")
                break
    finally:
        batch_log.close()
        for f in (run_file, val_file):
            if f:
                f.close()
    if out_dir is not None:
        _save(trainer, out_dir / "model_last.pt")
    return {
        "trainer": trainer,
        "runs": run_rows,
        "validation": validation_rows,
        "batches": batch_log.count,
        "total_decisions": total_decisions,
        "wall_seconds": perf_counter() - start,
    }


def _save(trainer, path):
    trainer.torch.save(trainer.base.state_dict(), path)


def parse_args():
    p = argparse.ArgumentParser(description="Train one RL network over many runs and log batches")
    p.add_argument("--runs", type=int, default=10, help="Training runs to play (default 10)")
    p.add_argument("--max-decisions", type=int, help="Stop after this many rabbit decisions")
    p.add_argument("--stream", type=int, default=0, help="Which fixed order of training runs")
    p.add_argument("--seed", type=int, default=0, help="Seed for the network's initial weights")
    p.add_argument("--model", choices=("placeholder", "rabbit_model"), default="placeholder")
    p.add_argument("--save-batches", action="store_true", help="Also save every batch as .npz")
    p.add_argument("--validate-every", type=int, help="Validate after every N runs")
    p.add_argument("--validation-seeds", type=int, default=5,
                   help="Validation seeds per carrot count (default 5, max 50)")
    p.add_argument("--out", help="Output folder (default runs/training/<timestamp>)")
    # Optional overrides for quick experiments (e.g. an easier world).
    for name in ("width", "height", "rabbits", "foxes"):
        p.add_argument(f"--{name}", type=int)
    p.add_argument("--seconds", type=float)
    return p.parse_args()


def main():
    args = parse_args()
    overrides = {k: getattr(args, k) for k in ("width", "height", "rabbits", "foxes", "seconds")
                 if getattr(args, k) is not None}
    base = replace(Config(), seed=args.seed, graphics=False, **overrides)
    if args.model == "placeholder":
        from placeholder_model import build_placeholder as factory
    else:
        from rabbit_model import build_model as factory
    out = Path(args.out) if args.out else Path("runs") / "training" / datetime.now().strftime(
        "%Y%m%d_%H%M%S")
    validation = validation_runs(args.validation_seeds) if args.validate_every else None
    summary = train(base, train_runs(args.runs, args.stream), factory,
                    max_decisions=args.max_decisions, out_dir=out,
                    save_batches=args.save_batches, validate_every=args.validate_every,
                    validation=validation)
    print(f"\n{len(summary['runs'])} runs, {summary['batches']} batches, "
          f"{summary['total_decisions']:,} decisions, {summary['wall_seconds']:.1f}s. Output: {out}")


if __name__ == "__main__":
    main()
