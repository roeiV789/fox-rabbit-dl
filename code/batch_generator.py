"""Batch generator: runs many simulations with ONE network and produces RL training batches.

    for each training run (seed, carrots) from splits.py:
        build the world with the SAME trainer (network + optimizer)
        step until the run ends; every rollout_steps decisions the trainer forms a batch,
        we log it (and optionally save it), then the trainer updates the network
    every few runs: validate a frozen copy on the validation runs

With adaptive=True, difficulty follows the same rule as evolution (evolve.adapt).
There is no critic.

This file is the library. To train from the command line use train.py, and to test a
trained network use run_test.py.
"""

import csv
import json
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from brain import FEATURE_COUNT
from main import create_run
from training import Trainer

RUN_FIELDS = [
    "run", "seed", "food", "reason", "seconds", "decisions", "total_decisions", "batches",
    "carrots", "caught", "births", "founder_offspring", "direct_offspring_per_founder",
    "updates", "cpu_seconds", "update_seconds",
    "start_rabbits", "start_foxes", "end_foxes", "end_food", "life_expectancy",
]
BATCH_FIELDS = ["batch", "run", "seed", "food", "records", "rabbits", "carrots", "mean_return"]
VALIDATION_FIELDS = [
    "after_run", "total_decisions", "runs", "mean_direct_offspring_per_founder",
    "mean_carrots_per_founder", "mean_caught_fraction", "life_expectancy",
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


def pooled_life_expectancy(results, decision_hz):
    """Seconds lived by all rabbits in all games / rabbits caught. None if nobody was caught."""
    caught = sum(r["caught"] for r in results)
    lived = sum(r["rabbit_decisions"] for r in results) / decision_hz
    return lived / caught if caught else None


def evaluate(model, specs, base_config):
    """Run a frozen copy of the network on the given runs: no learning, highest-scoring turn.

    model can also be other rabbits with their own create_world(config), see
    run_comparison_test.py.
    """
    # load_weights=None: the frozen copy below is the model; don't reload starting weights over it.
    config = replace(base_config, rabbit_brain="neural", learning="none", save_results=False,
                     load_weights=None)
    results = []
    for spec in specs:
        if hasattr(model, "create_world"):
            world = model.create_world(spec.config(config))
        else:
            frozen = deepcopy(model)
            world = create_run(spec.config(config), lambda **_: frozen)
        result = play(world)
        # Births stop at rabbit_limit, so a long game can be held back by it
        full = [alive >= world.c.rabbit_limit for _, alive in world.log.series]
        result["limit_fraction"] = sum(full) / len(full)
        result["population"] = [(t, n) for t, n in world.log.series if t % 10 == 0 or t == world.time]
        results.append(result)
    founders = [r["founders"] for r in results]
    return {
        "runs": len(results),
        "life_expectancy": pooled_life_expectancy(results, base_config.decision_hz),
        "mean_direct_offspring_per_founder": float(
            np.mean([r["direct_offspring_per_founder"] for r in results])
        ),
        "mean_carrots_per_founder": float(np.mean([r["meals"] / f for r, f in zip(results, founders)])),
        "mean_caught_fraction": float(
            np.mean([r["caught"] / (f + r["births"]) for r, f in zip(results, founders)])
        ),
        "results": results,
    }


ADAPTIVE_RABBITS = 30  # Same start as "main.py --evolve --adaptive"
ADAPTIVE_MIN_RABBITS = 25  # Evolution's rescue also brings the population back to 25


def adapt_every_30_seconds(world):
    """Evolution's own rule: more foxes and fewer carrots as the living population grows."""
    from evolve import adapt

    if not world.done and world.tick % (30 * world.c.physics_hz) == 0:
        adapt(world)


def train(
    base_config,
    runs,
    model_factory,
    max_decisions=None,
    out_dir=None,
    save_batches=False,
    validate_every=None,
    validation=None,
    adaptive=False,
    patience=None,
    log=print,
):
    """Train one network on a list of runs (see splits.train_runs). Returns a summary dict.

    adaptive=True replaces each training run's rabbits, foxes and carrots with evolution's
    difficulty rule. Evolution lives in one endless world, so the difficulty and the number
    of survivors carry over from run to run. Validation always uses base_config unchanged.

    patience=N stops early after N validations in a row without a new best score. Counting
    starts once a score is above 0, so a slow start is not mistaken for a finished training.
    """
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

    if adaptive:
        from evolve import difficulty_targets

        rabbits = ADAPTIVE_RABBITS
        foxes, food = difficulty_targets(rabbits)

    total_decisions = 0
    best = None
    since_best = 0
    stop_reason = "all runs played"
    start = perf_counter()
    try:
        for index, spec in enumerate(runs, 1):
            run_config = config
            if adaptive:
                spec = replace(spec, food=food)
                run_config = replace(config, rabbits=rabbits, foxes=foxes)
            batch_log.start_run(index, spec)
            updates_before, update_seconds_before = trainer.updates, trainer.update_seconds
            world = create_run(spec.config(run_config), trainer=trainer)
            if adaptive:
                world.on_boundary = adapt_every_30_seconds
            result = play(world)
            if adaptive:
                foxes, food = world.c.foxes, world.c.food
                rabbits = max(ADAPTIVE_MIN_RABBITS, result["survivors"])
                trainer.c = config  # adapt() also points the trainer at the changed config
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
                "start_rabbits": run_config.rabbits,
                "start_foxes": run_config.foxes,
                "end_foxes": world.c.foxes,
                "end_food": world.c.food,
                "life_expectancy": result["life_expectancy"],
            }
            run_rows.append(row)
            if run_file:
                run_writer.writerow(row)
                run_file.flush()
            log(
                f"run {index:4}  seed {spec.seed:4}  rabbits {run_config.rabbits:3}  "
                f"foxes {run_config.foxes:2}  carrots {spec.food:3}  "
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
                    since_best = 0
                    if out_dir is not None:
                        _save(trainer, out_dir / "model_best.pt")
                elif best > 0:
                    since_best += 1
                if patience and since_best >= patience:
                    stop_reason = "early stopping"
                    log(f"early stopping: no new best in {patience} validations (best {best:.3f})")
                    break

            if max_decisions is not None and total_decisions >= max_decisions:
                stop_reason = "decision limit"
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
        "stop_reason": stop_reason,
        "wall_seconds": perf_counter() - start,
    }


def _save(trainer, path):
    trainer.torch.save(trainer.base.state_dict(), path)


if __name__ == "__main__":
    # The command line lives in train.py; this keeps "python batch_generator.py ..." working.
    from train import main

    main()
