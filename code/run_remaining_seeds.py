"""Finish the final RL experiment: only the seeds that are still missing (1 and 2).

    python run_remaining_seeds.py              Seeds 1 and 2, about 45 minutes each
    python run_remaining_seeds.py --seeds 1    Only one of them

Uses exactly the same settings and folder as seed 0, which is finished and is not run again.
Stop with Ctrl+C whenever you need to: the same command continues with the first unfinished
step. The tables at the end combine every finished seed, seed 0 included.
"""

import argparse
from pathlib import Path

import run_experiment

OUT = Path(__file__).parent / "runs" / "experiments" / "fox_penalty_val30"


def main(argv=None):
    p = argparse.ArgumentParser(description="Run the missing seeds of the final RL experiment")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2], help="Default: 1 2")
    seeds = p.parse_args(argv).seeds
    return run_experiment.main(["--seeds", *map(str, seeds), "--validation-seeds", "10",
                                "--out", str(OUT)])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Run the same command again to continue") from None
