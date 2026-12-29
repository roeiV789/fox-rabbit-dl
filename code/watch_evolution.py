"""Continue a saved population in the viewer without writing to the checkpoint."""
import argparse
from pathlib import Path

import torch

from evolve import adapt, resume
from viewer import play


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parent / "genome/long/evolution_seed42.pt")
    args = parser.parse_args()
    if not 0 < args.minutes < float("inf"):
        parser.error("--minutes must be positive and finite")
    torch.set_num_threads(1)
    world = resume(args.checkpoint, neat=False, stop_at_limit=False)
    hz = world.c.physics_hz
    world.limit = world.tick + max(1, round(args.minutes * 60 * hz))

    def boundary(w):
        if w.c.adaptive and w.tick % (30 * hz) == 0:
            adapt(w)

    world.on_boundary = boundary
    print(f"Viewing {len(world.lives)} rabbits from minute {world.time / 60:.2f}. "
          "Changes will not be saved.", flush=True)
    play(world)


if __name__ == "__main__":
    main()
