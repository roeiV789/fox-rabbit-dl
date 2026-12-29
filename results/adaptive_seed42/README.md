# Adaptive training with seed 42

Both runs started with 30 rabbits, 8 foxes and 125 carrots. The simulation adjusted
the environment every 30 simulated seconds and stopped when 200 rabbits were alive
or 4,000 simulated minutes elapsed. Both reached 200 with 50 foxes and 30 carrots.

| Training outcome | Transformer neuroevolution | Asexual NEAT |
|---|---:|---:|
| Simulated minutes to 200 rabbits | 3,750.52 | 2,579.50 |
| Elapsed wall minutes | 262.55 | 130.69 |
| Rabbit decisions | 101,431,739 | 55,637,796 |
| Natural births | 38,920 | 59,179 |
| Rabbits added by rescue | 1,220 | 600 |
| Rabbits caught | 39,970 | 59,609 |
| Carrots eaten | 148,526 | 225,365 |

These are single-seed training outcomes. Both methods used rescue, and each
population faced its own adaptive environment. A comparison of learned policies
requires independent runs and matched games with mutation and rescue disabled.

## Files

| Artifact | Transformer neuroevolution | Asexual NEAT |
|---|---|---|
| Interactive report | [HTML](neuroevolution/evolution_seed42.html) | [HTML](neat/neat_seed42_headless.html) |
| Minute history | [CSV](neuroevolution/evolution_seed42.csv) | [CSV](neat/neat_seed42_headless.csv) |
| Configuration and totals | [JSON](neuroevolution/evolution_seed42.json) | [JSON](neat/neat_seed42_headless.json) |
| Final population | [200 rabbits](neuroevolution/evolution_seed42.pt) | [200 rabbits](neat/neat_seed42_headless.pt) |
| 180 simulated minutes | [21 rabbits](neuroevolution/evolution_seed42_3h.pt) | [24 rabbits](neat/neat_seed42_headless_3h.pt) |
| First whole second past 3M decisions | [3,000,149 decisions](neuroevolution/evolution_seed42_3M_decisions.pt) | [3,000,105 decisions](neat/neat_seed42_headless_3M_decisions.pt) |

Open the HTML files locally after cloning. They embed the measurements and work
offline. The NEAT report includes all 200 living genomes and 482 historical
network samples. The CSV files include minute zero and the final partial minute.
Counts are cumulative. The lifespan column measures the mean age at capture in
seconds over the last 100 captures, or all captures so far if fewer.

## Inspect a checkpoint

From the repository's `code` directory, with NumPy and PyTorch installed, run
the following Python code to load the populations without modifying the files.

```python
from pathlib import Path
from evolve import resume

root = Path("../results/adaptive_seed42")
transformer = resume(root / "neuroevolution/evolution_seed42.pt", neat=False)
neat = resume(root / "neat/neat_seed42_headless.pt", neat=True)
print(len(transformer.trainer.models), len(neat.trainer.genomes))
print(neat.trainer.snapshot(neat))
```

Use working copies for further training. The original stop condition is already
satisfied in both final checkpoints. The current `run_comparison_test.py` accepts
Transformer populations only. See the [training guide](../../code/README.md)
for NEAT commands and the [evaluation guide](../../docs/evolution_results_guide.md)
for Transformer tests.
