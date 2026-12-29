# Born Smart or Learned Smart? Neuro-Evolution vs. Reinforcement Learning

**Project proposal:** [PDF](Deep_Learning_Project_Proposal_Kadan_Roei.pdf) · [Word](Deep_Learning_Project_Proposal_Kadan_Roei.docx)

Deep Learning (0460217) course project by Roei Vager and Kadan Hezroni.

Rabbits forage, reproduce and avoid foxes in a configurable simulation. The project
includes fixed-architecture Transformer policies and asexual NEAT networks that can grow at birth.

[Seed 42 adaptive training runs](results/adaptive_seed42/README.md) include the trained populations,
intermediate checkpoints, minute logs and interactive reports for both evolutionary methods.

| Method | During life | Offspring inherit |
|---|---|---|
| Neuro-evolution | Weights fixed | Parent's weights + small random mutations |
| Asexual NEAT | Weights and architecture fixed | One parent's genome with possible weight, bias and topology mutations |
| Reinforcement learning | Backprop updates from reproduction rewards | Learned weights, copied exactly |
| Hybrid | Backprop updates from reproduction rewards | Learned weights + small random mutations |

We train on one map and compare offspring per rabbit, computational cost, and performance on unseen maps.

## Run asexual NEAT

From the repository root, start a run and then extend it using the same checkpoint.

```powershell
cd code
python main.py --neat --adaptive --headless --minutes 15
python main.py --neat --resume --minutes 2
```

The second command displays the simulation. See the [NEAT instructions](code/README.md#asexual-neat)
for mutation controls, the live report and checkpoint details.

## Repository layout

```
src/foxrabbit/
  env/        simulation: map, fox rules, food, cover, reproduction
  models/     shared Transformer policy network
  methods/    evolution.py, rl.py, hybrid.py
  data/       trajectory logging (observation, action, reward, next observation)
  eval/       metrics: offspring per rabbit, compute cost
configs/      experiment settings (map, fox speed, food rate, method parameters)
maps/         training map and unseen test maps
scripts/      entry points: train, evaluate, run all methods
tests/        tests for the environment rules
notebooks/    exploration and plots
results/      final figures and tables for the report (committed)
outputs/      checkpoints, logs, raw runs (git-ignored)
web/          public browser game
docs/         course material and notes
```
