# Born Smart or Learned Smart? Neuro-Evolution vs. Reinforcement Learning

**Project proposal:** [PDF](Deep_Learning_Project_Proposal_Kadan_Roei.pdf) · [Word](Deep_Learning_Project_Proposal_Kadan_Roei.docx)

Deep Learning (0460217) course project by Roei Vager and Kadan Hezroni.

Rabbits forage, reproduce and avoid foxes in a configurable simulation. Every rabbit uses the same
PyTorch Transformer policy. We compare three ways of training it:

| Method | During life | Offspring inherit |
|---|---|---|
| Neuro-evolution | Weights fixed | Parent's weights + small random mutations |
| Reinforcement learning | Backprop updates from reproduction rewards | Learned weights, copied exactly |
| Hybrid | Backprop updates from reproduction rewards | Learned weights + small random mutations |

We train on one map and compare offspring per rabbit, computational cost, and performance on unseen maps.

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
