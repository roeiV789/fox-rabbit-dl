# What one RL update receives (random rabbits)

Captured by running random rabbits through the real RL data path in `training.py`: a network that gives all 8 turns the same score, so turns are picked uniformly at random. The weight update was switched off, so nothing was learned. Seed 7, 100 rabbits, discount 0.99, update every 32 decisions.

## The shape of one update

Every update gets one record per rabbit per decision since the last update. Stacked, that's:

| Tensor | Shape | Meaning |
|---|---|---|
| `observations` | N × 16 × 13 | Each record's 16-step history, 13 features per step (oldest first) |
| `valid_steps` | N × 16 | True = real step, False = padding (rabbit hasn't lived 16 steps yet) |
| `turn_index` | N | The turn it took: 0 = straight, 1 = +45°, 2 = −45°, 3 = +90°, 4 = −90°, 5 = +135°, 6 = −135°, 7 = 180° |
| `reward` | N | 1 if it ate a carrot during that decision, else 0 |
| `return` | N | Carrots that came after this decision, later ones discounted (computed backwards per rabbit) |

| | Default setting (512×256, 30 foxes, 50 carrots) | Easy stage 1 (128×64, 0 foxes, 150 carrots) |
|---|---|---|
| Records in the 1st update (N) | 3,052 | 3,200 |
| Records in updates 1–3 | 3,052, 2,423, 2,005 (rabbits being caught) | 3,200, 3,221, 3,314 |
| **Carrot rewards** in updates 1–3 | **1, 0, 0** | **28, 19, 18** |
| Records with a padded (short) history in the 1st update | 1,491 | 1,500 |
| How often each of the 8 turns was taken | [373, 396, 362, 378, 393, 354, 389, 407] | [393, 408, 378, 398, 410, 373, 410, 430] |

## One rabbit's records in the 1st update: default setting (rabbit 60, caught after step 27)

| Step | Turn | Reward | Return |
|---|---|---|---|
| 1 | +135° | 0 | 0.818 |
| 2 | -135° | 0 | 0.826 |
| 3 | +0° | 0 | 0.835 |
| 4 | +0° | 0 | 0.843 |
| 5 | +90° | 0 | 0.851 |
| 6 | +90° | 0 | 0.860 |
| 7 | +0° | 0 | 0.869 |
| 8 | +90° | 0 | 0.878 |
| 9 | +0° | 0 | 0.886 |
| 10 | +45° | 0 | 0.895 |
| 11 | +135° | 0 | 0.904 |
| 12 | +45° | 0 | 0.914 |
| 13 | -45° | 0 | 0.923 |
| 14 | +0° | 0 | 0.932 |
| 15 | +0° | 0 | 0.941 |
| 16 | -45° | 0 | 0.951 |
| 17 | +45° | 0 | 0.961 |
| 18 | +90° | 0 | 0.970 |
| 19 | +90° | 0 | 0.980 |
| 20 | -90° | 0 | 0.990 |
| 21 | -45° | **1** | 1.000 |
| 22 | +90° | 0 | 0.000 |
| 23 | +180° | 0 | 0.000 |
| 24 | +90° | 0 | 0.000 |
| 25 | -45° | 0 | 0.000 |
| 26 | +180° | 0 | 0.000 |
| 27 | +135° | 0 | 0.000 |

The rabbit ate a carrot at step 21 and was caught after step 27. Its random turns at steps 1–20 all get a return of about 0.8–1.0, purely because a carrot happened to come later. This is the "luck" problem a baseline or critic addresses. After step 21 nothing good happens again, so those steps get 0. Being caught adds nothing negative; it just ends the future.

## The network's input for its last decision (step 27): 16 × 13

Rows are the 16 history steps (top = oldest, bottom = now). Directions (sin, cos) are relative to where the rabbit faces; distances are ÷ 25 (vision range).

| t | carrot sin | carrot cos | carrot dist | carrot seen | rabbit sin | rabbit cos | rabbit dist | rabbit seen | fox sin | fox cos | fox dist | fox seen | meal progress |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -15 | 0.538 | 0.843 | 0.156 | 1 | 0 | 0 | 0 | 0 | -0.676 | -0.737 | 0.372 | 1 | 0 |
| -14 | -0.253 | 0.967 | 0.132 | 1 | 0 | 0 | 0 | 0 | 0.04 | -0.999 | 0.376 | 1 | 0 |
| -13 | 0.595 | 0.804 | 0.112 | 1 | 0 | 0 | 0 | 0 | -0.646 | -0.764 | 0.374 | 1 | 0 |
| -12 | 0.71 | 0.704 | 0.094 | 1 | 0 | 0 | 0 | 0 | -0.614 | -0.79 | 0.373 | 1 | 0 |
| -11 | 0.845 | 0.535 | 0.079 | 1 | 0 | 0 | 0 | 0 | -0.151 | 0.989 | 0.349 | 1 | 0 |
| -10 | 0.881 | -0.473 | 0.088 | 1 | 0.981 | 0.193 | 0.992 | 1 | 0.629 | 0.778 | 0.31 | 1 | 0 |
| -9 | 1 | 0.015 | 0.084 | 1 | 0.587 | 0.81 | 0.982 | 1 | -0.115 | 0.993 | 0.265 | 1 | 0 |
| -8 | -0.022 | 1 | 0.06 | 1 | -0.827 | 0.563 | 0.99 | 1 | -0.978 | -0.211 | 0.246 | 1 | 0 |
| -7 | -0.921 | -0.39 | 0.065 | 1 | 0 | 0 | 0 | 0 | 0.19 | -0.982 | 0.247 | 1 | 0 |
| -6 | -0.577 | 0.817 | 0.044 | 1 | -0.845 | 0.535 | 0.997 | 1 | -0.957 | -0.29 | 0.23 | 1 | 0 |
| -5 | -0.327 | 0.945 | 0.104 | 1 | -0.235 | 0.972 | 0.952 | 1 | -0.928 | 0.374 | 0.196 | 1 | 0.333 |
| -4 | -0.861 | -0.508 | 0.114 | 1 | -0.969 | -0.248 | 0.979 | 1 | -0.33 | -0.944 | 0.194 | 1 | 0.333 |
| -3 | 0.945 | 0.327 | 0.104 | 1 | 0.979 | 0.202 | 0.982 | 1 | 0.381 | 0.925 | 0.148 | 1 | 0.333 |
| -2 | -0.416 | 0.909 | 0.082 | 1 | -0.23 | 0.973 | 0.95 | 1 | -0.982 | 0.191 | 0.113 | 1 | 0.333 |
| -1 | 0.476 | 0.879 | 0.06 | 1 | 0.529 | 0.848 | 0.952 | 1 | -0.721 | 0.693 | 0.064 | 1 | 0.333 |
| 0 | -0.349 | -0.937 | 0.082 | 1 | -0.498 | -0.867 | 0.965 | 1 | 0.431 | -0.902 | 0.049 | 1 | 0.333 |

Reading it: **fox dist** shrinks from 0.372 to 0.049 (about 9 cells → 1.2 cells): a fox closing in over 3 seconds, and the rabbit was caught right after. **meal progress** jumps from 0 to 0.333 when it ate its carrot. **rabbit seen** turns on when another rabbit came within 25 cells. This history is exactly what the Transformer would see; the pattern "fox distance falling fast" is something only a sequence model (not a single snapshot) can notice directly.

## One rabbit's records: easy stage 1 (rabbit 2)

| Step | Turn | Reward | Return |
|---|---|---|---|
| 1 | +135° | **1** | 1.000 |
| 2 | -45° | 0 | 0.000 |
| 3 | -135° | 0 | 0.000 |
| 4 | +135° | 0 | 0.000 |
| 5 | +135° | 0 | 0.000 |
| 6 | -90° | 0 | 0.000 |
| 7 | +135° | 0 | 0.000 |
| 8 | +45° | 0 | 0.000 |
| 9 | +0° | 0 | 0.000 |
| 10 | +45° | 0 | 0.000 |
| 11 | -90° | 0 | 0.000 |
| 12 | +135° | 0 | 0.000 |
| 13 | +135° | 0 | 0.000 |
| 14 | +180° | 0 | 0.000 |
| 15 | -45° | 0 | 0.000 |
| 16 | +90° | 0 | 0.000 |
| 17 | +0° | 0 | 0.000 |
| 18 | +90° | 0 | 0.000 |
| 19 | -45° | 0 | 0.000 |
| 20 | -45° | 0 | 0.000 |
| 21 | +135° | 0 | 0.000 |
| 22 | +180° | 0 | 0.000 |
| 23 | +180° | 0 | 0.000 |
| 24 | +135° | 0 | 0.000 |
| 25 | -45° | 0 | 0.000 |
| 26 | -90° | 0 | 0.000 |
| 27 | +180° | 0 | 0.000 |
| 28 | +90° | 0 | 0.000 |
| 29 | +0° | 0 | 0.000 |
| 30 | -45° | 0 | 0.000 |
| 31 | +135° | 0 | 0.000 |
| 32 | -135° | 0 | 0.000 |

## What this means

- **In the default setting, random rabbits give RL almost nothing to learn from:** 1 carrot among 3,052 records, then none. That's why the curriculum (start easy) matters.
- **In easy stage 1** there are 28, 19 and 18 carrots in the first three updates: still rare (under 1% of records) but enough to start learning.
- **About half the records in the first update have padded histories**, because every rabbit starts the run with no history. Later updates have full 16-step histories, except for newborns.
- **Turns are spread evenly** across the 8 options, as expected for random rabbits.