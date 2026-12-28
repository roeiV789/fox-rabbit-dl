# RL training summary (23 Dec 2026)

> Earlier experiment with one seed. The final results with three seeds are in [results/final/summary.md](../final/summary.md).

**Main result:** teaching rabbits to eat first, then adding foxes *and* a −1 penalty for being caught, gave the best RL model so far. On unseen games with 50 carrots it had **0.357 offspring per starting rabbit, against 0.155 without the penalty**, and 38% of rabbits were caught instead of 99%. This is one repeat (seed 0), so it still needs seeds 1 and 2.

## 1. How the training happened

**Model:** the small Transformer from the course slides (9,256 weights), shared by all rabbits. It reads the last 16 decisions and picks one of 8 turns.
**Learning:** REINFORCE. +1 per carrot, one update every 32 decisions, each turn judged by the reward up to 32 decisions ahead.

| Step | World | Training | Decisions |
|---|---|---|---|
| 1. No foxes | 128 × 64, 100 rabbits | 5 runs, from a random network | 0.43M |
| 2a. Foxes, no penalty | 512 × 256, 100 rabbits, 30 foxes | 100 runs, stopped early | + 1.35M |
| 2b. Foxes, penalty −1 | Same | 81 runs, reached the 3M limit | + 2.61M |
| 3. Test | Same | None: the saved best model plays 50 unseen games | – |

- 2a and 2b start from the **same** network and differ only in the penalty.
- **Validation:** every 10 runs, 15 games (30, 50 and 70 carrots). The best version is saved, and training stops after 5 validations without a new best.
- **Test:** seeds never used in training or validation. 15 and 100 carrots are amounts never seen in training.

## 2. Results

### Test: no penalty against penalty

Mean ± spread over 10 games per row. "Forage" is a hand-coded rabbit that eats and flees by fixed rules.

| Carrots | No penalty | Penalty −1 | Forage | Caught: no penalty | Caught: penalty |
|---|---|---|---|---|---|
| 15 *(new)* | 0.019 ± 0.011 | **0.061** ± 0.039 | 0.145 | 99% | **28%** |
| 30 | 0.052 ± 0.022 | **0.219** ± 0.043 | 0.411 | 98% | **30%** |
| 50 | 0.155 ± 0.031 | **0.357** ± 0.032 | 0.704 | 99% | **38%** |
| 70 | 0.250 ± 0.081 | **0.529** ± 0.093 | 0.920 | 95% | **44%** |
| 100 *(new)* | 0.402 ± 0.068 | **0.664** ± 0.100 | 1.027 | 91% | **50%** |

At 50 carrots, about 90 rabbits were alive at the end with the penalty, against fewer than 2 without it. Random rabbits score 0.000.

![Test by carrots](2_test_by_carrots.png)

### All trainings, and what differed

The test column averages 30, 50 and 70 carrots.

| Training | Start | Foxes in training | Penalty | Decisions | Best validation | Test |
|---|---|---|---|---|---|---|
| From scratch | Random network | 30 | No | 1.14M | 0.077 | 0.060 |
| Adaptive, seed 0 | Random network | 6–11 | No | 1.14M | 0.104 | 0.098 |
| Adaptive, seed 1 | Random network | 6–10 | No | 1.14M | 0.105 | not tested |
| Adaptive + penalty, seed 0 | Random network | 6–13 | −1 | 1.13M | 0.184 | 0.171 |
| Adaptive + penalty, seed 1 | Random network | 6–13 | −1 | 1.13M | 0.103 | not tested |
| 10 no-fox runs, then 10 with foxes | No-fox model | 30 | No | 1.13M | 0.131 | 0.124 |
| **No foxes first** | No-fox model (5 runs) | 30 | No | 1.79M | 0.150 | 0.152 |
| **No foxes first + penalty** | Same no-fox model | 30 | −1 | 3.05M | **0.405** | **0.368** |

## 3. Plots

### Training, validation and test
![Training, validation and test](1_training_validation_test.png)

The test marker is the saved best model, not the last one.

### Validation in every training
![All trainings](3_all_trainings.png)

Orange means trained with the penalty. The "10 no-fox runs" training is left out because it has only one validation. Test markers sit after the last validation, but show the best saved model.

## 4. Insights

1. **The penalty taught rabbits to flee.** In four validation games replayed with the foxes hidden from the rabbits' input, the share caught rose from about 38% to 97%, and offspring fell from 0.42 to 0.12. So the model survives because it reacts to foxes it sees.
2. **Without the penalty, the model mostly ignores foxes.** It goes straight 95–97% of the time. Hiding the foxes did not hurt it (0.16 with foxes visible, 0.22 hidden; only four games each).
3. **Surviving came first, babies followed.** In validation, the share caught fell from 97% to 36% between runs 10 and 40, while offspring tripled. The penalty did not make rabbits too scared to eat: they ate twice as many carrots (2.4 against 1.2 per starting rabbit at 50 carrots).
4. **The gain is not just from longer training.** The penalty model did use more decisions, partly because more rabbits stayed alive. But at about 1.3M decisions it already scored 0.405, while the other never passed 0.150, even by 1.8M.
5. **Eating first and the penalty work best together.** The penalty with adaptive difficulty from a random network was unreliable: one seed reached 0.184, the other scored 0.000 for four validations. The easy start gives the penalty something to build on. The final training also differs in fox numbers and length, so this is likely but not isolated.
6. **The model is not overfitting to its training games.** After run 40 training improves while validation dips from 0.405 to 0.355, which looks like overfitting. We checked with 81 games on layouts never used before, and the 81 training layouts (same carrot counts, 95% ranges in brackets):

   | Penalty model | Training layouts | New layouts |
   |---|---|---|
   | Run 40 (saved as best) | 0.352 [0.330, 0.374] | 0.370 [0.343, 0.396] |
   | Final, run 81 | 0.421 [0.399, 0.444] | 0.432 [0.408, 0.455] |

   Neither model does better on its training layouts, and the final model is better on new ones by 0.062 [0.043, 0.081]. Every training run also used a different layout. The validation dip came from having only 15 games. Not checked: other numbers of foxes or map sizes.
7. **Validation is higher than training, which is expected here.** In training rabbits sometimes pick random turns to explore. In validation they always take their best turn.
8. **Later training trades safety for food.** When always taking its best turn, the final model is caught more often than the run-40 model (47% against 38% on fresh games), but has more offspring. When picking random turns as in training, it is caught much less (43% against 62%), so its behaviour became more reliable.
9. **Carrots tempt the rabbits into danger.** With the penalty, the share caught rises from 28% at 15 carrots to 50% at 100. In four extra games per carrot count, a rabbit with a fox within 10 tiles was caught within 3 seconds about twice as often when it could also see a carrot (40% against 22% at 50 carrots). More carrots mean this happens more often. The forage rabbit puts fleeing first and does not have this problem (3% against 5%).
10. **There is room to improve.** The best model reaches about half the forage rabbit's score at 50 carrots (0.357 of 0.704). Fleeing even when a carrot is close is the clearest thing left to learn.

## 5. Limits

- The main experiment has **one seed**. The two adaptive + penalty trainings show how much luck matters.
- Validation uses only 15 games, so the saved "best" model is partly chosen by luck.
- Earlier trainings had other lengths and validated less often, so small differences between them mean little.
- There is no comparison with evolution yet, because no evolution test results exist.

## 6. Next

Run `python run_experiment.py`. It keeps seed 0 and adds seeds 1 and 2. If the penalty wins in all three, the main result is solid.
