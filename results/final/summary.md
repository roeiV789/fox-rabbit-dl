# RL results (28 December 2026)

**Main result:** after about 3 million decisions, RL rabbits find food, flee from foxes and keep their population alive. In short games they have about two thirds as many offspring as a hand-coded rabbit. In 30-minute games no RL population died out (0 of 75).

Evolution is not in these figures yet. How to add it: [evolution_results_guide.md](../../docs/evolution_results_guide.md). All numbers: [tables.md](tables.md).

## How it was done

- **One network for all rabbits**, a small Transformer with 9,256 weights, trained with REINFORCE.
- **Training:** 5 runs without foxes on a small field, then the full field with 30 foxes. Reward: +1 per carrot, −1 when caught.
- **Three separate trainings** (seeds 0, 1, 2) with identical settings. We report all three.
- **Validation:** 30 games every 10 runs. The version with the most offspring is saved.
- **Test:** the saved network is frozen and plays layouts it has never seen, with 15, 30, 50, 70 and 100 carrots. 15 and 100 were never used in training.
  - Short test: 2 minutes, 10 games per carrot count.
  - Long test: 30 minutes, 5 games per carrot count.
- **Hand-coded rabbit:** follows fixed rules (flee from a close fox first, otherwise go to the nearest carrot). It is a reference, not a competitor. Rabbits that turn randomly have 0 offspring.

## Training

| Training | Runs | Simulated hours | Decisions | CPU time* | Best validation | Test (30/50/70 carrots) |
|---|---|---|---|---|---|---|
| Seed 0 | 5 + 81 | 2.82 | 3.05M | 14 min | 0.388, run 60 | 0.37 |
| Seed 1 | 5 + 84 | 2.86 | 3.05M | 16 min | 0.501, run 70 | 0.47 |
| Seed 2 | 5 + 66 | 2.37 | 3.01M | 14 min | 0.515, run 60 | 0.51 |

\* Training only. Validation is not included.

![RL training](1_rl_training.png)

**What we learn**

1. **All three trainings learned to flee and then to reproduce.** At the start nearly every rabbit is caught. By the end of training it is about half.
2. **Surviving comes first.** In seeds 0 and 1 the share caught in validation drops between runs 10 and 40, and offspring rise at the same time.
3. **Luck decides how fast it goes.** Seed 2 already flees after 10 runs, seeds 0 and 1 need 30 to 40. One training would have given a misleading picture.
4. **No sign of overfitting.** Test scores are close to the best validation scores in all three seeds.
5. **Validation is above training, as expected.** During training rabbits sometimes try random turns. In validation they always take their best turn.
6. **Training may have stopped a little early.** All three ended at the 3-million limit, not by early stopping, and the best versions came late (runs 60 to 70).

## Short test

![Short test](3_short_test.png)

| Carrots | Offspring, RL | Offspring, hand-coded | Caught, RL | Caught, hand-coded | Life expectancy, RL | Life expectancy, hand-coded |
|---|---|---|---|---|---|---|
| 15 | 0.10 ± 0.04 | 0.15 | 33% ± 9% | 31% | 291 ± 95 s | 301 s |
| 30 | 0.28 ± 0.07 | 0.41 | 39% ± 5% | 25% | 200 ± 38 s | 322 s |
| 50 | 0.47 ± 0.08 | 0.70 | 43% ± 6% | 23% | 156 ± 36 s | 331 s |
| 70 | 0.60 ± 0.08 | 0.92 | 50% ± 4% | 20% | 118 ± 17 s | 356 s |
| 100 | 0.72 ± 0.03 | 1.03 | 55% ± 4% | 20% | 94 ± 11 s | 351 s |

Mean ± spread between the three trainings. Offspring are per starting rabbit.

**What we learn**

1. **RL reaches 65 to 70% of the hand-coded rabbit's offspring** at every carrot count. All three trainings stay below it everywhere, so this difference is clear.
2. **It works on carrot counts it never trained on.** The gap to the hand-coded rabbit is no bigger at 15 and 100 carrots.
3. **More food makes RL rabbits less safe.** From 15 to 100 carrots their life expectancy falls from 291 to 94 seconds, while the hand-coded rabbit's rises. An earlier check on one model showed why: with a fox nearby, a rabbit was caught almost twice as often when it could also see a carrot. RL learned to fear foxes, but not to put safety before food.
4. **Extra food still pays off.** Despite the danger, offspring grow with every step in carrots.

## Long test

![Rabbits over time](4_long_test_over_time.png)

**What we learn**

1. **The population first shrinks, then recovers.** With 30 or more carrots, RL loses about a fifth of its rabbits in the first minute and is back at 100 after 3 to 6 minutes. With 15 carrots it loses about a third and does not get back to 100 on average. Newly started rabbits need three carrots before the first baby, while foxes hunt from the start. A 2-minute test ends close to the lowest point, so it hides that the population can grow.
2. **With 30 or more carrots every RL training grows** well above 100 rabbits, and faster with more carrots.
3. **15 carrots is the real survival test.** The three trainings end very differently: 41, 150 and 84 rabbits.
4. **The hand-coded rabbit grows much faster.** It reaches the 200 limit within about 2 to 8 minutes with 30 or more carrots.

![Long test by carrots](5_long_test.png)

| Carrots | Alive after 30 min, RL | Alive, hand-coded | Life expectancy, RL | Life expectancy, hand-coded | Games died out, RL |
|---|---|---|---|---|---|
| 15 | 92 ± 55 | 128 | 437 ± 99 s | 384 s | 0 of 15 |
| 30 | 176 ± 18 | 199 † | 318 ± 95 s | 469 s | 0 of 15 |
| 50 | 189 ± 8 † | 200 † | 232 ± 46 s | 444 s | 0 of 15 |
| 70 | 189 ± 8 † | 200 † | 194 ± 38 s | 431 s | 0 of 15 |
| 100 | 197 ± 1 † | 200 † | 174 ± 40 s | 408 s | 0 of 15 |

† At the 200-rabbit limit more than 10% of the time, so births were held back.

**What we learn**

1. **RL populations sustain themselves.** None of the 75 games died out.
2. **A similar number of rabbits can hide very different lives.** With 100 carrots both kinds end near 200 rabbits, but RL rabbits live less than half as long. RL replaces its losses with many births.
3. **From 50 carrots up, the number of rabbits no longer separates good from very good,** because of the 200 limit. Life expectancy still does.
4. **The best training in short games is not the best in long ones.** Seed 2 has the most offspring in the short test at 30, 50 and 70 carrots, but the shortest lives and the fewest offspring per starting rabbit in the long test at the same counts. We pick the saved version by short games, which may favour risky rabbits. With three trainings this is a hint, not proof.
5. **Offspring per starting rabbit is not a useful score here.** It ends near 1.2 for RL at every count from 30 carrots up, because in a stable population births and deaths balance.

## Limits

- Three trainings show the spread only roughly.
- The death penalty was chosen after one earlier comparison (seed 0, with and without it, see [rl_summary](../rl_summary/summary.md)). That comparison used the same short test games, so the short test is not completely untouched.
- A stronger penalty (−3) gave safer rabbits with about the same number of offspring, see [the penalty experiment](../penalty/summary.md). These results use −1.
- All tests use 30 foxes and one field size. Other values were not tested.
- All networks were trained in 2-minute runs that start with 100 rabbits, so long games with nearly 200 rabbits are new to them.
- The 200-rabbit limit cuts off the results with much food.

## For the comparison with evolution

Compare offspring in the short test, and rabbits alive (15 and 30 carrots) and life expectancy in the long test. One method is "better" only if all its trainings beat all trainings of the other.
