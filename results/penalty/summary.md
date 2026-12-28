# Side experiment: a stronger penalty for being caught (28 December 2026)

**Main result:** with a penalty of −3 instead of −1, RL rabbits live about 30% longer in the short test and have about the same number of offspring. The main results in [results/final](../final/summary.md) use −1.

## How it was done

- Three trainings (seeds 0, 1, 2) with −3. Everything else is the same as in the main experiment: about 3 million decisions, the same validation, and the same starting network from the no-fox stage for each seed.
- Short test: 2 minutes, 10 games per carrot count. Long test: 30 minutes, **1 game** per carrot count. For the long test, −1 and the hand-coded rabbit are shown on that same game only, so their numbers differ from the main results.
- "Clearly better" means that all three trainings with one penalty beat all three with the other.
- "No penalty" is one older training (seed 0) with fewer validation games.

## During training

![During training](1_during_training.png)

- With −3, rabbits were still getting safer when training ended: 13 to 29% caught at the last validation, against 45 to 49% with −1.
- We save the version with the most offspring, so most of these careful versions were not the ones we tested. In seed 1 the saved version is from run 30 (40% caught, 0.50 offspring), while run 70 had 13% caught and 0.45 offspring.

## Short test

![Short test](2_short_test.png)

| Carrots | Offspring, −1 | Offspring, −3 | Caught, −1 | Caught, −3 | Life expectancy, −1 | Life expectancy, −3 |
|---|---|---|---|---|---|---|
| 15 | 0.10 ± 0.04 | 0.08 ± 0.02 | 33% ± 9% | 25% ± 3% | 291 ± 95 s | 383 ± 51 s |
| 30 | 0.28 ± 0.07 | 0.26 ± 0.03 | 39% ± 5% | **32% ± 3%** | 200 ± 38 s | **258 ± 47 s** |
| 50 | 0.47 ± 0.08 | 0.47 ± 0.06 | 43% ± 6% | 37% ± 4% | 156 ± 36 s | 198 ± 40 s |
| 70 | 0.60 ± 0.08 | 0.58 ± 0.03 | 50% ± 4% | **42% ± 4%** | 118 ± 17 s | **154 ± 25 s** |
| 100 | 0.72 ± 0.03 | 0.74 ± 0.03 | 55% ± 4% | **46% ± 8%** | 94 ± 11 s | **128 ± 39 s** |

Mean ± spread between the three trainings. Bold = clearly better.

- **Safety:** −3 is better on average at every carrot count, and clearly better at 30, 70 and 100. Some of these wins are narrow, and seed 2 improved the most.
- **Offspring:** no clear difference anywhere.
- **Having a penalty matters more than its size.** Without one, 91 to 99% of the rabbits are caught.
- **More carrots still mean shorter lives.** With 100 carrots 46% are caught, against 20% for the hand-coded rabbit.

## Long test

![Rabbits over time](3_long_test_over_time.png)

![Long test by carrots](4_long_test.png)

- No population died out with either penalty.
- Life expectancy is higher on average with −3 at every carrot count, but clearly only with 15 carrots (626 against 447 s).
- The number of rabbits alive at the end shows no clear difference.
- With one game per carrot count this is only a supporting check.

## Limits

- Three trainings per penalty show the spread only roughly.
- Both penalties were compared on the same test games. If −3 is used for a final run, that run should be tested on new games.
