## Training

| Training | Length | Simulated hours | Decisions | CPU time (without validation) | Best validation | Ended by / extra help |
|---|---|---|---|---|---|---|
| RL, seed 0 | 5 + 81 runs | 2.82 | 3.05M | 14 min | 0.388, run 60 | decision limit |
| RL, seed 1 | 5 + 84 runs | 2.86 | 3.05M | 16 min | 0.501, run 70 | decision limit |
| RL, seed 2 | 5 + 66 runs | 2.37 | 3.01M | 14 min | 0.515, run 60 | decision limit |

## Short test (120 s, 10 games per carrot count)

| Carrots | Rabbits | Offspring per starting rabbit | Carrots eaten per starting rabbit | Share caught | Life expectancy (s) | Alive at end |
|---|---|---|---|---|---|---|
| 15 | RL | 0.10 ± 0.04 | 1.00 ± 0.23 | 33% ± 9% | 291 ± 95 | 74 ± 8 |
| 15 | Hand-coded rabbit | 0.15 | 1.18 | 31% | 301 | 80 |
| 30 | RL | 0.28 ± 0.07 | 1.86 ± 0.35 | 39% ± 5% | 200 ± 38 | 80 ± 5 |
| 30 | Hand-coded rabbit | 0.41 | 2.43 | 25% | 322 | 109 |
| 50 | RL | 0.47 ± 0.08 | 2.87 ± 0.45 | 43% ± 6% | 156 ± 36 | 89 ± 5 |
| 50 | Hand-coded rabbit | 0.70 | 3.95 | 23% | 331 | 145 |
| 70 | RL | 0.60 ± 0.08 | 3.69 ± 0.49 | 50% ± 4% | 118 ± 17 | 89 ± 6 |
| 70 | Hand-coded rabbit | 0.92 | 5.53 | 20% | 356 | 181 |
| 100 | RL | 0.72 ± 0.03 | 4.53 ± 0.38 | 55% ± 4% | 94 ± 11 | 92 ± 6 |
| 100 | Hand-coded rabbit † | 1.03 | 7.20 | 20% | 351 | 199 |

## Long test (1800 s, 5 games per carrot count)

| Carrots | Rabbits | Alive at end | Games died out | Life expectancy (s) | Offspring per starting rabbit | Time at the 200 limit |
|---|---|---|---|---|---|---|
| 15 | RL | 92 ± 55 | 0.00 ± 0.00 | 437 ± 99 | 0.79 ± 0.17 | 0% ± 0% |
| 15 | Hand-coded rabbit | 128 | 0.00 | 384 | 0.92 | 0% |
| 30 | RL | 176 ± 18 | 0.00 ± 0.00 | 318 ± 95 | 1.16 ± 0.17 | 3% ± 5% |
| 30 | Hand-coded rabbit † | 199 | 0.00 | 469 | 1.55 | 45% |
| 50 | RL † | 189 ± 8 | 0.00 ± 0.00 | 232 ± 46 | 1.23 ± 0.12 | 12% ± 5% |
| 50 | Hand-coded rabbit † | 200 | 0.00 | 444 | 1.70 | 62% |
| 70 | RL † | 189 ± 8 | 0.00 ± 0.00 | 194 ± 38 | 1.18 ± 0.05 | 17% ± 4% |
| 70 | Hand-coded rabbit † | 200 | 0.00 | 431 | 1.75 | 70% |
| 100 | RL † | 197 ± 1 | 0.00 ± 0.00 | 174 ± 40 | 1.20 ± 0.09 | 24% ± 5% |
| 100 | Hand-coded rabbit † | 200 | 0.00 | 408 | 1.67 | 73% |

Mean ± standard deviation between trainings (seeds). † = at the 200-rabbit limit more than 10% of the time, so births were held back.
