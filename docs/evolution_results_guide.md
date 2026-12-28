# How to produce the evolution results

The RL results are finished: see [results/final/summary.md](../results/final/summary.md). This guide produces the same plots and tables for the **Transformer evolution** (`--evolve`, not NEAT), so that both methods end up in the same figures.

Trained networks and `code/genome` are skipped by Git, so pushing code alone does not share results. Step 4 takes care of that.

## 1. Get the code

```
git fetch origin
git checkout rl-transformer-scripts
git pull
pip install matplotlib
cd code
```

## 2. Train three separate populations

RL has three trainings, because a single one can be lucky. Do the same with three seeds:

```
python main.py --evolve --headless --minutes 180 --seed 1 --checkpoint genome/evolution_1.pt
python main.py --evolve --headless --minutes 180 --seed 2 --checkpoint genome/evolution_2.pt
python main.py --evolve --headless --minutes 180 --seed 3 --checkpoint genome/evolution_3.pt
```

- 180 simulated minutes is close to what RL used (2.4 to 2.9 simulated hours, about 3 million decisions).
- `--adaptive`, `--foxes` and the mutation settings are your choice. **Use the same ones for all three runs** and decide before looking at test results.
- To continue a stopped run, use the same `--checkpoint` with `--resume` and `--minutes` set to what is left.
- Write down how long each run took in real time. It is not saved in the checkpoint.
- If you already have a trained population from such a run, you can start with step 3.

## 3. Test them on the same games as RL

```
python run_comparison_test.py genome/evolution_1.pt --name evolution_1
python run_comparison_test.py genome/evolution_2.pt --name evolution_2
python run_comparison_test.py genome/evolution_3.pt --name evolution_3
```

Every name must start with `evolution`. Each test plays 50 short games (2 minutes) and 25 long games (30 minutes) and can take an hour or more. `--workers 6` is faster on a computer with enough cores.

| | RL | Evolution |
|---|---|---|
| Games | Seeds 2000+, 100 rabbits, 30 foxes, 15/30/50/70/100 carrots | The same games |
| Networks | One network for all rabbits | 100 starting rabbits get networks drawn from the living rabbits in the checkpoint |
| During the test | No learning | No mutation (babies copy their parent exactly) and no rescue |
| Turn | Highest score | Highest score (temperature 0) |

The RL network was picked by validation. Evolution uses its final population, because older ones are not kept. Mention this in the report.

## 4. Draw the plots and share the results

```
python plot_final_results.py
```

This copies the test results to `results/final/data` and redraws every figure and table with both methods, plus `2_evolution_training.png`. Then:

```
cd ..
git add results/final
git commit -m "Add evolution results"
git push
```

Please also send the three `.pt` files directly (Drive, for example), so we have a backup.

## 5. What to write for each figure

Follow [results/final/summary.md](../results/final/summary.md): what the figure shows, what we learn from it, and what it cannot tell us.

Rules we fixed before seeing the comparison:

- One method is "better" at a carrot count only if **every** training of one beats **every** training of the other. Otherwise: "no clear difference".
- Main result: 30, 50 and 70 carrots. 15 and 100 were never used in RL training and show how it handles new conditions.
- Short test: compare **offspring per starting rabbit**. Long test: compare **rabbits alive** and **life expectancy**. Offspring says little in the long test, because every stable population ends up near one child per rabbit.
- Results marked † were at the 200-rabbit limit for more than 10% of the time.
- Do not compare the "avg lifespan" in the evolution report with our life expectancy. The report averages the last 100 rabbits caught; ours also counts rabbits that are still alive.
