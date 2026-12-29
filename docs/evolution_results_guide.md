# How to produce the evolution results

The RL results are finished: see [results/final/summary.md](../results/final/summary.md). This guide produces the same plots and tables for the **Transformer evolution** (`--evolve`, not NEAT), so that both methods end up in the same figures.

Trained networks and `code/genome` are skipped by Git, so pushing code alone does not share results. Step 4 takes care of that.

## 1. Get the code

```
git fetch origin
git checkout main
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

### Optional extended training experiment

From `code`, start one adaptive Transformer population with 30 rabbits, 8 foxes and 125 carrots.
Every 30 simulated seconds, the recent mean population sets targets for foxes and carrots.
The limits per adjustment are two foxes and ten carrots. See the adaptive schedule in `code/README.md`.
The second command resumes after an interruption. Run only one process per checkpoint.

```powershell
python main.py --evolve --headless --adaptive --seed 1 --until-hours 3000 --rabbit-limit 200 --stop-at-limit --every 1800 --checkpoint genome/long/evolution_1.pt
python main.py --evolve --headless --resume --until-hours 3000 --every 1800 --checkpoint genome/long/evolution_1.pt
```

- Training ends at 200 living rabbits or 3,000 simulated hours, whichever comes first. The checkpoint preserves both adaptive mode and the stop setting. At the population limit, the CSV includes a final sample even between minutes and the JSON records `stop_reason` as `rabbit_limit`.
- The target includes time already saved. Press Ctrl+C once and wait for the process to exit. A crash can lose up to 1,800 simulated seconds.
- On Windows, add `--keep-awake` to each command to request protection from idle sleep during training. The screen may turn off. Closing the lid or selecting Sleep can still suspend the run.
- The terminal prints one row every ten simulated minutes. Elapsed simulation time and average lifespan are in minutes. Births, rescued rabbits and captures are cumulative.
- The main checkpoint contains the living networks, simulation and random states, settings, cumulative counters and minute history. Back up the directory, including any newer `.pt.pending` file. Git ignores it.
- The CSV records the initial state and each full minute. Births, rescue children, captures, meals, decisions and time at the population limit are cumulative. The lifespan column covers the last 100 captures. The JSON has the current settings, counts and active session times accumulated across restarts. The live HTML includes every minute from the start of the extended run and updates every ten simulated minutes and at shutdown. Select any sample with the slider. Return to Latest to resume auto-refresh.
- Additional checkpoints capture hour 3, the first whole second at or above 3 million decisions, and every 100 hours. Use `evolution_1_3M_decisions.pt` for a similar decision budget to RL. Treat the 3,000-hour result as a separate experiment. Keep different budgets in separate output folders when plotting and use independent seeds for repeated trials.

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
