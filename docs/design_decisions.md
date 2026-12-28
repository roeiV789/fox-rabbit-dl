# Design decisions and code changes (updated Dec 19, 2026)

A summary for both of us of what we decided, what changed in `code/`, and what is still open.

## 1. Decisions

| Topic | Decision |
|---|---|
| Map | One map only: the all-land **open field** (`map_source="flat"`), no sea |
| Bushes / cover | Not for now |
| Rabbit speed | **Constant** (`rabbit_speed = 3.0`). The only action is the **turn**. |
| Turn | **Discrete:** one of 8 relative turns: straight, ±45°, ±90°, ±135°, 180° (`animals.RABBIT_TURNS`). The network outputs 8 scores (logits). |
| Run length | **120 simulated seconds** by default. The `forage` baseline fills the 200-rabbit limit at ~165 s, so 120 s keeps the offspring count undistorted. Revisit once trained rabbits exist. |
| Starting difficulty | **Curriculum** (start easy, then harder). Plan in section 5C; not implemented yet. |
| Reward (RL) | **+1 per carrot**, nothing for births (they follow from meals), nothing for being caught (it ends all future meals) |
| Meal-count input | Scaled to progress toward the next birth: 0, 1/3, 2/3 |
| What we vary between runs | **Food placement** (seed) and **food ratio** (carrots per rabbit), not the map |
| Main comparison metric | **Direct offspring per starting rabbit** (founders' own babies only, no grandchildren) |
| RL network | One network shared by all rabbits. Evolution and hybrid give each rabbit its own copy. |
| RL update | REINFORCE, **no critic for now** (may be added later as a separate network so it can't affect the rabbits' decisions) |
| Inputs | Keep the **13 features** as they are (no extra inputs, to keep the rabbits from being "too smart") |
| Work split | **Roei: RL. Kadan: evolution.** |
| Architecture | **Small encoder Transformer** as in the course (DL8): each history step is a token; Linear 13 → 32 embedding; fixed sinusoidal positional encoding; 1 encoder block (2-head self-attention with padding mask, add & LayerNorm, MNN 32 → 64 → 32, add & LayerNorm); newest step → Linear 32 → 8 turn scores. 9,256 weights. Output layer starts at zero (all turns equally likely). Possible later baselines: the linear placeholder (no history) and a GRU/LSTM (recurrence instead of attention). |
| Order of work | Architecture first, then data generation, then improvements |
| Proposal | Update later (it still mentions cover and unseen maps) |

## 2. Code changes

All 89 tests pass, including graphics (`python -m unittest tests.test_maps tests.test_motion tests.test_simulation tests.test_viewer tests.test_world tests.test_training tests.test_batch_generator tests.test_rabbit_model tests.test_scripts`, run from `code/`).

| File | Change |
|---|---|
| `main.py` | Defaults: `map_source="flat"`, `birth_reward=0.0`, `death_reward=0.0`, `seconds=120.0`. Removed `exploration_std` (continuous-action noise, no longer used). |
| `animals.py` | New `RABBIT_TURNS` (the 8 allowed turns) and `snap_turn()` (rounds any turn to the nearest allowed one) |
| `world.py` | `_choose()` gives every rabbit full speed and rounds its turn to one of the 8, for all policies (random, forage, neural), so baselines and learned rabbits share the same action space. Foxes are unchanged. |
| `training.py` | The network outputs **8 logits**. While learning, a turn is sampled from their softmax (this is the exploration); when frozen, the highest-scoring turn is taken. The policy-gradient update uses a categorical distribution. |
| `rabbit_model.py` | Docstring: the model returns shape `[batch, 8]` |
| `brain.py` | `encode()` divides the meal count by `meals_per_birth`. `Brain` takes `meals_per_birth`. |
| `metrics.py` | New fields in `summary.json`: `founder_offspring` and `direct_offspring_per_founder` |
| `tests/test_training.py` | Test fixture updated to 8 outputs |
| `tests/test_world.py` | New `ScopeDecisionTests`: defaults, run length, constant speed, only the 8 turns used, turn rounding, scaled meal count, founder-only offspring |
| `code/README.md` | Parameter tables and file list updated to match |
| `main.py`, `world.py` | `create_run(config, trainer=...)` reuses an existing trainer, so **one network keeps learning across runs** (RL / none only; evolution's per-rabbit networks need Kadan's own rule between runs) |
| `training.py` | Optional `on_batch` hook: called with each batch just before the update (doesn't change learning) |
| `splits.py` (new) | Train / validation / test runs. Seeds 0–999 / 1000–1049 / 2000–2049; carrots 30–70 for training, 30/50/70 for validation and test, plus 15 and 100 for the outside-range test. Kadan can use the same file for evolution. |
| `batch_generator.py` (new) | The RL training loop: plays many runs with one trainer, logs each batch and run, optionally saves batches as `.npz`, validates a frozen copy, saves the model. `python batch_generator.py --help` |
| `placeholder_model.py` (new) | Minimal network (linear layer on the newest observation, starts as random): used by tests and as a no-history baseline |
| `rabbit_model.py` | **The Transformer** (`RabbitTransformer`, see Architecture above). Train it with `python batch_generator.py --model rabbit_model` |
| `tests/test_rabbit_model.py` (new) | 8 tests: shape and size, equal start scores, padding has no effect, step order matters, same scores with/without gradients, fixed positional encoding, one training run |
| `tests/test_training.py` | The old "no model defined" test now checks that the default model is the Transformer |
| `train.py` (new) | **Training + validation:** `python train.py --world easy --runs 40 --out runs/training/NAME`. Worlds: `easy` (128 × 64, no foxes) and `full` (512 × 256, 30 foxes). Writes `training_info.json` so the test knows the model and world. The command line moved here from `batch_generator.py` (old commands still work). |
| `run_test.py` (new) | **Test:** `python run_test.py runs/training/NAME`. Frozen network on the test seeds (2000+), 30/50/70 and 15/100 carrots, same world as training (warns if you test on a different one). Saves `test/test_runs.csv`, `test/test_summary.csv`, `test/test_summary.json`. |
| `tests/test_scripts.py` (new) | `train.py` → `run_test.py` end to end on a tiny world |
| `tests/test_batch_generator.py` (new) | 9 tests: splits don't overlap and are repeatable, the network persists across runs, batch shapes/padding, returns, evaluation doesn't change weights |

## 3. Quick balance check (300 simulated seconds, 3 seeds each)

Run before the switch to discrete turns and the 120 s default, so treat these numbers as indicative.

100 rabbits, 30 foxes, 50 carrots, population limit 200.

| Rabbit policy | Outcome | Carrots eaten (all rabbits) | Direct offspring per founder |
|---|---|---|---|
| `random` | **Extinct after 77–108 s** | **2–3 in total** | 0 |
| `forage` (hand-written) | Survives; reaches the 200 limit at **164–182 s** | ~1,300 | **1.2–1.3** |

What this tells us:
- **The game is learnable:** a sensible rule-based rabbit does well, so a learned one can too.
- **Rewards are very rare at the start.** An untrained network behaves almost like `random`: 100 rabbits find 2–3 carrots before all being caught. RL will get almost no signal at first. See open question C.
- **The population limit is reached quickly** with good behaviour, and after that births are blocked. See open question D.

## 4. Fair budget between methods (agreed)

- Measure every method in the same units: **total rabbit decisions** (`rabbit_decisions` in `summary.json`) and **CPU/GPU time** (`cpu_seconds`, `update_seconds`).
- Give every method the **same tuning budget**, e.g. the same number of hyperparameter settings tried.
- Use the **same training seeds** and the **same test seeds** for all methods.
- Evaluate with learning and mutation **frozen**.

## 5. Open questions

**A. Update rule: keep REINFORCE or switch to actor-critic?**
The current code (REINFORCE) adds up future carrots only until the end of each 32-step window, so dying near the end of a window looks almost free. Actor-critic adds a second output to the network that estimates "how many more carrots can I expect from here?". It's used to (1) estimate the carrots after the window ends, and (2) judge each action as better or worse than expected. Learning becomes faster and less noisy. Evolution ignores this extra output.

**B. Continuous or discrete turn? Decided: discrete (8 turns), implemented.**

**C. Curriculum: start easy, then harder.**

**Update, 23 Dec: RL no longer uses the adaptive rule in its main setup.** It trains without foxes first (128 × 64), then on the full field with 30 foxes and a −1 penalty for being caught (`run_experiment.py`). The version without the penalty was tried once (seed 0, 23 Dec) and dropped on 27 Dec: it did far worse. Final results with three seeds are in `results/final/summary.md`, and `docs/evolution_results_guide.md` explains how to add evolution. The final test is unchanged: 512 × 256, 100 rabbits, 30 foxes, `splits.test_runs`. The adaptive option described below still exists as `train.py --adaptive`.

**Earlier decision (22 Dec): both methods use Kadan's rule.**

RL trains on the same 512 × 256 field as evolution, and `train.py --adaptive` calls the same function (`evolve.adapt`): every 30 simulated seconds foxes and carrots move toward `difficulty_targets(population)`, by at most 2 foxes and 10 carrots. It starts from the same 30 rabbits, 8 foxes and 125 carrots. Because RL plays separate 120 s runs, foxes, carrots and the number of survivors (at least 25, like the rescue) carry over to the next run.

- **Remaining difference:** evolution's rescue acts the moment 20 rabbits are left; RL refills only at the start of the next run.
- **Death penalty:** 0 in the main comparison, because evolution gets no hand-made survival bonus either. `--death-reward -1` is an optional extra RL experiment, reported separately.
- **Final test:** always the fixed world (100 rabbits, 30 foxes, `splits.test_runs`), never the adaptive one.
- **Long test (27 Dec):** the same fixed world and test seeds, 5 games per carrot count, 1,800 simulated seconds instead of 120 (`run_test.py --seconds 1800`). Networks stay frozen, with no rescue and no mutation. Measures offspring per founder, life expectancy (time lived by all rabbits / rabbits caught), rabbits alive at the end and games that died out. Both methods need the same length and the same 200-rabbit limit.
- **Still missing for evolution:** a frozen test on those runs, a rule for choosing which rabbit's network to test, and CPU time saved in checkpoints.

The earlier plan (small field first) is kept below for reference. The 128 × 64 results are a side experiment.

Measurements: random rabbits (a stand-in for an untrained network), 120 s, 100 rabbits, 2 seeds each. "Carrots per rabbit" = carrots eaten ÷ 100.

| Field size | Foxes | Carrots | Random: carrots per rabbit | Random: outcome | Wall time per run |
|---|---|---|---|---|---|
| 512 × 256 (default) | 30 | 50 | 0.01 | extinct at 93–120 s | ~3 s |
| 512 × 256 | 0 | 500 | 0.57 | alive | |
| 512 × 256 | 0 | 2,400 | **3.23** | alive | **~49 s** |
| 512 × 256 | 10 | 2,400 | 1.78 | 92 of 100 caught | ~25 s |
| 128 × 64 | 0 | 150 | **3.74** | alive | ~3 s |
| 128 × 64 | 5 | 150 | 0.97 | extinct at 72–96 s | |
| 128 × 64 | 15 | 50 | 0.10 | extinct at ~30 s | |

What matters is **carrot density** (carrots per cell), not the carrot count. Two ways to get an easy first stage:
1. **Keep the 512 × 256 field and use ~2,400 carrots.** The map stays the same, but runs are ~12× slower, because each rabbit currently checks every carrot to find the nearest one. A faster nearest-carrot lookup would fix this.
2. **Use a smaller open field (128 × 64) for the early stages.** Runs stay fast. The terrain is still all grass, just smaller.

Planned stages (example with option 2):

| Stage | Field | Foxes | Carrots | What the rabbits learn |
|---|---|---|---|---|
| 1 | 128 × 64 | 0 | 150 | Find and eat carrots |
| 2 | 128 × 64 | 2–3 | 150 | Eat, and turn away from a fox |
| 3 | 256 × 128 | 5–15 | 50–150 | Sparser food, more danger |
| 4 (target) | 512 × 256 | 30 | 50 (and the food ratios we test) | The real task |

- **Moving to the next stage:** when the average carrots per rabbit over the last few training runs passes a threshold (e.g. 2× the random baseline at that stage), or after a fixed number of runs, whichever comes first.
- **Fairness:** RL, evolution and hybrid get **the same stages and the same rule**, and the decisions spent in every stage count toward each method's budget.
- **Evaluation** is only ever on the target stage (with frozen learning), never on the easy stages.
- Where it lives: in the training loop (not built yet), which starts a new run with the current stage's settings each time a run ends. The simulation itself needs no change, because field size, foxes and carrots are already settings.

**D. Run length. Decided: 120 s default.** Training still needs a loop that starts a new run (new seed, food settings and curriculum stage) whenever a run ends or goes extinct. That loop doesn't exist yet.

**E. Food settings for train/test.**
"Placement" = where carrots appear (currently uniformly random; the seed changes the positions). "Ratio" = carrots per rabbit (`food` vs. `rabbits`). `respawn_seconds = 1.5` means an eaten carrot reappears somewhere random after 1.5 s, so the carrot count stays close to `food`. Suggested split: train on a range (e.g. 30–70 carrots with new seeds), test on new seeds inside the range and on values outside it (e.g. 15 and 100).

**F. Baselines: how they're produced.**
A baseline isn't training data. It's the same evaluation run with a different rabbit controller:

| Baseline | Training needed? | How |
|---|---|---|
| `random` | No | `rabbit_brain="random"`, already in the code |
| `forage` | No | `rabbit_brain="forage"`, already in the code |
| MLP (latest observation only) | **Yes**, with exactly the same pipeline, budget and curriculum as the Transformer | A second option for `build_model()` that ignores the history |

Then one evaluation script runs **every controller** (random, forage, MLP, Transformer × evolution / RL / hybrid) on **the same test seeds and food settings** and collects `direct_offspring_per_founder` into one table (`metrics.compare()` already merges run summaries into a CSV).

## 6. Next steps

1. Decide A (actor-critic) and the curriculum option in C (bigger carrot count vs. smaller early field).
2. Write the Transformer in `rabbit_model.py` (small: 1–2 layers, width ~32, 8 output scores).
3. Build the training loop across runs: new run per seed, food randomization (E) and curriculum stages (C).
4. Build the evaluation script that runs every controller on the same test settings (F).
