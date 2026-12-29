# Meadow Lab

Meadow Lab simulates rabbits, foxes and food on a grid of land and water. Animals move continuously between cells. [main.py](main.py) is the entry point for both interactive and headless runs.

## Mixed island simulation

From `code`, run `python mixed.py` to open a random island. Use `--seed 42`
to repeat a map and founder draw, `--speed 4` to accelerate the viewer, or
`--headless` for a run without graphics. Each game lasts up to 30 simulated
minutes by default. Change it with `--minutes`. Esc ends the game and saves results.

| Color | Group | 40 starting policies |
|---|---|---|
| Blue | RL | The three validation-selected models from the −1 penalty runs, split 14/13/13 with seeded ordering |
| White | Neuroevolution | 40 distinct rabbits sampled from the final seed-42 Transformer population |
| Pink | NEAT | 40 distinct rabbits sampled from the final seed-42 NEAT population |

Teams are shuffled across starting positions. Every rabbit picks its highest scoring
turn. After three carrots a child inherits its parent's exact policy and starts
with fresh observations. There is no rescue, mutation or training. The shared
`--rabbit-limit` defaults to 200. At capacity, births are blocked until a slot
opens. The game continues if a team dies out. Foxes and carrots adapt to the
combined population every 30 simulated seconds. Click a rabbit for its source
policy and, for NEAT, its network.

Each run saves its seed, map, settings, events and lifetime records under
`code/runs/mixed/`. Follow `teams.csv` for population, cumulative births and
captures per group, and `team_summary.json` for final counts. Join `policies.csv`
to `rabbits.csv` by rabbit ID for individual outcomes. Policy sources refer to
RL training seeds or saved evolutionary rabbit IDs. This shared ecosystem measures
competition on a new terrain, a different experiment from isolated fixed-world tests.

## Asexual NEAT

### Extended adaptive run

From `code`, use a new checkpoint name for each independent training.

```powershell
python main.py --neat --adaptive --seed 42 --until-minutes 4000 --rabbit-limit 200 --stop-at-limit --every 600 --speed 8 --keep-awake --checkpoint genome/long/neat_seed42.pt
Start-Process ".\genome\long\neat_seed42.html"
```

The first command runs the viewer. Open the report in a second terminal.
Click a rabbit to inspect its network and a neuron to filter connections. Space
pauses the simulation and Esc saves and closes the window. To continue, replace
`--seed 42` with `--resume`. Add `--headless` for maximum speed. The time target
is absolute. Omit `--keep-awake` outside Windows.

The checkpoint saves the living genomes, innovation registry, species, simulation
state, random streams, training metrics and network history. The report includes
all living rabbits plus the fitness leader and the rabbit with the most hidden
nodes, when distinct, at minute zero and every ten minutes. CSV rows contain
minute statistics. JSON contains settings and totals. The first occurrence of
200 rabbits triggers a final save, including a partial minute if needed.

### Short runs

Run these commands from `code`. NumPy evaluates the networks, PyTorch saves and
loads checkpoints, and pygame-ce displays the interactive viewer. With the project
requirements and PyTorch installed, start a new run with one of the following commands.

```powershell
# Interactive, with the default checkpoint genome/neat.pt
python main.py --neat

# Separate adaptive experiment with its own checkpoint and report
python main.py --neat --adaptive --headless --minutes 15 --checkpoint genome/neat1.pt
```

To watch the second experiment for two more simulated minutes, run

```powershell
python main.py --neat --resume --minutes 2 --checkpoint genome/neat1.pt
```

Use `--headless` to continue training without opening a window. The default
duration is 120 simulated seconds. A short run may finish before any hidden
neurons appear. Open the matching HTML file (by default `genome/neat.html`)
to inspect the best living network or choose any living rabbit by ID. Use the
arrows to browse, click a neuron to isolate its connections and hover over an
edge to see its weight. Disabled connections can be shown as dashed lines.
Selecting a rabbit pauses refresh. Recheck **Refresh every 3 seconds** to
follow the selection until that rabbit dies, then the report returns to the leader.
The charts track topology, species, fitness, structural changes and inference
time from the beginning of the run. The species chart shows the six largest
groups across the run separately and combines the rest.

### Inheritance and selection

This continuous NEAT variant has asexual reproduction only. Founders independently
initialize all 104 connections from the 13 current observation features to the
eight turn scores, with eight zero biases and no hidden neurons. They use one
observation per decision. The Transformer uses a history of up to 16 observations.
Policies stay fixed during life. Turn selection uses temperature 0.1 by default.
Set `--temperature 0` for deterministic argmax.

Every third carrot produces a child of the rabbit that ate it, subject to the
population limit. Every child, including each rescue child, inherits exactly one
parent's genome. Independent mutation draws can leave an exact copy. A split
disables one connection and inserts a tanh neuron with incoming weight 1 and
the original outgoing weight. New edges follow the feedforward order, including
disabled edges when checking for cycles. A persistent registry identifies
matching connections and splits across lineages.

At 20 survivors, the simulator selects five rescue parents without replacement.
Each parent's weight is `(3 × natural offspring + meals + 0.01 × seconds alive) / species size`.
If all remaining fitness scores are zero, weights use inverse species size alone.
Rescues earn no reproduction credit. Only original survivors are eligible within
a rescue event. Species affect rescue selection only. Foxes and natural births
continue to decide survival and reproduction.

Each newborn joins the closest compatible species or starts a new one. Assignments
refresh every 30 simulated seconds. Distance is six times the number of unmatched
connection genes divided by the larger genome's connection count, plus the mean
absolute weight difference across matching genes. The default threshold is 0.36.

### NEAT options

| Option | Default | Effect |
|---|---:|---|
| `--weight-rate` | 0.80 | Probability of perturbing all connection weights |
| `--bias-rate` | 0.20 | Probability of perturbing all output and hidden biases |
| `--node-rate` | 0.03 | Probability of attempting one split |
| `--connection-rate` | 0.05 | Probability of adding a forward connection if space exists |
| `--toggle-rate` | 0.01 | Probability of switching one connection on or off |
| `--mutation-std` | 0.10 | Gaussian noise standard deviation for weight and bias changes |
| `--species-threshold` | 0.36 | Maximum compatibility distance, set when starting a run |

Both birth types use these settings. Rates and noise can change on resume.
The checkpoint preserves the population, living rabbits' parent IDs and fitness
components, species, innovations, partial minute counters and random streams.
Inference times measure wall time and will vary between runs. Use the same
mode and path on resume. Transformer checkpoints require `--evolve`.
Both modes support `--every`, `--adaptive`, `--no-adaptive` and the population
and environment settings described below.

## Continuous Transformer evolution

From this directory, run a new population and then extend the same simulation.
Use --minutes for the duration of each run, or --seconds for seconds. On resume,
the requested duration is added to the saved time. The terminal displays cumulative
simulated seconds and minutes. The autosave interval --every remains in seconds.

```powershell
python main.py --evolve --minutes 2 --rabbits 100 --foxes 10 --food 50 --mutation-std 0.01
python main.py --evolve --resume --headless --minutes 10
```

Each survivor keeps its own Transformer. Every third carrot produces a mutated
copy at the parent position, up to the population limit (200). Predation removes
individuals. There is no optimizer or ranking. New evolution runs default to 10 foxes.
At 20 survivors, five randomly selected parents each produce one mutated child,
bringing the population to 25. Newborns spawn on random land, preferably outside
capture range. Smaller saved populations get groups of five until above 20.
Rescue mutations alternate between two groups of five. The first uses two
0.01, two 0.04 and one 0.08 standard deviations. The next uses one 0.01,
two 0.04 and two 0.08. Parents are shuffled first. The saved rescue count
preserves the cycle across restarts. This also applies to existing runs.
Rescue births are counted separately
from natural births. Rescue is enabled by evolve.py and disabled by default for
other experiments.

The default checkpoint is genome/evolution.pt. It is replaced atomically at the
start of a new run, every 10 simulated seconds and at the requested endpoint.
Ctrl+C leaves the last completed save available. Use --every 5 to save more
often or --checkpoint genome/other.pt for a separate experiment. Use the same
path with --resume. Set --seed on new runs
only. Checkpoints include the whole population, history, environment and random
generator states. They are specific to this flat-field runner and model version.

Omit --headless for the interactive viewer. Esc or closing the window saves at
the next decision boundary. Use --speed 4 for faster playback. The legacy
evolve.py entry point runs headless. On new runs you can also set --width,
--height, --rabbit-limit and --meals-per-birth. Resume preserves all omitted settings.
Change difficulty between stages using absolute totals, for example

```powershell
py main.py --evolve --headless --foxes 5 --seconds 600 --checkpoint genome/stages.pt
py main.py --evolve --headless --resume --foxes 20 --seconds 600 --checkpoint genome/stages.pt
```

Evolution defaults to temperature 0.1 and samples turns from softmax(logits / temperature). Older version 1 checkpoints with zero temperature adopt 0.1 on resume. This remains pure evolution. Higher temperatures increase randomness. Use --temperature 0 for deterministic argmax. New checkpoints preserve explicit overrides. The sampling state is saved separately from mutation randomness.

Resume also accepts --food (including pending respawns), --mutation-std
(for future natural births only) and --rabbit-limit (at least the founder count, living
count and 25). These changes persist in the same checkpoint. The lifespan
window spans stages. New foxes spawn outside immediate capture range.

Each snapshot contains only living rabbits' weights. A capture frees the model
immediately in memory. The previous snapshot stays intact until the next save.
Open genome/evolution.html in a browser to follow the graph in either mode.
The report refreshes every three real seconds. In both evolution modes all
time axes run from zero to the current simulation time. Samples are saved at
minute boundaries with a live endpoint for the unfinished minute.
The birth and rescue charts count natural births and individual rescue children per minute,
including minutes with zero events. Lines show 10-minute trailing means.
The current bar counts events so far in the partial minute. The trailing
mean only uses completed minutes. Checkpoints retain the full minute history
across resumes. Older saves that dropped early data show a gap.
The environment panels show the living population, fox count and configured carrot
supply (including pending respawns) at minute end, before any adjustment for the
next interval. Older runs show gaps where history is unavailable. Recent population
can be recovered using the recorded births, rescues and capture timestamps.

### Optional adaptive difficulty

Run `py main.py --evolve --adaptive --headless --minutes 60 --checkpoint genome/adaptive.pt`.
New adaptive runs start with 30 rabbits by default. Every 30 simulated seconds
use the mean of the last 30 one-second population samples, floored at 25 to
avoid treating a rescue as progress. With this population R the targets are
min(50, 6 + (R - 25) / 3) foxes and max(30, 3750 / R) carrots, rounded to
the nearest integer. Move at most two foxes and ten carrots per update.
Settings outside the target range on resume move gradually toward the target.
These are experimental settings. Use --resume --adaptive to enable the schedule
or --resume --no-adaptive to freeze the current values. The choice is saved.

The viewer shows the last 120 points. Each point averages the last 100 completed
lifespans in simulated seconds (fewer during warmup). Surviving rabbits do not
enter this metric until caught. A custom .pt path gets a matching .html report.

## Where future work belongs

| Work | File and location | What is there today |
|---|---|---|
| **Rabbit network architecture** | [rabbit_model.py](rabbit_model.py) → `build_model()` | A small encoder Transformer (`RabbitTransformer`): 1 block, 2 heads, width 32, fixed sinusoidal positional encoding, ~9,300 weights. Its size settings are constants at the top of the file. |
| **Learning process** | [training.py](training.py) → `Trainer` | This class contains preliminary training code. The main locations for future changes are `outcome()`, `end_interval()` and `_update()`. The existing inheritance code is in `add()`. |

The final architecture and learning procedure are open research decisions. [brain.py](brain.py) owns observation preparation and [world.py](world.py) connects the simulator to the trainer.

## Source files

### Simulation and behavior

| File | Contents |
|---|---|
| [main.py](main.py) | `Config` holds the experiment settings. `validate()` checks them, `parse_args()` reads command-line overrides, `create_run()` builds the world and `run()` manages execution. |
| [animals.py](animals.py) | `Animal`, `Rabbit` and `Fox` store position, heading, speed limits and individual state. `Target`, `RabbitInputs`, `FoxInputs` and `Action` define the observation and movement data. The file also contains a free-motion demo. |
| [simulation.py](simulation.py) | `nearest()` calculates relative bearings and distances. `Terrain` checks paths and reflects motion at water and map edges. `Simulation` manages the animals, food coordinates, sensing and continuous movement. It can also run on an unbounded plane without graphics. |
| [world.py](world.py) | `World` manages spawning, decision timing, movement, captures, meals, carrot replacement, births and run termination. `Life` stores each rabbit's ID, parent, generation, memory and counters. The trainer connections are in `_choose()`, `_outcome()` and `_end_interval()`. |
| [brain.py](brain.py) | `encode()` prepares observations. `Brain.observe()` maintains each rabbit's history. `decide()`, `forage()` and `chase()` provide the current random and rule-based behavior. |
| [rabbit_model.py](rabbit_model.py) | The rabbit network, `RabbitTransformer`, built by `build_model()`. Each history step is a token: Linear 13 → 32 embedding, + sinusoidal positional encoding, one encoder block (2-head self-attention with a padding mask, add & LayerNorm, per-token MNN 32 → 64 → 32, add & LayerNorm), then the newest step's output → Linear 32 → 8 turn scores. The output layer starts at zero, so all turns start equally likely. |
| [training.py](training.py) | Houses the current `Trainer` class, including model registration, action selection, experience storage, experimental updates, inheritance and weight storage. |
| [metrics.py](metrics.py) | `RunLog` records events, population counts, individual rabbit histories, timing and summaries. `compare()` collects results from multiple runs into one CSV file. |
| [splits.py](splits.py) | Train, validation and test runs: non-overlapping seed ranges (0–999, 1000–1049, 2000–2049) and carrot counts (train 30–70, test also 15 and 100). `train_runs(count, stream)` gives a fixed, repeatable list. |
| [batch_generator.py](batch_generator.py) | RL training loop over many runs with **one** network: `train()` plays the training runs with a reused `Trainer`, logs every batch (`batches.csv`, optionally `.npz` arrays) and run (`runs.csv`), validates a frozen copy with `evaluate()` and saves `model_last.pt` / `model_best.pt`. The library behind `train.py` and `run_test.py`. |
| [train.py](train.py) | **Training + validation from the command line.** `python train.py --adaptive --runs 400 --out runs/training/my_run`. Named worlds: `full` (512 × 256, 30 foxes, same size as evolution, default) and `easy` (128 × 64, no foxes, side experiment only). `--adaptive` trains with evolution's difficulty rule (`evolve.adapt`), carrying foxes, carrots and survivors over from run to run; validation stays on the fixed world. Also writes `training_info.json` (model, world) for `run_test.py`. `--start-from <training folder>` continues from that folder's `model_best.pt` (else `model_last.pt`), e.g. easy → full. `--death-reward -1` adds a penalty when a fox catches the rabbit (default 0: carrots only). `--threads` (default 2) caps PyTorch CPU threads so the computer stays usable; both scripts have it. `python train.py --help` lists all options. |
| [run_experiment.py](run_experiment.py) | **The whole RL experiment in one command.** For each seed: train without foxes (`easy`), continue that network with 30 foxes and a −1 penalty for being caught, then test it: in normal 120 s games and in long ones (`--long-seconds`, default 1800, 5 games per carrot count, saved as `summary_1800s.csv`). Stops by early stopping (`--patience`, default 5 validations without a new best), with at most `--budget` decisions (default 3M, no-fox stage included). Prints a table over all seeds and saves `summary.csv`. Skips finished steps when run again. |
| [run_comparison_test.py](run_comparison_test.py) | Plays the RL test games (short and long) with other rabbits: `python run_comparison_test.py genome/evolution_1.pt --name evolution_1` for an evolved Transformer population, `--forage` for the hand-coded rabbit. Frozen: no mutation, no rescue. Step by step: [evolution_results_guide.md](../docs/evolution_results_guide.md). |
| [plot_final_results.py](plot_final_results.py) | Final figures and tables in `results/final` for RL, evolution (when available) and the hand-coded rabbit. Also copies the test results to `results/final/data`, which Git keeps. Needs matplotlib. |
| [plot_penalty_comparison.py](plot_penalty_comparison.py) | Figures in `results/penalty`: penalty −1 against −3. Needs matplotlib. The −3 trainings: `python run_experiment.py --seeds 0 1 2 --penalty -3 --validation-seeds 10 --long-games 1 --out runs/experiments/fox_penalty_3`. |
| [run_remaining_seeds.py](run_remaining_seeds.py) | Runs only the missing seeds (1 and 2) of the final RL experiment, with the settings and folder of seed 0. |
| [run_test.py](run_test.py) | **Test a trained network.** `python run_test.py runs/training/my_run`. For long games add `--seconds 1800 --seeds-per-food 5 --workers 4`; these go to their own folder (`test_1800s`). Loads `model_best.pt` (or `--weights last`), runs it frozen on the test seeds (2000+) with 30/50/70 and 15/100 carrots in the same world as training, prints a table and saves `test/test_runs.csv`, `test/test_summary.csv` and `test/test_summary.json`. |
| [plot_results.py](plot_results.py) | Draws the report figures (training + validation + test, test by carrot count, all trainings) from saved CSV files into `results/rl_summary`. Needs matplotlib. |
| [placeholder_model.py](placeholder_model.py) | A minimal network (one linear layer on the newest observation, starting at zero = random turns). Fast, used by tests, and a simple no-history baseline for comparison with the Transformer. |

### Maps and graphics

| File | Contents |
|---|---|
| [maps.py](maps.py) | Terrain and decoration IDs, preset names and seeds, random island generation, map validation, loading, saving, resizing and one-cell beaches. Maps store terrain and decoration at `grid[y, x]`. |
| [map_draw.py](map_draw.py) | The terrain palette, tile drawing functions, pixel artwork and cached sprites for rabbits, foxes and carrots. `render_map()` builds a Pygame surface from a map matrix. |
| [viewer.py](viewer.py) | `View` draws the running simulation, population graph and animal inspector. `play()` handles the window, playback speed, pause, single-step, restart, zoom and pan. |
| [run_map.py](run_map.py) | A standalone map browser for opening presets, inspecting cells, generating islands, rebuilding beaches and saving maps independently of the animals. |

## Parameters by file

### main.py

The `Config` class at the top of [main.py](main.py) contains all 44 experiment settings. These are the defaults for a full simulation. A command-line override applies to the current run.

| Map and population | Default | Meaning |
|---|---|---|
| `map_source` | `"flat"` | `"flat"` is an all-land open field with no sea. Also accepts preset 1–8, `"random"` or a path to a CSV or NPY map. |
| `seed` | `42` | Seed for the run's random choices. Preset terrain has separate fixed seeds. |
| `width` | `512` | Columns in a preset, random or flat map. Imported maps keep their dimensions. |
| `height` | `256` | Rows in a preset, random or flat map. |
| `rabbits` | `100` | Initial rabbit count. |
| `foxes` | `30` | Initial fox count. `--evolve` starts with 10, or 8 with `--adaptive`. |
| `food` | `50` | Initial carrot count. |
| `rabbit_limit` | `200` | Maximum number of living rabbits. |

| Movement and interactions | Default | Meaning |
|---|---|---|
| `rabbit_speed` | `3.0` | Rabbit speed in cells per simulated second. It is constant: every rabbit policy chooses only the turn, and `World._choose()` sets the speed to this value and rounds the turn to the nearest of the 8 allowed turns in `animals.RABBIT_TURNS`. |
| `fox_speed` | `4.0` | Maximum speed for the random fox policy only. |
| `vision` | `25.0` | Rabbit vision radius in cells. Fox sensing has no distance limit. |
| `catch_radius` | `1` | Maximum capture distance in cells. |
| `eat_radius` | `1` | Maximum distance to eat a carrot, in cells. |
| `meals_per_birth` | `3` | Meals per rabbit required for each birth, subject to the population limit. |
| `respawn_seconds` | `1.5` | Simulated seconds before an eaten carrot is replaced. |
| `fox_sprint_range` | `10.0` | Foxes chase the nearest rabbit with a straight path over land. When none is visible, they wander at cruising speed with random turns of up to 25° per decision. Acceleration starts at this distance. Speed changes linearly between the three distance settings. |
| `fox_match_distance` | `5.0` | Distance where the fox matches rabbit maximum speed. |
| `fox_close_distance` | `1.0` | Distance where the fox reaches full sprint speed, subject to the limit that prevents overshooting prey. |
| `fox_sprint_multiplier` | `1.5` | Full sprint speed as a multiple of rabbit maximum speed. |
| `fox_cruise_fraction` | `0.8` | Fraction of rabbit maximum speed used for distant prey. |
| `flee_range` | `7.0` | Fox distance in cells that triggers escape in the `forage` policy. |

| Timing and display | Default | Meaning |
|---|---|---|
| `graphics` | `True` | Open the interactive viewer. Set to `False` for a headless run. |
| `seconds` | `120.0` | Maximum simulated duration. The run also ends if all rabbits die. 120 s ends before the `forage` baseline fills `rabbit_limit` (about 165 s); revisit once trained rabbits exist. |
| `physics_hz` | `60` | Movement ticks per simulated second. |
| `decision_hz` | `5` | Decisions per simulated second. Cannot exceed `physics_hz`. |
| `fps` | `60` | Target display frames per real second. |
| `speed` | `1.0` | Viewer playback multiplier. |
| `tile_size` | `5` | Requested cell size in pixels before display scaling. |
| `show_grid` | `True` | Show grid lines at startup. |
| `start_paused` | `False` | Open the viewer in a paused state when enabled. |

| Controller and training settings currently in the code | Default | Meaning |
|---|---|---|
| `rabbit_brain` | `"random"` | Rabbit controller. Options are `random`, `forage` and `neural`. The neural option requires a model. |
| `fox_brain` | `"chase"` | Options are `chase` and `random`. Chasing foxes within 2 cells of each other vary their approach angles using the simulation seed. They aim directly at prey within 1 cell or when a detour would cross water. |
| `learning` | `"none"` | The `evolution`, `neat`, `rl` and `hybrid` options require a neural controller. Use `--neat` for continuous asexual NEAT. |
| `history` | `16` | Maximum observations retained per rabbit. |
| `food_reward` | `1.0` | Reward assigned for eating a carrot. |
| `birth_reward` | `0.0` | Additional reward assigned to the parent at birth. Off by default: births already follow from meals. |
| `death_reward` | `0.0` | Reward assigned when a fox catches a rabbit. Off by default: being caught already ends all future meals. |
| `learning_rate` | `0.001` | Optimizer step-size setting. |
| `mutation_std` | `0.01` | Noise for founders and natural births. Rescue births use their own schedule. |
| `discount` | `0.99` | Discount factor for later rewards. |
| `rollout_steps` | `32` | Decision intervals in the current update window. |
| `load_weights` | `None` | Optional path to saved model weights. |
| `save_weights` | `True` | Save model weights when a model is present and results are enabled. |

| Output | Default | Meaning |
|---|---|---|
| `save_results` | `True` | Create a separate output directory for each run. |
| `record_transitions` | `False` | Write one detailed record per rabbit decision when saving is enabled. |
| `output_dir` | `"runs"` | Parent directory for run results, relative to the working directory unless absolute. |

### Settings outside main.py

| File | Local settings |
|---|---|
| [maps.py](maps.py) | `LAND_SMOOTHNESS = 1.0` controls the scale of terrain variation. `MIN_LAKE_FRACTION = 0.002` sets the area threshold for filling small enclosed lakes on enlarged random maps. |
| [run_map.py](run_map.py) | The standalone browser uses `GRID_COLS = 256`, `GRID_ROWS = 128`, `TILE_SIZE = 5`, `SHOW_GRID = True`, `START_MAP = 1` and `FPS = 30`. |
| [animals.py](animals.py) | Standalone animal defaults are `RABBIT_MAX_SPEED = 3.0`, `FOX_MAX_SPEED = 4.0` and `RABBIT_VISION_RANGE = 25.0`. The motion demo uses `DECISION_INTERVAL = 1.0`, `STEPS_PER_DECISION = 60` and `DEMO_SEED = 42`. |
| [brain.py](brain.py) | `FEATURE_COUNT = 13`. The last feature is progress to the next birth: meals in the current reproduction cycle divided by `meals_per_birth` (0, 1/3, 2/3, then back to 0 by default). `RabbitInputs.carrots_eaten` itself stays an integer count. |
| [map_draw.py](map_draw.py) | `S = 10` is the internal pixel-art tile size. `COLORS`, `_PALETTE` and `_ART` hold the visual assets. |

## Map files

The eight original maps are stored as 64 × 32 NumPy grids. [maps.py](maps.py) resizes the chosen grid for the experiment and rebuilds the beach. The preset seed is used to recreate an original grid if its file is missing.

| Preset file | Name | Seed |
|---|---|---|
| [maps/map_01.npy](maps/map_01.npy) | Clover Bay | 0 |
| [maps/map_02.npy](maps/map_02.npy) | Willow Bend | 24 |
| [maps/map_03.npy](maps/map_03.npy) | Otter Lake | 2 |
| [maps/map_04.npy](maps/map_04.npy) | Twin Capes | 23 |
| [maps/map_05.npy](maps/map_05.npy) | Fern Island | 17 |
| [maps/map_06.npy](maps/map_06.npy) | Moss Valley | 14 |
| [maps/map_07.npy](maps/map_07.npy) | Pebble Inlet | 26 |
| [maps/map_08.npy](maps/map_08.npy) | Pine Lakes | 31 |

## Tests and project files

| File | Contents |
|---|---|
| [tests/test_maps.py](tests/test_maps.py) | Map validation, preset reproducibility, terrain generation, file formats and rendering. |
| [tests/test_motion.py](tests/test_motion.py) | Independent animal state, turning, speed limits, continuous motion and random actions. |
| [tests/test_simulation.py](tests/test_simulation.py) | Relative angles, visibility, target selection, simultaneous decisions and shoreline collisions. |
| [tests/test_world.py](tests/test_world.py) | Scheduling, population changes, food replacement, capture priority, rewards and run records. |
| [tests/test_viewer.py](tests/test_viewer.py) | Animal selection, zoom, stepping, viewer events and the standalone map browser. |
| [tests/test_training.py](tests/test_training.py) | Checks for the existing trainer using a test fixture with eight constant outputs. The fixture contains no network layers. |
| [tests/test_rabbit_model.py](tests/test_rabbit_model.py) | The Transformer: output shape and size, equal start scores, padding has no effect, step order matters, same scores with and without gradients, fixed positional encoding, and one training run. |
| [tests/test_batch_generator.py](tests/test_batch_generator.py) | Splits, the batch generator, trainer reuse across runs, saved batches and returns. |
| [tests/test_scripts.py](tests/test_scripts.py) | `train.py` then `run_test.py` end to end on a tiny world; testing on a different world is flagged; `--start-from` loads the earlier weights; validation/testing score the given model, not the starting weights. |
| [tests/test_comparison.py](tests/test_comparison.py) | `run_comparison_test.py`: evolved networks stay frozen and are inherited exactly, a checkpoint gives complete results, NEAT checkpoints are refused. |
| [tests/test_experiment.py](tests/test_experiment.py) | `run_experiment.py` end to end on tiny worlds: the penalty training continues from the no-fox network and shares its budget; the long test has its own folder. |
| [requirements.txt](requirements.txt) | NumPy and pygame-ce dependencies. PyTorch is an optional dependency for the neural controller and trainer tests. |
| [.gitignore](.gitignore) | Exclusions for generated runs, saved maps, weights, local environments and caches. |
| `README.md` | This guide to project files, configuration and future implementation locations. |

## Files generated during a run

[metrics.py](metrics.py) manages the run directory. The default path is `runs/<timestamp>_<rabbit_brain>_<learning>/`.

| File | Contents |
|---|---|
| `config.json` | Effective settings for that run, including command-line overrides. |
| `map.npy` | Exact terrain and decoration matrix used for the run. |
| `population.csv` | Population and carrot counts with cumulative births, captures and meals. |
| `events.csv` | Individual captures, meals and births with times, IDs and coordinates. |
| `rabbits.csv` | One record per rabbit with parent, generation, lifetime, meals, offspring and total reward. |
| `summary.json` | End reason, population totals, offspring metrics, decision counts and measured compute times. `direct_offspring_per_founder` counts only births by the starting rabbits (no grandchildren) and is the main comparison metric. `life_expectancy` is the time lived by all rabbits divided by the number caught, so rabbits still alive at the end count too (empty if nobody was caught). |
| `decisions.jsonl` | Optional decision records with observations, encoded features, actions, rewards and end flags. |
| `weights.pt` | Optional model weights written by [training.py](training.py). |

The comparison utility writes `comparison_<timestamp>.csv` in the parent output directory. The standalone map browser stores user-saved grids separately in `saved_maps/`.
