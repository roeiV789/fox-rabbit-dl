# Meadow Lab

Meadow Lab simulates rabbits, foxes and food on a grid of land and water. Animals move continuously between cells. [main.py](main.py) is the entry point for both interactive and headless runs.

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
| [train.py](train.py) | **Training + validation from the command line.** `python train.py --world easy --runs 40 --out runs/training/my_run`. Named worlds: `easy` (128 × 64, no foxes, default) and `full` (512 × 256, 30 foxes). Also writes `training_info.json` (model, world) for `run_test.py`. `--threads` (default 2) caps PyTorch CPU threads so the computer stays usable; both scripts have it. `python train.py --help` lists all options. |
| [run_test.py](run_test.py) | **Test a trained network.** `python run_test.py runs/training/my_run`. Loads `model_best.pt` (or `--weights last`), runs it frozen on the test seeds (2000+) with 30/50/70 and 15/100 carrots in the same world as training, prints a table and saves `test/test_runs.csv`, `test/test_summary.csv` and `test/test_summary.json`. |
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
| `width` | `256` | Columns in a preset, random or flat map. Imported maps keep their dimensions. |
| `height` | `128` | Rows in a preset, random or flat map. |
| `rabbits` | `100` | Initial rabbit count. |
| `foxes` | `10` | Initial fox count. |
| `food` | `50` | Initial carrot count. |
| `rabbit_limit` | `400` | Maximum number of living rabbits. |

| Movement and interactions | Default | Meaning |
|---|---|---|
| `rabbit_speed` | `3.0` | Rabbit speed in cells per simulated second. It is constant: every rabbit policy chooses only the turn, and `World._choose()` sets the speed to this value and rounds the turn to the nearest of the 8 allowed turns in `animals.RABBIT_TURNS`. |
| `fox_speed` | `4.0` | Maximum speed for the random fox policy only. |
| `vision` | `25.0` | Rabbit vision radius in cells. Fox sensing has no distance limit. |
| `catch_radius` | `0.5` | Maximum capture distance in cells. |
| `eat_radius` | `0.8` | Maximum distance to eat a carrot, in cells. |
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
| `learning` | `"none"` | Current mode selector. The experimental `evolution`, `rl` and `hybrid` options require a neural controller. |
| `history` | `16` | Maximum observations retained per rabbit. |
| `food_reward` | `1.0` | Reward assigned for eating a carrot. |
| `birth_reward` | `0.0` | Additional reward assigned to the parent at birth. Off by default: births already follow from meals. |
| `death_reward` | `0.0` | Reward assigned when a fox catches a rabbit. Off by default: being caught already ends all future meals. |
| `learning_rate` | `0.001` | Optimizer step-size setting. |
| `mutation_std` | `0.01` | Standard deviation of weight perturbations. |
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
| [tests/test_scripts.py](tests/test_scripts.py) | `train.py` then `run_test.py` end to end on a tiny world; testing on a different world is flagged. |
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
| `summary.json` | End reason, population totals, offspring metrics, decision counts and measured compute times. `direct_offspring_per_founder` counts only births by the starting rabbits (no grandchildren) and is the main comparison metric. |
| `decisions.jsonl` | Optional decision records with observations, encoded features, actions, rewards and end flags. |
| `weights.pt` | Optional model weights written by [training.py](training.py). |

The comparison utility writes `comparison_<timestamp>.csv` in the parent output directory. The standalone map browser stores user-saved grids separately in `saved_maps/`.
