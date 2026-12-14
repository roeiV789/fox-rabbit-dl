"""Map data only. Coordinates are grid[row, column] or grid[y, x]."""

from pathlib import Path

import numpy as np

# ============= RANDOM MAP SETTINGS =============
# 0.0 = original dense coastlines, 0.5 = more bays, 1.0 = broad land, 1.5 = smoother.
LAND_SMOOTHNESS = 1.0
# Fill small enclosed lakes below this fraction of the map. 0.002 means 0.2%.
MIN_LAKE_FRACTION = 0.002
# ===============================================

# A tile stores [terrain, decoration]. Animals will have their own state.
TERRAIN, DECORATION = 0, 1
SEA, SAND, GRASS = 0, 1, 2
EMPTY, BUSH, FLOWERS, STONE = 0, 1, 2, 3

MAP_DIR = Path(__file__).resolve().parent / "maps"
PRESETS = (
    ("Clover Bay", 0),
    ("Willow Bend", 24),
    ("Otter Lake", 2),
    ("Twin Capes", 23),
    ("Fern Island", 17),
    ("Moss Valley", 14),
    ("Pebble Inlet", 26),
    ("Pine Lakes", 31),
)


def as_map(matrix):
    """Accept terrain IDs alone or full tiles. Never truncate invalid IDs."""
    grid = np.asarray(matrix)
    if grid.ndim == 2:
        grid = np.stack((grid, np.zeros_like(grid)), axis=-1)
    if grid.ndim != 3 or grid.shape[2] != 2 or grid.size == 0:
        raise ValueError("Expected a nonempty (height, width) or (height, width, 2) map")
    if grid.dtype.kind not in "iuf":
        raise ValueError("Tile IDs must be integers")
    if not np.isin(grid[:, :, TERRAIN], (SEA, SAND, GRASS)).all():
        raise ValueError("Unknown terrain ID")
    if not np.isin(grid[:, :, DECORATION], (EMPTY, BUSH, FLOWERS, STONE)).all():
        raise ValueError("Unknown decoration ID")
    return grid.astype(np.uint8, copy=False)


def _smooth(values, passes):
    """Average neighboring heights so nearby cells form patches of land and sea."""
    for _ in range(passes):
        p = np.pad(values, 1, mode="edge")
        values = (4 * values + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 8
    return (values - values.mean()) / (values.std() + 1e-9)


def _regions(mask):
    """Yield groups of cells connected through a shared edge."""
    remaining = mask.copy()
    rows, cols = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if not remaining[y, x]:
            continue
        remaining[y, x] = False
        cells = [(int(y), int(x))]
        # Appending new neighbors makes the list act as a flood-fill queue.
        for row, col in cells:
            for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                if 0 <= r < rows and 0 <= c < cols and remaining[r, c]:
                    remaining[r, c] = False
                    cells.append((r, c))
        yield cells


def _largest_island(land):
    largest = max(_regions(land), key=len, default=[])
    mask = np.zeros_like(land)
    if largest:
        mask[tuple(zip(*largest))] = True
    return mask


def _fill_small_lakes(land):
    """Fill small enclosed pools. The outer sea is connected to the top-left cell."""
    minimum = land.size * MIN_LAKE_FRACTION
    if minimum <= 1:
        return
    for water in _regions(~land):
        if len(water) < minimum and (0, 0) not in water:
            land[tuple(zip(*water))] = True


def _interpolate_heights(values, width, height):
    """Bilinear interpolation of continuous heights before choosing sea level."""
    rows, cols = values.shape
    x = np.linspace(0, cols - 1, width)
    y = np.linspace(0, rows - 1, height)
    source_x, source_y = np.arange(cols), np.arange(rows)
    across = np.array([np.interp(x, source_x, row) for row in values])
    return np.array([np.interp(y, source_y, col) for col in across.T]).T


def generate_map(seed=None, *, width=64, height=32):
    """Return a new uint8 map. The same integer seed reproduces the same map."""
    if min(width, height) < 8:
        raise ValueError("Generated maps must be at least 8 by 8")
    rng = np.random.default_rng(seed)
    shape = (height, width)
    y, x = np.indices(shape)
    edge = np.minimum.reduce([x, width - 1 - x, y, height - 1 - y])

    # Keep the original 64 x 32 preset generator reproducible. On larger maps
    # sample a coarse elevation field, then interpolate it to the actual grid.
    if not np.isfinite(LAND_SMOOTHNESS) or LAND_SMOOTHNESS < 0:
        raise ValueError("LAND_SMOOTHNESS must be finite and nonnegative")
    if not 0 <= MIN_LAKE_FRACTION <= 1:
        raise ValueError("MIN_LAKE_FRACTION must be between 0 and 1")
    enlargement = max(1.0, min(width / 64, height / 32))
    scale = 1.0 + (enlargement - 1.0) * LAND_SMOOTHNESS
    scale = min(scale, min(width, height) / 8)
    coarse_shape = (round(height / scale), round(width / scale))
    hills = _smooth(rng.normal(size=coarse_shape), 55)
    detail = _smooth(rng.normal(size=coarse_shape), 5)
    if scale > 1:
        elevation = _interpolate_heights(hills + 0.18 * detail, width, height)
    else:
        elevation = hills + 0.32 * detail
    elevation -= 0.48 * np.maximum(0, 6 - edge / scale)

    # Lower the sea level until one connected island takes at least 45% of the grid.
    for q in (0.4, 0.32, 0.24, 0.12, 0):
        land = _largest_island((elevation >= np.quantile(elevation, q)) & (edge > 0))
        if land.mean() >= 0.45:
            break

    if scale > 1:
        _fill_small_lakes(land)

    # Classify the beach only on the final grid, keeping it one tile wide.
    inland = land.copy()
    for axis in (0, 1):
        inland &= np.roll(land, 1, axis) & np.roll(land, -1, axis)
    terrain = np.full(shape, SEA, dtype=np.uint8)
    terrain[land] = SAND
    terrain[inland] = GRASS

    decoration = np.zeros(shape, dtype=np.uint8)
    draw = rng.random(shape)
    decoration[inland & (draw < 0.04)] = BUSH
    decoration[inland & (draw >= 0.04) & (draw < 0.085)] = FLOWERS
    decoration[inland & (draw >= 0.085) & (draw < 0.10)] = STONE
    return np.stack([terrain, decoration], axis=-1)


def load_map(source):
    """Load a preset number (1 to 8), a .npy file, or a terrain-only CSV."""
    if isinstance(source, int):
        if not 1 <= source <= len(PRESETS):
            raise ValueError("Preset number must be between 1 and 8")
        source = MAP_DIR / f"map_{source:02}.npy"
    path = Path(source)
    if path.suffix.lower() == ".csv":
        return as_map(np.loadtxt(path, delimiter=",", ndmin=2))
    if path.suffix.lower() != ".npy":
        raise ValueError("Use a .csv or .npy map file")
    return as_map(np.load(path, allow_pickle=False))


def save_map(matrix, path):
    """Write a complete map (both layers), refusing to overwrite an existing file."""
    grid = as_map(matrix)
    path = Path(path).with_suffix(".npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.save(f, grid, allow_pickle=False)
    return path


def rebuild_beach(grid):
    """Rebuild one layer of sand on the final grid. Change only the terrain layer."""
    terrain = grid[:, :, TERRAIN]
    sea = terrain == SEA

    # Test the four shared edges without wrapping at the map boundaries.
    touches_sea = np.zeros_like(sea)
    touches_sea[1:, :] |= sea[:-1, :]  # North
    touches_sea[:-1, :] |= sea[1:, :]  # South
    touches_sea[:, 1:] |= sea[:, :-1]  # West
    touches_sea[:, :-1] |= sea[:, 1:]  # East

    terrain[~sea] = GRASS
    terrain[~sea & touches_sea] = SAND


def resize_preset(grid, width=256, height=128):
    """Preserve the coastline and place each original object once."""
    rows, cols = grid.shape[:2]
    if (rows, cols) == (height, width):
        result = grid.copy()
        rebuild_beach(result)
        return result

    # Resize the land and water, then classify sand at the new resolution.
    y = (2 * np.arange(height) + 1) * rows // (2 * height)
    x = (2 * np.arange(width) + 1) * cols // (2 * width)
    result = grid[y[:, None], x]
    result[:, :, DECORATION] = EMPTY
    rebuild_beach(result)

    # Transfer each bush, flower or stone once, at the center of its source cell.
    sy, sx = np.nonzero(grid[:, :, DECORATION])
    dy = (2 * sy + 1) * height // (2 * rows)
    dx = (2 * sx + 1) * width // (2 * cols)
    keep = result[dy, dx, TERRAIN] == grid[sy, sx, TERRAIN]
    result[dy[keep], dx[keep], DECORATION] = grid[sy[keep], sx[keep], DECORATION]
    return result


def world_map(source, width, height, seed):
    """Return the same grid for simulation and display, without importing Pygame."""
    if source == "random":
        return generate_map(seed=seed, width=width, height=height), "New island"
    if source == "flat":
        return as_map(np.full((height, width), GRASS)), "Open field"
    if isinstance(source, int):
        if not 1 <= source <= len(PRESETS):
            raise ValueError("Map number must be 1 to 8")
        title, preset_seed = PRESETS[source - 1]
        try:
            grid = load_map(source)
        except FileNotFoundError:
            grid = generate_map(seed=preset_seed)
        return resize_preset(grid, width, height), title
    return load_map(source), Path(source).stem
