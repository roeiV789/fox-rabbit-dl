"""Run py run_map.py, py run_map.py 3, or py run_map.py path/to/map.npy."""

# =================== MAP SETTINGS — edit here ===================
TILE_SIZE = 5  # Side length of a square in pixels
GRID_COLS = 256  # Number of squares across the map (X)
GRID_ROWS = 128  # Number of squares down the map (Y)
SHOW_GRID = True  # Press G to toggle the grid while running
START_MAP = 1  # Initial map number, from 1 to 8
FPS = 30  # Viewer refresh rate
# ==============================================================

import argparse
import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from secrets import randbelow

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame as pg

from map_draw import COLORS, render_map
from maps import (
    MAP_DIR,
    PRESETS,
    TERRAIN,
    generate_map,
    load_map,
    rebuild_beach,
    save_map,
    world_map,
)

# Derived sizes. The map and the controls have separate space.
for name, value, minimum in (
    ("TILE_SIZE", TILE_SIZE, 1),
    ("GRID_COLS", GRID_COLS, 8),
    ("GRID_ROWS", GRID_ROWS, 8),
    ("FPS", FPS, 1),
):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
if type(START_MAP) is not int or not 1 <= START_MAP <= len(PRESETS):
    raise ValueError(f"START_MAP must be between 1 and {len(PRESETS)}")

MAP_WIDTH = GRID_COLS * TILE_SIZE
MAP_HEIGHT = GRID_ROWS * TILE_SIZE
WIDTH = max(880, MAP_WIDTH)  # Minimum width for the buttons, never stretches the tiles
FIELD = pg.Rect((WIDTH - MAP_WIDTH) // 2, 76, MAP_WIDTH, MAP_HEIGHT)
SIZE = (WIDTH, FIELD.bottom + 100)
PAPER, INK, GREEN, MUTED = "#fffcf4", "#213d33", "#166245", "#587268"
BUTTONS = {
    "Grid": pg.Rect(WIDTH - 447, 16, 103, 44),
    "Save": pg.Rect(WIDTH - 332, 16, 110, 44),
    "New map": pg.Rect(WIDTH - 210, 16, 181, 44),
}
TAB_STEP = (WIDTH - 248) // len(PRESETS)
TAB_WIDTH = min(118, TAB_STEP - 11)
TABS = [
    pg.Rect(225 + (TAB_STEP - TAB_WIDTH) // 2 + i * TAB_STEP, FIELD.bottom + 21, TAB_WIDTH, 59)
    for i in range(len(PRESETS))
]
TERRAIN_NAMES = ("Sea", "Sand", "Grass")
ITEM_NAMES = ("Empty", "Bush", "Flowers", "Stone")


@lru_cache(maxsize=20)
def font(size, bold):
    path = pg.font.match_font("inter,segoeui,helveticaneue,arial,dejavusans", bold=bold)
    return pg.font.Font(path, size)


def label(canvas, value, x, y, size=16, color=INK, bold=False, center=False):
    face = font(size, bold)
    image = face.render(value, True, color)
    canvas.blit(image, image.get_rect(midleft=(x - image.get_width() // 2 if center else x, y)))


def box(canvas, rect, color, radius=9, width=0):
    pg.draw.rect(canvas, color, rect, width, border_radius=radius)


def thumbnail(grid):
    terrain = grid[:, :, TERRAIN]
    palette = np.array([pg.Color(c)[:3] for c in COLORS.values()], dtype=np.uint8)
    pixels = palette[terrain].transpose(1, 0, 2)
    image = pg.surfarray.make_surface(pixels.copy())
    fit = image.get_rect().fit(TABS[0])
    image = pg.transform.scale(image, (max(1, fit.w), max(1, fit.h)))
    box(image, image.get_rect().inflate(6, 6), PAPER, 11, 4)
    return image


def header(c, grid_on, cursor, shape, tile_pixels):
    # Small tiled coastline icon.
    box(c, (26, 16, 44, 44), GREEN, 12)
    for y, row in enumerate(((2, 2, 1), (2, 1, 0), (1, 0, 0))):
        for x, k in enumerate(row):
            box(c, (34 + x * 10, 24 + y * 10, 9, 9), COLORS[k], 2)
    start = 105
    if WIDTH >= 1100:
        label(c, "Meadow Lab", 84, 38, 25, bold=True)
        c.fill("#d9e1d5", (267, 20, 1, 36))
        start = 299
    if WIDTH >= 1230:
        rows, cols = shape
        label(c, f"{cols} × {rows}", WIDTH - 528, 28, 16, INK, True, True)
        label(c, f"{round(tile_pixels, 2):g} px / tile", WIDTH - 528, 48, 13, MUTED, center=True)
    step = min(125, (BUTTONS["Grid"].left - start) // 3)
    for i, name in enumerate(TERRAIN_NAMES):
        x = start + i * step
        box(c, (x, 29, 19, 19), COLORS[i], 5)
        label(c, f"{i}   {name}", x + 29, 38, 16, bold=True)
    for key, rect in BUTTONS.items():
        bg = GREEN if key == "New map" else "#e0efdf" if grid_on and key == "Grid" else "#eef1e9"
        box(c, rect, bg, 11)
        if rect.collidepoint(cursor):
            box(c, rect.inflate(4, 4), GREEN, 12, 2)
        color = PAPER if key == "New map" else INK
        x, y = rect.left + (34 if key == "New map" else 25), rect.centery
        if key == "Grid":
            for dx in (-9, 1):
                for dy in (-9, 1):
                    box(c, (x + dx, y + dy, 8, 8), color, 2, 2)
        elif key == "Save":
            pg.draw.lines(
                c, color, False, [(x - 8, y + 5), (x - 8, y + 9), (x + 8, y + 9), (x + 8, y + 5)], 2
            )
            pg.draw.line(c, color, (x, y - 9), (x, y + 3), 2)
            pg.draw.lines(c, color, False, [(x - 5, y - 2), (x, y + 3), (x + 5, y - 2)], 2)
        else:
            box(c, (x - 10, y - 10, 21, 21), color, 5, 2)
            for dx, dy in ((-5, -5), (5, -5), (0, 0), (-5, 5), (5, 5)):
                pg.draw.circle(c, color, (x + dx, y + dy), 2)
        label(c, key, x + 20, y, 17, color, True)


def load_presets():
    return [world_map(i, GRID_COLS, GRID_ROWS, seed=0)[0] for i in range(1, len(PRESETS) + 1)]


class MapViewer:
    def __init__(self, source=START_MAP):
        self.canvas = pg.Surface(SIZE)
        self.grid_on = SHOW_GRID
        self.status = ""
        self.presets = load_presets()
        self.minis = [thumbnail(grid) for grid in self.presets]
        self.open(source)

    def open(self, source):
        if isinstance(source, int):
            if not 1 <= source <= len(PRESETS):
                raise ValueError("Choose map 1–8.")
            name, seed = PRESETS[source - 1]
            self.set_map(
                self.presets[source - 1], name, f"MAP  {source:02}   /   SEED  {seed}", source
            )
        else:
            self.set_map(load_map(source), "Imported map", Path(source).name[:20])

    def new(self, seed=None):
        seed = randbelow(1_000_000) if seed is None else seed
        grid = generate_map(seed=seed, width=GRID_COLS, height=GRID_ROWS)
        self.set_map(grid, "New island", f"SEED  {seed}")

    def set_map(self, grid, title, subtitle, number=None):
        self.grid, self.title, self.subtitle, self.number = grid, title, subtitle, number
        self.status = ""
        self.refresh()

    def refresh(self):
        # Cache the drawn map. A redraw is needed only for a new map or grid change.
        rows, cols = self.grid.shape[:2]
        # Presets and new maps use TILE_SIZE exactly. Keep an imported matrix
        # intact and shrink only its preview if it exceeds the map area.
        tile = max(1, min(TILE_SIZE, FIELD.width // cols, FIELD.height // rows))
        self.image = render_map(self.grid, tile_size=tile, show_grid=self.grid_on)
        self.bounds = self.image.get_rect(center=FIELD.center)
        if not FIELD.contains(self.bounds):
            self.bounds = self.bounds.fit(FIELD)
            self.bounds.size = (max(1, self.bounds.w), max(1, self.bounds.h))
            self.image = pg.transform.scale(self.image, self.bounds.size)
        self.tile_pixels = self.bounds.w / cols

    def command(self, action):
        if action == "Grid":
            self.grid_on = not self.grid_on
            self.refresh()
        elif action == "New map":
            self.new()
        elif action == "Beach":
            # Imported files are kept as supplied until the user asks for repair.
            self.grid = self.grid.copy()
            rebuild_beach(self.grid)
            self.refresh()
            self.notify("Beach updated. Press S to save a copy.")
        elif action == "Save":
            name = datetime.now().strftime("map_%Y%m%d_%H%M%S_%f.npy")
            path = save_map(self.grid, MAP_DIR.parent / "saved_maps" / name)
            self.notify(f"Saved  •  saved_maps/{path.name}")

    def notify(self, message):
        self.status, self.until = message, pg.time.get_ticks() + 3600

    def click(self, point):
        for action, rect in BUTTONS.items():
            if rect.collidepoint(point):
                self.command(action)
        for number, rect in enumerate(TABS, 1):
            if rect.collidepoint(point):
                self.open(number)

    def inspect(self, cursor):
        """Show which data produced the hovered tile."""
        area = self.bounds
        rows, cols = self.grid.shape[:2]
        col = int((cursor[0] - area.x) * cols / area.w)
        row = int((cursor[1] - area.y) * rows / area.h)
        kind, item = self.grid[row, col]
        rect = pg.Rect(
            area.x + col * area.w / cols,
            area.y + row * area.h / rows,
            max(1, area.w / cols),
            max(1, area.h / rows),
        )
        box(self.canvas, rect, INK, 2, 2)
        x = max(8, min(rect.centerx - 121, WIDTH - 250))
        y = rect.top - 65 if rect.top > FIELD.top + 68 else rect.bottom + 8
        y = max(FIELD.top, min(y, FIELD.bottom - 65))
        box(self.canvas, (x, y, 242, 57), INK, 10)
        label(
            self.canvas,
            f"grid[{row}, {col}] = [{kind}, {item}]",
            x + 121,
            y + 17,
            16,
            PAPER,
            True,
            True,
        )
        label(
            self.canvas,
            f"{TERRAIN_NAMES[kind]}   /   {ITEM_NAMES[item]}",
            x + 121,
            y + 39,
            14,
            "#c6e4ce",
            center=True,
        )

    def draw(self, cursor=(-1, -1)):
        c = self.canvas
        c.fill(PAPER)
        header(c, self.grid_on, cursor, self.grid.shape[:2], self.tile_pixels)
        c.fill("#e8eee5", FIELD)
        c.blit(self.image, self.bounds)
        label(c, self.subtitle, 28, FIELD.bottom + 36, 13, MUTED, True)
        label(c, self.title, 27, FIELD.bottom + 61, 21, bold=True)
        for i, (rect, image) in enumerate(zip(TABS, self.minis), 1):
            c.blit(image, image.get_rect(center=rect.center))
            if i == self.number or rect.collidepoint(cursor):
                box(c, rect.inflate(9, 9), GREEN, 11, 3 if i == self.number else 1)
            box(c, (rect.x + 4, rect.y + 4, 19, 20), INK, 6)
            label(c, str(i), rect.x + 14, rect.y + 14, 13, PAPER, True, True)
        if self.bounds.collidepoint(cursor):
            self.inspect(cursor)
        if self.status and pg.time.get_ticks() < self.until:
            box(c, (WIDTH // 2 - 304, FIELD.bottom - 62, 608, 46), INK, 12)
            label(c, self.status[:66], WIDTH // 2, FIELD.bottom - 39, 15, PAPER, True, True)
        return c


def run(source):
    pg.display.init()
    pg.font.init()
    pg.display.set_caption("Meadow Lab   /   Map viewer")
    desktop = pg.display.get_desktop_sizes()[0]
    scale = min(1, desktop[0] * 0.96 / SIZE[0], desktop[1] * 0.88 / SIZE[1])
    screen = pg.display.set_mode(tuple(round(d * scale) for d in SIZE), pg.RESIZABLE)
    viewer = MapViewer(source)
    clock = pg.time.Clock()
    shortcuts = {pg.K_g: "Grid", pg.K_n: "New map", pg.K_s: "Save", pg.K_b: "Beach"}
    while True:
        clock.tick(FPS)
        bounds = pg.Rect((0, 0), SIZE).fit(screen.get_rect())

        def logical(point, bounds=bounds):
            return (
                (point[0] - bounds.x) * SIZE[0] // max(1, bounds.w),
                (point[1] - bounds.y) * SIZE[1] // max(1, bounds.h),
            )

        for event in pg.event.get():
            try:
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    return
                if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                    viewer.click(logical(event.pos))
                if event.type == pg.DROPFILE:
                    viewer.open(event.file)
                if event.type == pg.KEYDOWN:
                    if event.key in shortcuts:
                        viewer.command(shortcuts[event.key])
                    elif pg.K_1 <= event.key <= pg.K_8:
                        viewer.open(event.key - pg.K_0)
            except (OSError, ValueError, EOFError) as exc:
                viewer.notify(str(exc))
        frame = viewer.draw(logical(pg.mouse.get_pos()))
        screen.fill(INK)
        if bounds.size != SIZE:
            frame = pg.transform.smoothscale(frame, bounds.size)
        screen.blit(frame, bounds)
        pg.display.flip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open a map by number or load a local matrix.")
    parser.add_argument(
        "source", nargs="?", default=str(START_MAP), help="1-8 or a .npy / .csv path"
    )
    source = parser.parse_args().source
    try:
        run(int(source) if source.isdigit() else source)
    except (OSError, ValueError, EOFError) as exc:
        parser.error(str(exc))
    finally:
        pg.quit()
