"""Translate map data into a Pygame surface. No window or game loop is needed."""

import numpy as np
import pygame as pg

from maps import BUSH, FLOWERS, GRASS, SAND, SEA, STONE, TERRAIN, as_map

# Draw at a fixed pixel-art resolution, then scale once to the desired tile size.
S = 10
COLORS = {SEA: "#469dcb", SAND: "#ffda92", GRASS: "#acda75"}


def _water(image, terrain):
    image.fill(COLORS[SEA])
    # Paint shallows behind the shore. The entire land layer is drawn on top.
    shore = list(zip(*np.where(terrain == SAND)))
    for size, color in (
        (17, "#4da9d2"),
        (11, "#55b7d9"),
        (6, "#6ccddd"),
        (3, "#94e2df"),
        (1, "#d6f6e8"),
    ):
        for row, col in shore:
            rect = (int(col) * S - size, int(row) * S - size, S + 2 * size, S + 2 * size)
            pg.draw.rect(image, color, rect, border_radius=size)


def _land_tile(image, x, y, kind, pattern, edges):
    """A slightly darker edge and scattered marks add texture to each tile."""
    north, west, south, east = edges
    if kind == GRASS:
        palette = ("#acd973", "#b0db76", "#b4df78", "#aedb73")
        light, dark = "#c7e987", "#93cc63"
        border, accent = "#7cb85c", "#c6e77b"
    else:
        palette = ("#ffdb94", "#ffde99", "#ffdc91", "#ffdc96")
        light, dark = "#ffe7b3", "#eebe72"
        border, accent = "#e9b86c", "#fff0be"
    image.fill(palette[pattern % 4], (x, y, S, S))
    if north:
        image.fill(accent, (x, y, S, 1))
    if south:
        image.fill(border, (x, y + S - 1, S, 1))
    if west:
        image.fill(accent, (x, y, 1, S))
    if east:
        image.fill(border, (x + S - 1, y, 1, S))
    image.fill(dark, (x + 2 + pattern % 5, y + 2 + pattern // 13 % 6, 2, 1))
    image.set_at((x + 2 + pattern // 5 % 6, y + 2 + pattern // 19 % 6), light)
    if kind == GRASS and pattern % 5 == 0:
        for dx, dy in ((3, 4), (4, 5), (5, 5), (6, 3), (6, 4), (7, 5)):
            image.set_at((x + dx, y + dy), "#7dbd59")


def _decoration(image, x, y, item, pattern):
    if item == BUSH:
        for dx, dy, r in ((3, 5, 3), (6, 5, 3), (5, 3, 3)):
            pg.draw.circle(image, "#428951", (x + dx, y + dy + 1), r)
            pg.draw.circle(image, "#67b751", (x + dx, y + dy), r)
        image.fill("#378f53", (x + 2, y + 7, 5, 1))
        image.fill("#99d953", (x + 3, y + 2, 4, 2))
        image.fill("#c1ec72", (x + 4, y + 1, 2, 1))
    elif item == FLOWERS:
        hue = ("#fffef1", "#ffbc7c", "#fff4b4")[pattern % 3]
        for dx, dy in ((2, 5), (5, 2), (7, 6)):
            image.fill("#71ac53", (x + dx, y + dy, 1, 3))
            image.fill(hue, (x + dx - 1, y + dy - 1, 3, 2))
            image.set_at((x + dx, y + dy), "#ebb043")
    elif item == STONE:
        for dx, dy, w in ((1, 3, 5), (6, 5, 3)):
            pg.draw.rect(image, "#7b9585", (x + dx, y + dy, w, 4), border_radius=1)
            image.fill("#cbcfac", (x + dx + 1, y + dy, w - 1, 2))


def render_map(matrix, tile_size=20, show_grid=True) -> pg.Surface:
    """Return one image of a 2D terrain matrix or a 3D layered map."""
    if not isinstance(tile_size, int) or tile_size < 1:
        raise ValueError("tile_size must be a positive integer")
    grid = as_map(matrix)
    rows, cols = grid.shape[:2]
    image = pg.Surface((cols * S, rows * S))
    _water(image, grid[:, :, TERRAIN])
    padded = np.pad(grid[:, :, TERRAIN], 1, constant_values=SEA)
    for row in range(rows):
        for col in range(cols):
            kind, item = grid[row, col]
            x, y = col * S, row * S
            # Stable variation, independent of the random map generator.
            pattern = ((row * 73856093) ^ (col * 19349663)) % 997
            if kind == SEA:
                if pattern % 6 == 0:
                    image.fill("#93ddec", (x + 2, y + 5, 2, 1))
                    image.fill("#93ddec", (x + 4, y + 4, 2, 1))
                    image.fill("#93ddec", (x + 6, y + 5, 2, 1))
                elif pattern % 4 == 0:
                    image.fill("#78c8e6", (x + 3, y + 5, 2, 1))
            else:
                edges = (
                    padded[row, col + 1] < kind,
                    padded[row + 1, col] < kind,
                    padded[row + 2, col + 1] < kind,
                    padded[row + 1, col + 2] < kind,
                )
                _land_tile(image, x, y, kind, pattern, edges)
            _decoration(image, x, y, item, pattern)

    result = pg.transform.scale(image, (cols * tile_size, rows * tile_size))
    if show_grid:
        overlay = pg.Surface(result.get_size(), pg.SRCALPHA)
        ink = (23, 70, 55, 38)
        for x in range(tile_size, result.get_width(), tile_size):
            overlay.fill(ink, (x, 0, 1, result.get_height()))
        for y in range(tile_size, result.get_height(), tile_size):
            overlay.fill(ink, (0, y, result.get_width(), 1))
        result.blit(overlay, (0, 0))
    return result


# Small original pixel sprites. The bottom edge of each sprite is its ground contact.
_PALETTE = {
    "k": "#342c32",
    "w": "#fffdf3",
    "s": "#d8d6e3",
    "p": "#f39eab",
    "o": "#ff822f",
    "l": "#ffaf46",
    "d": "#c34c2b",
    "b": "#713f2a",
    "g": "#498c2d",
    "a": "#84d343",
    "v": "#214931",
    "y": "#ffd675",
}
_ART = {
    "rabbit": [
        "    kk   kk    ",
        "   kwwk kwwk   ",
        "   kwpkkwpwk   ",
        "   kwpkkwpwk   ",
        "    kwkwwswk   ",
        "    kwwwwwwkk  ",
        "   kwwwwwwwwwk ",
        "  kwwwwwwwwkwk ",
        "  kwwwwwwwwwwkk",
        "kkwwwwwwwpwwwpk",
        "kwkwwwwwwwwssk ",
        "kskwswwwwsskk  ",
        " kkwssssssk    ",
        "  kwwwkkwwwk   ",
        "   kkk  kkk    ",
    ],
    "fox": [
        "             k     k   ",
        "            kok   kok  ",
        "            klokkkopk  ",
        "  kkk       klookooook ",
        " kwwwkk    koooollooook",
        " kwssook  koooooolookok",
        " kwooookkkdoooowwooowwk",
        "  koooollooooodwwwwwwkk",
        "  kdoooollooooddwwwwk  ",
        "   kddooooooooddwwsk   ",
        "    kkkdoooodooowwk    ",
        "      kddoddkddowk     ",
        "      kbbkk  kbbk      ",
        "      kkkk   kkkk      ",
    ],
    "food": [
        "        vv    ",
        "       vav vv ",
        "     vvvgvvav ",
        "     vagvgagv ",
        "    bbbvgvvv  ",
        "   blyobbgagv ",
        "  bloooobvvv  ",
        "  bodloodb    ",
        " bloooodb     ",
        " boooddb      ",
        "boodbb        ",
        "bodb          ",
        "bb            ",
    ],
}


TEAM_COLORS = {
    "RL": ("#2584ff", "#1745ad"),
    "Neuroevolution": ("#fffdf3", "#c6c4d0"),
    "NEAT": ("#f131a6", "#a20e69"),
}


def _sprite(kind, team=None):
    rows = _ART[kind]
    palette = _PALETTE
    if team:
        body, shadow = TEAM_COLORS[team]
        palette = dict(_PALETTE, w=body, s=shadow)
    image = pg.Surface((max(map(len, rows)), len(rows)), pg.SRCALPHA)
    for y, row in enumerate(rows):
        for x, color in enumerate(row):
            if color != " ":
                image.set_at((x, y), palette[color])
    return image


class Sprites:
    def __init__(self):
        self.originals = {key: _sprite(key) for key in _ART}
        self.originals.update({team: _sprite("rabbit", team) for team in TEAM_COLORS})
        self.cache = {}

    def get(self, kind, height, left=False):
        key = kind, height, left
        if key not in self.cache:
            source = self.originals[kind]
            width = round(height * source.get_width() / source.get_height())
            scaled = pg.transform.scale(source, (width, height))
            self.cache[key] = pg.transform.flip(scaled, True, False) if left else scaled
        return self.cache[key]
