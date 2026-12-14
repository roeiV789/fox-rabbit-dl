import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame as pg

from map_draw import render_map
from maps import (
    BUSH,
    DECORATION,
    EMPTY,
    GRASS,
    PRESETS,
    SAND,
    SEA,
    TERRAIN,
    as_map,
    generate_map,
    load_map,
    save_map,
)


class MapTests(unittest.TestCase):
    def test_simple_input(self):
        grid = as_map([[SEA, SAND, GRASS], [SEA, GRASS, SEA]])
        self.assertEqual(grid.shape, (2, 3, 2))
        self.assertEqual(grid[1, 1].tolist(), [GRASS, EMPTY])
        self.assertTrue((grid[:, :, DECORATION] == EMPTY).all())

    def test_presets_are_saved_and_distinct(self):
        self.assertEqual(len(PRESETS), 8)
        terrains = set()
        for n, (_, seed) in enumerate(PRESETS, 1):
            grid = load_map(n)
            self.assertEqual(grid.dtype, np.uint8)
            self.assertEqual(grid.shape, (32, 64, 2))
            np.testing.assert_array_equal(grid, generate_map(seed))
            terrains.add(grid[:, :, TERRAIN].tobytes())
        self.assertEqual(len(terrains), 8)

    def test_generated_maps_have_connected_land_and_real_beaches(self):
        for seed in range(40):
            with self.subTest(seed=seed):
                grid = generate_map(seed)
                terrain = grid[:, :, TERRAIN]
                land = terrain != SEA
                self.assertFalse(land[[0, -1], :].any())
                self.assertFalse(land[:, [0, -1]].any())
                self.assertTrue((terrain == GRASS).any())
                self.assertTrue((terrain == SAND).any())
                self.assertTrue((grid[:, :, DECORATION][terrain != GRASS] == EMPTY).all())
                start = tuple(np.argwhere(land)[0])
                visited, pending = {start}, [start]
                while pending:
                    y, x = pending.pop()
                    neighbors = [(y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]
                    expected = SAND if any(not land[cell] for cell in neighbors) else GRASS
                    self.assertEqual(terrain[y, x], expected)
                    for cell in neighbors:
                        if land[cell] and cell not in visited:
                            visited.add(cell)
                            pending.append(cell)
                self.assertEqual(len(visited), int(land.sum()))

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            grid = generate_map(1234, width=45, height=21)
            path = save_map(grid, Path(d) / "custom.npy")
            np.testing.assert_array_equal(load_map(path), grid)
            with self.assertRaises(FileExistsError):
                save_map(grid, path)

    def test_csv_input(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "map.csv"
            path.write_text("0,1,2\n2,1,0\n", encoding="utf-8")
            np.testing.assert_array_equal(load_map(path), as_map([[0, 1, 2], [2, 1, 0]]))
            path.write_text("0,1.75,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_map(path)

    def test_invalid_ids_and_shapes(self):
        for data in ([], [[-1]], [[256]], [[0.5]], [[[0, 4]]], [[[0, 1, 2]]]):
            with self.assertRaises(ValueError):
                as_map(data)
        for number in (0, 9):
            with self.assertRaises(ValueError):
                load_map(number)

    def test_image_orientation_and_grid(self):
        cells = [[SEA, SAND, GRASS], [GRASS, GRASS, SEA]]
        image = render_map(cells, tile_size=20, show_grid=False)
        self.assertEqual(image.get_size(), (60, 40))
        sea, sand, grass = (image.get_at((x, 10)) for x in (10, 30, 50))
        self.assertGreater(sea.b, sea.r)
        self.assertGreater(sand.r, sand.g)
        self.assertGreater(grass.g, grass.r)
        other = render_map(cells, tile_size=20, show_grid=True)
        self.assertNotEqual(image.get_at((20, 5)), other.get_at((20, 5)))

    def test_render_is_repeatable_and_never_changes_data(self):
        a = load_map(1)
        original = a.copy()

        def pixels():
            return pg.image.tobytes(render_map(a), "RGB")

        p = pixels()
        self.assertEqual(p, pixels())
        np.testing.assert_array_equal(original, a)
        a[4, 5] = [GRASS, BUSH]
        self.assertNotEqual(p, pixels())


if __name__ == "__main__":
    unittest.main()
