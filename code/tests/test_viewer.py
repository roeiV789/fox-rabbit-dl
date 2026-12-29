import importlib.util
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame as pg

from main import Config, create_run
from run_map import MapViewer
from viewer import View, font, play


class ViewerTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "NEAT checkpoint dependency")
    def test_neat_click_inspects_and_filters_the_selected_genome(self):
        from evolve import new_world
        world = new_world(neat=True, rabbits=20, foxes=0, node_rate=1)
        v = View(world)
        rabbit = world.sim.rabbits[-1]
        before = world.trainer.state_dict()
        v.click(v.point(rabbit.position))
        v.draw()
        self.assertIs(v.selected, rabbit)
        genome = world.trainer.genomes[world.lives[rabbit].uid]
        self.assertEqual(set(v.network_nodes), set(range(13)) | set(genome.biases))
        node = genome.hidden_order()[0]
        v.click(v.network_nodes[node])
        v.draw()
        self.assertEqual(v.focus_node, node)
        v.click((v.network_rect.right - 32, v.network_rect.top + 20))
        self.assertIsNone(v.selected)
        self.assertEqual(before, world.trainer.state_dict())

    def setUp(self):
        pg.display.init()
        pg.font.init()
        self.w = create_run(Config(rabbits=12, foxes=3, food=20, save_results=False, seconds=2))

    def tearDown(self):
        self.w.finish()
        font.cache_clear()
        pg.quit()

    def test_click_zoom_and_step(self):
        v = View(self.w)
        a = self.w.sim.rabbits[0]
        v.click(v.point(a.position))
        self.assertIs(a, v.selected)
        v.click(v.buttons["Pause"].center)
        self.assertTrue(v.paused)
        v.command("Step")
        self.assertEqual(self.w.tick, 1)
        state = [(a.position, a.inputs) for a in self.w.sim.animals]
        v.command("Grid")
        v.command(4)
        for pos in (v.field.center, v.field.topleft, (v.field.right - 1, v.field.bottom - 1)):
            v.magnify(pos, 1)
            v.pan(3000, -5000)
            v.pan(-6000, 9000)
            v.draw()
        v.command("Fit")
        v.draw()
        self.assertEqual(state, [(a.position, a.inputs) for a in self.w.sim.animals])
        self.assertEqual(self.w.tick, 1)
        self.assertEqual(v.zoom, 1)

    def test_sprite_heights_follow_tiles_and_zoom(self):
        for width, height in [(256, 128), (512, 256)]:
            world = create_run(Config(map_source="flat", width=width, height=height,
                                      rabbits=1, foxes=1, food=1, save_results=False))
            view = View(world)
            with patch.object(view.icons, "get", wraps=view.icons.get) as get:
                for zoom in (False, True):
                    if zoom:
                        view.magnify(view.field.center, 1)
                    get.reset_mock()
                    view.draw_animals()
                    sizes = {call.args[0]: call.args[1] for call in get.call_args_list}
                    for kind, tiles in [("rabbit", 2.25), ("fox", 2.5), ("food", 1.5)]:
                        self.assertAlmostEqual(sizes[kind], tiles * view.ppu, delta=0.5)
            world.finish()

    def test_real_event_loop(self):
        keys = [pg.event.Event(pg.KEYDOWN, key=key) for key in (pg.K_SPACE, pg.K_g, pg.K_PERIOD)]
        with patch("pygame.event.get", side_effect=[keys, [pg.event.Event(pg.QUIT)]]):
            self.assertEqual(play(self.w), "closed")
        self.assertEqual(self.w.tick, 1)

    def test_existing_map_browser(self):
        browser = MapViewer()
        browser.draw()
        browser.open(8)
        browser.command("Beach")
        browser.command("Grid")
        browser.new(93)
        browser.draw((400, 400))
