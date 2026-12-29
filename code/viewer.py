"""Interactive Pygame display. Viewing, zooming and picking never change the world."""

import math
import os
from functools import lru_cache

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame as pg

from animals import Rabbit
from map_draw import Sprites, TEAM_COLORS, render_map
from simulation import nearest

INK = "#163931"
GREEN = "#21694f"
PAPER = "#fbfbf3"
MUTED = "#526f64"
PALE = "#e6eee3"
EDGE = "#dce5d7"
HONEY = "#ffc04b"
WATER = "#469dcb"


@lru_cache(24)
def font(size, bold):
    name = pg.font.match_font("segoeui,dejavusans,arial", bold=bold)
    return pg.font.Font(name, size)


def label(surface, value, x, y, size=15, color=INK, bold=False, center=False):
    image = font(size, bold).render(str(value), True, color)
    rect = image.get_rect(center=(x, y)) if center else image.get_rect(midleft=(x, y))
    surface.blit(image, rect)


def box(canvas, rect, color, radius=10, stroke=0):
    pg.draw.rect(canvas, color, rect, stroke, border_radius=radius)


def clock_text(t):
    return f"{int(t // 60):02}:{int(t % 60):02}.{int(t * 10) % 10}"


class View:
    def __init__(self, world):
        self.w = world
        self.teams = getattr(world, "teams", None)
        c = world.c
        self.paused = c.start_paused
        self.scale = c.speed
        self.grid_on = c.show_grid
        self.selected = None
        self.network_rect = None
        self.network_nodes = {}
        self.focus_node = None
        self.icons = Sprites()
        self.rows, self.cols = world.grid.shape[:2]
        factor = min(c.tile_size, 1800 / self.cols, 920 / self.rows)
        width = max(1180, round(self.cols * factor))
        height = max(480, round(self.rows * factor))
        self.canvas = pg.Surface((width, height + 188))
        self.field = pg.Rect(0, 82, width, height)
        self.base = render_map(world.grid, tile_size=10, show_grid=False)
        self.zoom = 1
        self.camera = [self.cols / 2, self.rows / 2]
        self.native = min(self.field.width / self.cols, self.field.height / self.rows)
        self.buttons = {
            "Pause": pg.Rect(width - 187, 20, 112, 42),
            "Step": pg.Rect(width - 67, 20, 43, 42),
            "Grid": pg.Rect(width - 130, self.field.bottom + 17, 104, 40),
        }
        self.speeds = (0.5, 1, 2, 4, 8)
        for i, v in enumerate(self.speeds):
            self.buttons[v] = pg.Rect(width - 442 + 58 * i, self.field.bottom + 17, 57, 40)
        self.background = None
        self.rebuild()

    def rebuild(self):
        """Cache the visible part of the terrain and grid between camera changes."""
        self.ppu = self.native * self.zoom
        w, h = self.field.size
        for i, (span, cells) in enumerate(((w, self.cols), (h, self.rows))):
            half = span / (2 * self.ppu)
            self.camera[i] = (
                cells / 2 if 2 * half >= cells else min(cells - half, max(half, self.camera[i]))
            )
        self.ox = self.field.centerx - self.camera[0] * self.ppu
        self.oy = self.field.centery - self.camera[1] * self.ppu
        self.background = pg.Surface(self.field.size)
        self.background.fill(WATER)
        bounds = pg.Rect(
            round(self.ox), round(self.oy), round(self.cols * self.ppu), round(self.rows * self.ppu)
        )
        dest = self.field.clip(bounds)
        src = pg.Rect(
            round((dest.x - self.ox) * 10 / self.ppu),
            round((dest.y - self.oy) * 10 / self.ppu),
            max(1, round(dest.w * 10 / self.ppu)),
            max(1, round(dest.h * 10 / self.ppu)),
        )
        src.clamp_ip(self.base.get_rect())
        image = pg.transform.scale(self.base.subsurface(src), dest.size)
        if self.grid_on and self.ppu >= 3:
            overlay = pg.Surface(dest.size, pg.SRCALPHA)
            color = (23, 70, 55, 34)
            for i in range(1, self.cols):
                x = round(self.ox + i * self.ppu) - dest.x
                overlay.fill(color, (x, 0, 1, dest.h))
            for i in range(1, self.rows):
                y = round(self.oy + i * self.ppu) - dest.y
                overlay.fill(color, (0, y, dest.w, 1))
            image.blit(overlay, (0, 0))
        self.background.blit(image, dest.move(-self.field.left, -self.field.top))

    def point(self, position):
        x, y = position
        return round(self.ox + x * self.ppu), round(self.oy + y * self.ppu)

    def magnify(self, mouse, direction):
        if not self.field.collidepoint(mouse):
            return
        new = max(1, min(6, self.zoom * (1.5 if direction > 0 else 1 / 1.5)))
        for i in range(2):
            diff = mouse[i] - self.field.center[i]
            self.camera[i] += diff / self.ppu * (1 - self.zoom / new)
        self.zoom = new
        self.rebuild()

    def pan(self, dx, dy):
        self.camera[0] -= dx / self.ppu
        self.camera[1] -= dy / self.ppu
        self.rebuild()

    def command(self, key):
        if key == "Grid":
            self.grid_on = not self.grid_on
            self.rebuild()
        elif key == "Pause":
            self.paused = not self.paused
        elif key == "Step":
            self.paused = True
            self.w.step()
        elif key == "Fit":
            self.zoom = 1
            self.rebuild()
        elif key in self.speeds:
            self.scale = key

    def click(self, pos):
        for key, rect in self.buttons.items():
            if rect.collidepoint(pos):
                self.command(key)
                return
        if self.field.collidepoint(pos):
            if self.network_rect and self.network_rect.collidepoint(pos):
                if pos[0] >= self.network_rect.right - 64 and pos[1] <= self.network_rect.top + 42:
                    self.selected = self.network_rect = self.focus_node = None
                else:
                    node = min(self.network_nodes, key=lambda n: math.dist(pos, self.network_nodes[n]))
                    self.focus_node = (node if node != self.focus_node and
                                       math.dist(pos, self.network_nodes[node]) <= 12 else None)
                return
            self.focus_node = None
            if (
                self.selected
                and self.field.bottom - 82 <= pos[1] <= self.field.bottom - 20
                and 25 <= pos[0] <= (913 if isinstance(self.selected, Rabbit) else 561)
            ):
                self.selected = None
                return

            def distance(a):
                return math.dist(pos, self.point(a.position))

            target = min(self.w.sim.animals, key=distance, default=None)
            self.selected = (
                target if target and distance(target) < max(15, self.ppu * 1.6) else None
            )

    def draw_network(self, rabbit):
        """Lay out the selected rabbit's real, enabled NEAT connections."""
        from animals import RABBIT_TURNS
        from neat_genome import INPUTS, OUTPUTS
        from neat_report import INPUT_LABELS
        from neat_species import fitness

        life = self.w.lives[rabbit]
        trainer = self.w.trainer
        if self.teams:
            source = self.teams.sources[life.uid]
            genome = self.teams.neat_genomes[source]
            species = self.teams.species_ids[source]
        else:
            genome = trainer.genomes[life.uid]
            species = trainer.species.members[life.uid]
        hidden = genome.hidden_order()
        layers = [list(INPUTS)]
        depth = dict.fromkeys(INPUTS, 0)
        for node in hidden:
            d = 1 + max((depth[g.source] for g in genome.genes.values() if g.target == node), default=0)
            depth[node] = d
            if d == len(layers):
                layers.append([])
            layers[d].append(node)
        layers.append(list(OUTPUTS))
        width = min(810, self.field.width // 2 - 24)
        height = min(self.field.height - 108, max(470, 110 + 22 * max(map(len, layers))))
        x = 18 if self.point(rabbit.position)[0] >= self.field.centerx else self.field.right - width - 18
        rect = self.network_rect = pg.Rect(x, self.field.top + 12, width, height)
        canvas = self.canvas
        box(canvas, rect, PAPER, 15)
        box(canvas, rect, INK, 15, 2)
        label(canvas, f"NEAT    /    Rabbit #{life.uid}    /    Species {species}",
              x + 18, rect.y + 22, 18, INK, True)
        label(canvas, "Close", rect.right - 55, rect.y + 22, 14, GREEN, True)
        active = [g for g in genome.genes.values() if g.enabled]
        label(canvas, f"Gen {life.generation}    ·    Fitness {fitness(life, self.w.time):.2f}    ·    "
              f"{len(hidden)} hidden    ·    {len(active)} active connections", x+18, rect.y+47, 15, MUTED)
        pos = self.network_nodes = {}
        for i, layer in enumerate(layers):
            for j, node in enumerate(layer):
                pos[node] = (round(x + 146 + (width-225)*i/(len(layers)-1)),
                             round(rect.y + 59 + (height-98)*(j+0.5)/len(layer)))
        for g in active:
            if self.focus_node is not None and self.focus_node not in (g.source, g.target):
                continue
            prominent = self.focus_node is not None or g.source not in INPUTS or g.target not in OUTPUTS
            color = ("#08745e" if prominent else "#a4c9ba") if g.weight >= 0 else (
                "#cc5426" if prominent else "#edc4b0")
            pg.draw.line(canvas, color, pos[g.source], pos[g.target], min(5, 1 + int(abs(g.weight)*2)))
        for node, (nx, ny) in pos.items():
            color = "#6947a4"
            if node in INPUTS:
                color = "#08745e"
                label(canvas, INPUT_LABELS[node], x+18, ny, 14)
            elif node in OUTPUTS:
                color = "#275fba"
                label(canvas, f"{RABBIT_TURNS[node-OUTPUTS.start]}°", nx+15, ny, 14)
            pg.draw.circle(canvas, INK if self.focus_node == node else PAPER, (nx, ny), 10)
            pg.draw.circle(canvas, color, (nx, ny), 7)
        label(canvas, "Green +    Orange −    Purple hidden    ·    Click a node to filter links",
              x+18, rect.bottom-19, 14, MUTED)

    def inspect(self):
        """Compute live bearings on demand, without mutating the last policy input."""
        a = self.selected
        if a is None or a not in self.w.sim.animals:
            self.selected = None
            return []
        p = self.point(a.position)
        radius = a.vision_range if isinstance(a, Rabbit) else math.inf
        if math.isfinite(radius):
            pg.draw.circle(self.canvas, "#faffdc", p, round(radius * self.ppu), 2)
        others = (r.position for r in self.w.sim.rabbits if r is not a)
        targets = [("Rabbit", nearest(a, others, radius), "#ffffff")]
        if isinstance(a, Rabbit):
            targets.insert(0, ("Food", nearest(a, self.w.sim.food, radius), "#ffbc37"))
            targets.append(
                ("Fox", nearest(a, (f.position for f in self.w.sim.foxes), radius), "#d75223")
            )
        for _, t, color in targets:
            if not math.isfinite(t.distance):
                continue
            angle = math.radians(a.heading_deg + t.direction_deg)
            d = t.distance * self.ppu
            point = round(p[0] + math.cos(angle) * d), round(p[1] + math.sin(angle) * d)
            pg.draw.line(self.canvas, INK, p, point, 3)
            pg.draw.line(self.canvas, color, p, point, 2)
            pg.draw.circle(self.canvas, INK, point, 12, 1)
        ring = round(max(13, 1.65 * self.ppu))
        pg.draw.circle(self.canvas, INK, p, ring, 2)
        theta = math.radians(a.heading_deg)
        ux, uy = math.cos(theta), math.sin(theta)
        pg.draw.polygon(
            self.canvas,
            INK,
            [
                (p[0] + ux * (ring + 9), p[1] + uy * (ring + 9)),
                (p[0] + ux * (ring - 1) - uy * 5, p[1] + uy * (ring - 1) + ux * 5),
                (p[0] + ux * (ring - 1) + uy * 5, p[1] + uy * (ring - 1) - ux * 5),
            ],
        )
        return targets

    def draw_animals(self):
        canvas = self.canvas
        self.network_rect = None
        canvas.set_clip(self.field)
        canvas.blit(self.background, self.field)
        targets = self.inspect()
        for pos in self.w.sim.food:
            icon = self.icons.get("food", max(1, round(1.5 * self.ppu)))
            icon_pos = icon.get_rect(center=self.point(pos))
            canvas.blit(icon, icon_pos)
        for animal in self.w.sim.animals:
            x, y = self.point(animal.position)
            rabbit = isinstance(animal, Rabbit)
            height = max(1, round(self.ppu * (2.25 if rabbit else 2.5)))
            left = 90 < animal.heading_deg < 270
            kind = "rabbit" if rabbit else "fox"
            if self.teams and rabbit:
                kind = self.teams.sources[self.w.lives[animal].uid][0]
                height = max(height, 13)
            sprite = self.icons.get(kind, height, left)
            phase = self.w.time * 11 + (
                self.w.lives[animal].uid if rabbit else self.w.fox_ids[animal]
            )
            lift = round(0.12 * height * max(0, math.sin(phase))) if animal.speed else 0
            rect = sprite.get_rect(center=(x, y - lift))
            pg.draw.ellipse(
                canvas, "#779955", (x - height // 2, y + height // 3, height, max(1, height // 5))
            )
            canvas.blit(sprite, rect)
        if targets:
            a = self.selected
            rabbit = isinstance(a, Rabbit)
            text = f"Rabbit #{self.w.lives[a].uid}" if rabbit else f"Fox #{self.w.fox_ids[a]}"
            detail = f"{a.speed:.2f} cells/s   ·   {a.heading_deg:.0f}°"
            team = None
            if self.teams and rabbit:
                uid = self.w.lives[a].uid
                team, source = self.teams.sources[uid]
                text = f"{team} #{uid}"
                detail = f"RL seed {source}" if team == "RL" else f"Source rabbit #{source}"
            rect = pg.Rect(25, self.field.bottom - 82, 360 + 176 * len(targets), 62)
            box(canvas, rect, INK, 12)
            label(canvas, text, 43, rect.y + 20, 16, PAPER, True)
            label(canvas, detail, 43, rect.y + 43, 13, PALE)
            for i, (name, t, color) in enumerate(targets):
                x = 230 + i * 176
                label(canvas, name, x, rect.y + 19, 14, color, True)
                reading = (
                    "Out of range"
                    if not math.isfinite(t.distance)
                    else f"{round(t.direction_deg):+d}°   /   {t.distance:.2f} cells"
                )
                label(canvas, reading, x, rect.y + 43, 14, PAPER)
            label(canvas, "Click to clear", rect.right - 116, rect.centery, 13, PALE)
            if rabbit and (self.w.c.learning == "neat" or team == "NEAT"):
                self.draw_network(a)
        canvas.set_clip(None)

    def header(self, mouse):
        c, w = self.canvas, self.w
        width = c.get_width()
        box(c, (24, 17, 48, 48), GREEN, 14)
        # Pixel-art sun and leaves.
        pg.draw.circle(c, HONEY, (55, 32), 7)
        for x, y in (
            (33, 37),
            (37, 41),
            (41, 45),
            (45, 49),
            (45, 53),
            (49, 48),
            (53, 44),
            (57, 42),
        ):
            c.fill("#b3dc74", (x, y, 6, 6))
        label(c, "Meadow Lab", 86, 31, 24, INK, True)
        label(c, f"{w.title[:18]}   /   Seed {w.c.seed}", 87, 56, 13, MUTED)
        stats = [("rabbit", "All rabbits" if self.teams else "Rabbits", len(w.sim.rabbits)),
                 ("fox", "Foxes", len(w.sim.foxes)), ("food", "Carrots", len(w.sim.food))]
        if self.teams:
            stats = [(team, team, self.teams.alive[team]) for team in TEAM_COLORS] + stats
        start = 300 if self.teams else round(width * 0.26)
        spacing = (width - 367 - start) // len(stats) if self.teams else round(width * 0.132)
        for i, (kind, title, value) in enumerate(stats):
            x = start + i * spacing
            icon = self.icons.get(kind, 26 if i == 1 else 29)
            c.blit(icon, icon.get_rect(center=(x + 15, 41)))
            label(c, title, x + 45, 27, 13, MUTED, True)
            label(c, value, x + 44, 51, 23, INK, True)
        c.fill(EDGE, (width - 367, 18, 1, 46))
        x = width - 291
        label(c, clock_text(w.time), x, 32, 21, INK, True, True)
        status = "FINISHED" if w.done else "PAUSED" if self.paused else "RUNNING"
        label(c, status, x, 56, 11, GREEN, True, True)
        rect = self.buttons["Pause"]
        box(c, rect, GREEN if not rect.collidepoint(mouse) else INK)
        x, y = rect.left + 24, rect.centery
        if self.paused:
            pg.draw.polygon(c, PAPER, [(x - 4, y - 8), (x + 7, y), (x - 4, y + 8)])
        else:
            for dx in (-5, 2):
                c.fill(PAPER, (x + dx, y - 7, 4, 14))
        label(c, "Play" if self.paused else "Pause", rect.centerx + 11, y, 15, PAPER, True, True)
        r = self.buttons["Step"]
        box(c, r, EDGE if r.collidepoint(mouse) else PALE)
        x, y = r.center
        pg.draw.polygon(c, INK, [(x - 7, y - 7), (x + 3, y), (x - 7, y + 7)])
        c.fill(INK, (x + 5, y - 7, 3, 14))

    def footer(self, mouse):
        c, w = self.canvas, self.w
        width = c.get_width()
        top = self.field.bottom
        title, data = "Population", w.log.series[-120:]
        if w.c.rescue:
            data = w.log.life_curve[-120:]
            mean = f"{data[-1][1]:.1f}s" if data else "--"
            title = f"Avg lifespan (100)  {mean}"
        label(c, title, 26, top + 23, 14, MUTED, True)
        data = data or [(0, 0)]
        peak = max(0.001, max(k for _, k in data))
        points = [
            (26 + round(i * 169 / max(1, len(data) - 1)), top + 61 - round(23 * k / peak))
            for i, (_, k) in enumerate(data)
        ]
        if len(points) == 1:
            points.append((195, points[-1][1]))
        pg.draw.polygon(c, PALE, [(26, top + 63), *points, (195, top + 63)])
        pg.draw.lines(c, GREEN, False, points, 2)
        for i, (name, n) in enumerate(
            (("Born", w.log.births), ("Caught", w.log.caught), ("Meals", w.log.meals))
        ):
            x = 238 + i * 99
            label(c, name, x, top + 23, 14, MUTED, True)
            label(c, n, x, top + 49, 21, INK, True)
        label(c, "Speed", width - 512, top + 37, 15, MUTED, True)
        box(c, (width - 445, top + 14, 296, 46), PALE, 12)
        for v in self.speeds:
            r = self.buttons[v]
            selected = v == self.scale
            if selected or r.collidepoint(mouse):
                box(c, r, INK if selected else EDGE, 9)
            label(c, f"{v:g}×", *r.center, 15, PAPER if selected else INK, True, True)
        r = self.buttons["Grid"]
        box(c, r, PALE if self.grid_on else PAPER, 10)
        box(c, r, GREEN if self.grid_on or r.collidepoint(mouse) else EDGE, 10, 1)
        for i in (0, 9):
            for j in (-8, 1):
                box(
                    c,
                    (r.left + 17 + i, r.centery + j, 7, 7),
                    GREEN if self.grid_on else MUTED,
                    2,
                    2,
                )
        label(c, "Grid", r.left + 49, r.centery, 15, INK, True)
        mode = f"Rabbits  {w.c.rabbit_brain}     /     Foxes  {w.c.fox_brain}     /     Learning  {w.c.learning}"
        if self.teams:
            mode = "Frozen networks    /    " + "     ·     ".join(
                f"{g}   +{self.teams.births[g]} born   −{self.teams.caught[g]} caught" for g in TEAM_COLORS)
        label(c, mode, 26, top + 84, 13, MUTED)
        help_text = "Click to inspect     ·     Scroll to zoom     ·     Drag to pan     ·     0  Fit     ·     R  Restart"
        if w.on_boundary:
            help_text = help_text.split("R  Restart")[0] + "Esc  Save and close"
        hint = font(13, False).render(help_text, True, MUTED)
        c.blit(hint, hint.get_rect(midright=(width - 26, top + 84)))

    def draw(self, mouse=(-1, -1)):
        self.canvas.fill(PAPER)
        self.draw_animals()
        self.header(mouse)
        self.footer(mouse)
        if self.w.done:
            center = self.field.center
            rect = pg.Rect(0, 0, 406, 112)
            rect.center = center
            box(self.canvas, rect, INK, 16)
            message = "No rabbits left" if self.w.done == "extinction" else "Time limit reached"
            label(self.canvas, message, center[0], center[1] - 16, 23, PAPER, True, True)
            label(
                self.canvas,
                "R   Restart       /       Esc   Close",
                center[0],
                center[1] + 20,
                15,
                PALE,
                True,
                True,
            )
        return self.canvas


def play(world):
    pg.display.init()
    pg.font.init()
    try:
        pg.display.set_caption("Meadow Lab   /   Predator & prey")
        view = View(world)
        size = view.canvas.get_size()
        desktop = pg.display.get_desktop_sizes()[0]
        k = min(1, desktop[0] * 0.96 / size[0], desktop[1] * 0.87 / size[1])
        screen = pg.display.set_mode(tuple(round(n * k) for n in size), pg.RESIZABLE)
        clock = pg.time.Clock()
        accumulator = 0.0
        dragging = None
        shortcuts = {pg.K_SPACE: "Pause", pg.K_g: "Grid", pg.K_PERIOD: "Step", pg.K_0: "Fit"}
        while True:
            dt = clock.tick(world.c.fps) / 1000
            bounds = pg.Rect((0, 0), size).fit(screen.get_rect())

            def logical(p, area=bounds):
                return (
                    (p[0] - area.x) * size[0] // max(1, area.width),
                    (p[1] - area.y) * size[1] // max(1, area.height),
                )

            for e in pg.event.get():
                if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                    return world.done or "closed"
                if e.type == pg.KEYDOWN:
                    if e.key == pg.K_r and not world.on_boundary:
                        return "restart"
                    if e.key in shortcuts:
                        view.command(shortcuts[e.key])
                    if pg.K_1 <= e.key <= pg.K_5:
                        view.command(view.speeds[e.key - pg.K_1])
                if e.type == pg.MOUSEWHEEL:
                    view.magnify(logical(pg.mouse.get_pos()), e.y)
                if e.type == pg.MOUSEBUTTONDOWN and e.button == 1:
                    point = logical(e.pos)
                    if view.field.collidepoint(point):
                        dragging = point, point
                    else:
                        view.click(point)
                if e.type == pg.MOUSEMOTION and dragging:
                    origin, previous = dragging
                    point = logical(e.pos)
                    if math.dist(origin, point) > 3:
                        view.pan(point[0] - previous[0], point[1] - previous[1])
                        dragging = origin, point
                if e.type == pg.MOUSEBUTTONUP and e.button == 1 and dragging:
                    if math.dist(dragging[0], logical(e.pos)) <= 3:
                        view.click(logical(e.pos))
                    dragging = None
            if not view.paused and not world.done:
                accumulator += min(dt, 0.25) * view.scale * world.c.physics_hz
                while accumulator >= 1 and not world.done:
                    world.step()
                    accumulator -= 1
            if world.done and world.on_boundary:
                return world.done
            if world.done and world.result is None:
                world.finish(world.done)
            frame = view.draw(logical(pg.mouse.get_pos()))
            screen.fill(INK)
            if bounds.size != size:
                frame = pg.transform.smoothscale(frame, bounds.size)
            screen.blit(frame, bounds)
            pg.display.flip()
    finally:
        pg.quit()
        font.cache_clear()
