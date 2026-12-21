"""Continuous natural selection. Checkpoint at whole simulated seconds."""
from dataclasses import asdict, replace
from pathlib import Path
from time import sleep

import torch

from animals import Action, Fox
from main import (ADAPTIVE_MAX_FOXES, Config, EVOLUTION_FOXES, EVOLUTION_TEMPERATURE,
                  create_run, validate)

COUNTERS = ("births", "rescue_births", "caught", "meals", "decisions", "founder_births")


def difficulty_targets(rabbits):
    """Hold difficulty flat across a 20 -> 25 rescue. Round to nearest integer."""
    population = max(25, rabbits)
    foxes = min(ADAPTIVE_MAX_FOXES, 6 + int((population - 25) / 3 + 0.5))
    food = max(30, int(3750 / population + 0.5))
    return foxes, food


def adapt(world):
    # Sample once per simulated second. Preserve the same window across resumes.
    recent = [n for t, n in world.log.series if world.time - 30 < t <= world.time]
    if len(recent) < 30:
        return
    foxes, food = difficulty_targets(sum(recent) / len(recent))
    c = world.c
    settings = dict(foxes=max(c.foxes - 2, min(c.foxes + 2, foxes)),
                    food=max(c.food - 10, min(c.food + 10, food)))
    if (settings["foxes"], settings["food"]) != (c.foxes, c.food):
        reconfigure(world, settings)


def new_world(**settings):
    if settings.get("adaptive"):
        settings.setdefault("rabbits", 30)
        foxes, food = difficulty_targets(settings["rabbits"])
        settings.setdefault("foxes", foxes)
        settings.setdefault("food", food)
    settings.setdefault("temperature", EVOLUTION_TEMPERATURE)
    settings.setdefault("foxes", EVOLUTION_FOXES)
    return create_run(Config(learning="evolution", rabbit_brain="neural", rescue=True,
                             graphics=False, save_results=False, save_weights=False, **settings))


def motion(animal):
    return (animal.position, animal.heading_deg, tuple(animal.last_action), animal.rng.getstate())


def restore_motion(animal, data):
    (animal.x, animal.y), animal.heading_deg, action, rng = data
    animal.last_action = Action(*action)
    animal.rng.setstate(rng)


def pending_path(path):
    return path.with_suffix(path.suffix + ".pending")


def replace_with_retry(source, target, delays=(0.02, 0.05, 0.1, 0.2, 0.4)):
    # Windows can briefly deny a rename while another process reads the file.
    for delay in delays:
        try:
            source.replace(target)
            return
        except PermissionError:
            sleep(delay)
    source.replace(target)


def save(world, path):
    # At decision boundaries the next step recomputes sensory inputs. There
    # are no unfinished actions or retired networks to carry across the save.
    if world.in_interval or world.result is not None:
        raise ValueError("Save an active world at a decision boundary")
    t = world.trainer
    rabbits = []
    for rabbit, life in world.lives.items():
        fields = {k: v for k, v in vars(life).items() if k != "brain"}
        rabbits.append((motion(rabbit), fields, list(life.brain.history),
                        t.models[life.uid].state_dict()))
    state = dict(version=2, config=asdict(world.c), tick=world.tick, time=world.sim.time,
                 next_uid=world.next_uid, rabbits=rabbits, food=world.sim.food,
                 foxes=[motion(f) for f in world.sim.foxes], respawns=list(world.respawns),
                 spawn_rng=world.spawn_rng.getstate(), food_rng=world.food_rng.getstate(),
                 turns=t.turn_rng.get_state(),
                 mutations=t.generator.get_state(), intervals=t.intervals,
                 counts={k: getattr(world.log, k) for k in COUNTERS}, series=world.log.series,
                 lifetimes=world.log.lifetimes, life_curve=world.log.life_curve,
                 minutes=world.log.minutes, environment=world.log.environment)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    pending = pending_path(path)
    try:
        replace_with_retry(tmp, path)
    except PermissionError:
        # Never overwrite the previous fallback until the new write is complete.
        replace_with_retry(tmp, pending)
        print(f"Checkpoint locked. Saved {world.time:g}s to {pending}. "
              "Training continues and --resume will use the latest save.", flush=True)
    else:
        if pending.exists():
            try:
                pending.unlink()
            except PermissionError:
                pass  # Resume ignores an older pending file.


def reconfigure(world, settings):
    """Apply explicit overrides at a checkpoint without rebuilding the population."""
    from math import dist
    from random import Random

    allowed = {"adaptive", "foxes", "food", "mutation_std", "rabbit_limit", "temperature"}
    unknown = settings.keys() - allowed
    if unknown:
        raise ValueError("Resume can change only --adaptive, --foxes, --food, --temperature, --mutation-std and "
                         "--rabbit-limit. Omit: " + ", ".join(sorted(unknown)))
    old = world.c
    c = replace(old, **settings)
    validate(c)
    if c.rabbit_limit < len(world.lives):
        raise ValueError("The population limit cannot be below the living population")
    if c.food + c.foxes + 1 > len(world.cells):
        raise ValueError("Too many foxes and carrots for this map")

    sim = world.sim
    foxes = list(sim.foxes[:c.foxes])
    if len(foxes) < c.foxes:
        # Keep new predators outside capture range and off occupied cells.
        occupied = set(sim.food) | {f.position for f in foxes}
        rabbits = [r.position for r in world.lives]
        def available(pos):
            return pos not in occupied and all(dist(pos, r) > c.catch_radius for r in rabbits)

        speed = c.fox_chase_speed if c.fox_brain == "chase" else c.fox_speed
        for i in range(len(foxes), c.foxes):
            for _ in range(64):
                pos = world.spawn_rng.choice(world.cells)
                if available(pos):
                    break
            else:
                candidates = [p for p in world.cells if available(p)]
                if not candidates:
                    raise ValueError("No safe spawn location for additional foxes")
                pos = world.spawn_rng.choice(candidates)
            occupied.add(pos)
            rng = Random(f"fox/{c.seed}/{i}/{world.tick}")
            foxes.append(Fox(*pos, heading_deg=rng.uniform(0, 360), max_speed=speed, rng=rng))
    if c.foxes != old.foxes:
        world.fox_ids = {fox: i for i, fox in enumerate(foxes, 1)}
        sim.set_animals([*world.lives, *foxes])

    # Total food includes carrots currently waiting to respawn.
    if c.food < old.food:
        for _ in range(min(old.food - c.food, len(world.respawns))):
            world.respawns.pop()
        sim.food = sim.food[:c.food]
    elif c.food > old.food:
        occupied = set(sim.food) | {a.position for a in sim.animals}
        free = [p for p in world.cells if p not in occupied]
        if len(free) < c.food - old.food:
            occupied = set(sim.food)
            free = [p for p in world.cells if p not in occupied]
        sim.food += tuple(world.food_rng.sample(free, c.food - old.food))
    world.c = world.trainer.c = c
    sim.update_inputs()


def resume(path, **settings):
    path = Path(path)
    pending = pending_path(path)
    if pending.exists() and (not path.exists() or pending.stat().st_mtime_ns > path.stat().st_mtime_ns):
        print(f"Recovering latest checkpoint from {pending}", flush=True)
        path = pending
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") not in (1, 2):
        raise ValueError("Expected an evolution checkpoint, version 1 or 2")
    c = Config(**state["config"])
    # Upgrade the old zero default once. New saves preserve explicit zero.
    if state["version"] == 1 and c.temperature == 0:
        c = replace(c, temperature=EVOLUTION_TEMPERATURE)
    if not c.rescue or c.save_results or c.load_weights or c.map_source != "flat":
        raise ValueError("Expected a checkpoint from evolve.py")
    # Rebuild the static field and fox IDs without spawning a rescue litter.
    world = create_run(replace(c, rabbits=1, rescue=False, adaptive=False, temperature=0.0))
    t = world.trainer
    world.c = t.c = c
    world.log.initial = c.rabbits
    world.tick = state["tick"]
    world.sim.time = state["time"]
    world.lives.clear()
    t.models.clear()
    for data, fields, history, weights in state["rabbits"]:
        world.next_uid = fields["uid"]
        rabbit = world._rabbit(data[0])
        restore_motion(rabbit, data)
        life = world.lives[rabbit]
        for name in vars(life):
            if name != "brain":
                setattr(life, name, fields[name])
        life.brain.history.extend(history)
        rabbit.inputs = rabbit.inputs._replace(carrots_eaten=life.meals % c.meals_per_birth)
        t.models[life.uid].load_state_dict(weights)
    world.next_uid = state["next_uid"]
    for fox, data in zip(world.sim.foxes, state["foxes"], strict=True):
        restore_motion(fox, data)
    world.sim.set_animals([*world.lives, *world.sim.foxes])
    world.sim.food = state["food"]
    world.sim.update_inputs()
    world.respawns.extend(state["respawns"])
    world.spawn_rng.setstate(state["spawn_rng"])
    world.food_rng.setstate(state["food_rng"])
    t.generator.set_state(state["mutations"])
    if "turns" in state:
        t.turn_rng.set_state(state["turns"])
    t.intervals = state["intervals"]
    for k in COUNTERS:
        setattr(world.log, k, state["counts"][k])
    world.log.series = state["series"][-120:]
    world.log.lifetimes = state.get("lifetimes", [])
    world.log.life_curve = state.get("life_curve", [])
    world.log.minutes = state.get("minutes", [])
    if not world.log.minutes and world.tick % (60 * c.physics_hz) == 0:
        # Old checkpoints have totals only. Start with a baseline, never fake zero counts.
        log = world.log
        mean = log.life_curve[-1][1] if log.life_curve else None
        log.minutes.append((world.time, log.births, log.rescue_births, mean))
    if "environment" in state:
        world.log.environment = state["environment"]
    else:
        # Reverse the population balance where every capture timestamp is known.
        log = world.log
        for end, births, rescued, _ in log.minutes:
            if not end or (len(log.life_curve) < log.caught and
                           (not log.life_curve or end < log.life_curve[0][0])):
                continue
            caught = log.caught - sum(t > end for t, _ in log.life_curve)
            n = log.initial + births + rescued - caught
            exact = end == world.time
            log.environment[int(end // 60)] = (n, c.foxes if exact else None, c.food if exact else None)
    if settings:
        reconfigure(world, settings)
    validate(world.c)
    if world.rescue_if_needed():
        world.sim.set_animals([*world.lives, *world.sim.foxes])
        world.sim.update_inputs()
    return world


def chart(world, path, *, retry=True):
    """A local, self-refreshing SVG report, also available without Pygame."""
    from evolution_report import render
    html = render(world)
    tmp = path.with_suffix(".html.tmp")
    tmp.write_text(html, encoding="utf8")
    replace_with_retry(tmp, path, delays=(0.01, 0.03) if retry else ())


def run_evolution(*, checkpoint=None, resume_run=False, seconds=None, every=None,
                  headless=False, speed=None, **settings):
    from math import isfinite

    path = Path(checkpoint) if checkpoint else Path(__file__).parent / "genome" / "evolution.pt"
    report = path.with_suffix(".html")
    if path.suffix.lower() != ".pt":
        raise ValueError("Use a .pt checkpoint path")
    seconds = Config.seconds if seconds is None else seconds
    every = 10 if every is None else every
    if every < 1 or seconds < 1 or not float(seconds).is_integer():
        raise ValueError("Use positive whole seconds and save intervals")
    if speed is not None and (not isfinite(speed) or speed <= 0):
        raise ValueError("Speed must be positive")
    torch.set_num_threads(1)
    if resume_run:
        world = resume(path, **settings)
    else:
        if path.exists() or pending_path(path).exists():
            raise ValueError(f"{path} exists. Use --resume or a different --checkpoint")
        world = new_world(**settings)
    world.c = world.trainer.c = replace(world.c, graphics=not headless, speed=speed or world.c.speed)
    validate(world.c)
    hz = world.c.physics_hz
    world.limit = world.tick + int(seconds) * hz
    print(f"Starting at {world.time:g}s | {world.time / 60:.2f} min | {path.resolve()} | {report.resolve()}", flush=True)

    report_failures = 0

    print(f"Adaptive {world.c.adaptive} | Foxes {world.c.foxes} | carrots {world.c.food} | "
          f"natural mutation std {world.c.mutation_std} | rescue std {sorted(set(world.c.RESCUE_MUTATIONS))} | temperature {world.c.temperature} | limit {world.c.rabbit_limit}")

    def update_report(w):
        # The browser may briefly lock the HTML during automatic refresh.
        # Keep the last report intact and retry at the next scheduled update.
        nonlocal report_failures
        try:
            chart(w, report, retry=report_failures == 0 or bool(w.done))
        except OSError as exc:
            report_failures += 1
            if w.done:
                print(f"Final chart update failed ({exc}). Checkpoint saved.", flush=True)
            elif report_failures == 3:
                print(f"Chart update failed ({exc}). Training continues, will retry.", flush=True)
        else:
            if report_failures >= 3:
                print("Chart updates resumed.", flush=True)
            report_failures = 0

    start_tick = world.tick

    def print_status(w):
        log = w.log
        mean = f"{log.life_curve[-1][1]:.2f}s" if log.life_curve else "--"
        print(f"{w.time:g}s | {w.time / 60:.2f} min | alive {len(w.lives)} | births {log.births} | "
              f"rescued {log.rescue_births} | caught {log.caught} | avg lifespan {mean} | "
              f"foxes {w.c.foxes} | food {w.c.food}",
              flush=True)

    def boundary(w):
        if w.c.adaptive and w.tick % (30 * hz) == 0:
            adapt(w)
        if w.done or w.tick % (every * hz) == 0:
            save(w, path)
        if w.done or w.tick % hz == 0:
            update_report(w)
        if w.done or (w.tick - start_tick) % (60 * hz) == 0:
            print_status(w)

    world.on_boundary = boundary
    save(world, path)
    update_report(world)
    print_status(world)
    if headless:
        while not world.done:
            world.step()
    else:
        from viewer import play

        play(world)
        if not world.done:
            # Complete the open action before persisting a manual close.
            while world.in_interval:
                world.step()
            if not world.done:
                save(world, path)
                update_report(world)
                print_status(world)


if __name__ == "__main__":
    import sys
    from main import cli

    cli(["--evolve", "--headless", *sys.argv[1:]])
