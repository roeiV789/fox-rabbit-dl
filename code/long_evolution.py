"""Instrumentation for extended Transformer and NEAT evolution runs."""
import csv
import json
import platform
from contextlib import contextmanager
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from signal import SIGINT, signal
from time import monotonic, process_time

import numpy as np
import torch


DECISION_BUDGET = 3_000_000


@contextmanager
def prevent_idle_sleep(enabled):
    """Request system availability for this thread only. The display can still sleep."""
    if not enabled:
        yield
        return
    import ctypes
    if platform.system() != "Windows":
        raise ValueError("--keep-awake is available on Windows only")
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state.argtypes = [ctypes.c_uint32]
    set_state.restype = ctypes.c_uint32
    continuous, system_required = 0x80000000, 1
    previous = set_state(continuous | system_required)
    if not previous:
        raise OSError("Windows rejected the idle sleep request")
    try:
        yield
    finally:
        set_state(previous | continuous)


@contextmanager
def stop_at_boundary():
    """Finish the current simulated second before saving on Ctrl+C."""
    requested = False

    def stop(*_):
        nonlocal requested
        if requested:
            raise KeyboardInterrupt
        requested = True
        print("Stopping at the next simulated second. Press Ctrl+C again to abort.", flush=True)

    previous = signal(SIGINT, stop)
    try:
        yield lambda: requested
    finally:
        signal(SIGINT, previous)


class LongRun:
    def __init__(self, world, target, every, previous):
        self.start = monotonic()
        self.cpu = process_time()
        self.start_second = world.time
        self.target = target
        self.every = every
        self.prior = previous.get("summary", {})
        self.gallery = previous.get("gallery", {})
        self.started = self.prior.get("started_utc", datetime.now(timezone.utc).isoformat())
        self.budget_saved = self.prior.get("budget_saved", world.log.decisions >= DECISION_BUDGET)
        self.at_limit = self.prior.get("seconds_at_limit", 0)
        world.log.brain_seconds = self.prior.get("policy_seconds", 0)
        self.history = StringIO()
        self.history.write(previous.get("csv", ""))
        if not self.history.tell():
            self.sample(world)

    def status(self, w):
        log = w.log
        lifespan = f"{log.life_curve[-1][1] / 60:.2f} min" if log.life_curve else "--"
        return (f"{w.tick // (60 * w.c.physics_hz)} min | alive {len(w.lives)} | births {log.births} | "
                f"rescued {log.rescue_births} | caught {log.caught} | avg lifespan {lifespan} | "
                f"foxes {w.c.foxes} | food {w.c.food}")

    def sample(self, w, *, output=None):
        log = w.log
        row = dict(seconds=w.time, rabbits=len(w.lives), foxes=w.c.foxes, carrots=w.c.food,
                   births=log.births, rescue_births=log.rescue_births, caught=log.caught,
                   meals=log.meals, decisions=log.decisions, founder_births=log.founder_births,
                   mean_last_100_lifespan=log.life_curve[-1][1] if log.life_curve else None,
                   max_generation=max((r.generation for r in w.lives.values()), default=0),
                   seconds_at_limit=self.at_limit,
                   wall_seconds=round(self.prior.get("wall_seconds", 0) + monotonic() - self.start, 3),
                   cpu_seconds=round(self.prior.get("cpu_seconds", 0) + process_time() - self.cpu, 3))
        if w.c.learning == "neat":
            from neat_report import METRICS, representatives
            minute, remainder = divmod(w.tick, 60 * w.c.physics_hz)
            stats = None if remainder else w.trainer.minutes.get(minute)
            if stats is None:
                stats = w.trainer.snapshot(w)
            row.update({key: stats[key] for key in METRICS})
            if output is None and not remainder and minute % 10 == 0:
                self.gallery.update(representatives(w))
        stream = self.history if output is None else output
        writer = csv.DictWriter(stream, fieldnames=row)
        if not stream.tell() and output is None:
            writer.writeheader()
        writer.writerow(row)

    def report(self, w, live):
        # Embed only numeric CSV, including the final partial minute for the report.
        csv_text = self.history.getvalue()
        if w.tick % (60 * w.c.physics_hz) and w.done != "rabbit_limit" and w.time != self.start_second:
            partial = StringIO()
            self.sample(w, output=partial)
            csv_text += partial.getvalue()
        template = Path(__file__).with_name("long_report.html").read_text(encoding="utf8")
        networks, metrics = "", []
        if w.c.learning == "neat":
            from neat_report import METRICS, network_panel
            networks = network_panel(w, self.gallery)
            metrics = [[f"{title} ({unit})", key, color] for key, (title, unit, color, _) in METRICS.items()]
        return (template.replace("@METHOD@", "NEAT" if networks else "Neuroevolution")
                .replace("@NETWORKS@", networks).replace("@METRICS@", json.dumps(metrics))
                .replace("@SEED@", str(w.c.seed))
                .replace("@MINUTES@", f"{w.time / 60:,.2f}")
                .replace("@STATE@", w.done or "Training")
                .replace("@LIVE@", "checked" if live and not w.done else "")
                .replace("@CSV@", csv_text.replace("<", "&lt;")))

    def advance(self, w):
        """Whole seconds plus a possible final partial second at the population limit."""
        milestones = []
        if w.tick % w.c.physics_hz == 0:
            self.at_limit += int(len(w.lives) >= w.c.rabbit_limit)
        if w.tick % (60 * w.c.physics_hz) == 0 or w.done == "rabbit_limit":
            self.sample(w)
        if not self.budget_saved and w.log.decisions >= DECISION_BUDGET:
            self.budget_saved = True
            milestones.append("3M_decisions")
        if w.time == 3 * 3600 or w.time % (100 * 3600) == 0:
            milestones.append(f"{int(w.time // 3600)}h")
        return milestones

    def snapshot(self, w):
        log = w.log
        now = datetime.now(timezone.utc).isoformat()
        summary = dict(
            started_utc=self.started, saved_utc=now,
            tracked_from_second=self.prior.get("tracked_from_second", self.start_second),
            target_seconds=self.target, simulated_seconds=w.time, save_every_seconds=self.every,
            wall_seconds=self.prior.get("wall_seconds", 0) + monotonic() - self.start,
            cpu_seconds=self.prior.get("cpu_seconds", 0) + process_time() - self.cpu,
            policy_seconds=log.brain_seconds, seconds_at_limit=self.at_limit,
            budget_saved=self.budget_saved, rabbits=len(w.lives), stop_reason=w.done,
            rescue_threshold=w.c.RESCUE_THRESHOLD, rescue_size=w.c.RESCUE_SIZE,
            rescue_mutations=w.c.RESCUE_MUTATIONS,
            python=platform.python_version(), torch=str(torch.__version__), numpy=str(np.__version__),
        )
        if w.c.learning == "neat":
            summary.pop("rescue_mutations")
            summary["archived_networks"] = len(self.gallery)
            summary["neat"] = w.trainer.snapshot(w)
        return {"summary": summary, "csv": self.history.getvalue(), "gallery": self.gallery}


def export(path, state):
    """The checkpoint is authoritative. Rebuild both human-readable files on resume."""
    run = state["long_run"]
    summary = dict(run["summary"], counts=state["counts"], config=state["config"])
    for suffix, text in [(".json", json.dumps(summary, indent=2)), (".csv", run["csv"])]:
        dest = path.with_suffix(suffix)
        tmp = dest.with_suffix(suffix + ".tmp")
        try:
            tmp.write_text(text, encoding="utf8", newline="")
            tmp.replace(dest)
        except OSError as exc:
            print(f"Could not update {dest} ({exc}). Data saved in checkpoint.", flush=True)
