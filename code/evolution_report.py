"""Self-contained HTML report. Times are simulated, not wall-clock time."""
from math import floor, log10


def series(log, *, last=None):
    """Return end minute, mean lifespan, natural births and rescue children."""
    minutes = log.minutes if last is None else log.minutes[-(last + 1):]
    return [(int(b[0] // 60), b[3], b[1] - a[1], b[2] - a[2])
            for a, b in zip(minutes, minutes[1:]) if b[0] - a[0] == 60]


def scale(maximum):
    # Use a readable integer tick step even for low-count minutes.
    unit = 10 ** floor(log10(max(1, maximum / 4)))
    return 4 * next(n * unit for n in (1, 2, 2.5, 5, 10) if n * unit >= maximum / 4 and n * unit >= 1)


def time_x(minute, end):
    return 54 + (924 * minute / end if end else 0)


def time_axis(end, offset=0):
    """Use the same elapsed-time axis for every metric, including legacy gaps."""
    ticks = [0]
    if end:
        # Keep round ticks fixed as the live endpoint moves between them.
        unit = 10 ** floor(log10(end / 8))
        step = next(k * unit for k in (1, 2, 2.5, 5, 10) if k * unit >= end / 8)
        ticks.extend(i * step for i in range(1, 9) if i * step < end * 0.91)
        ticks.append(end)
    labels = []
    for minute in ticks:
        label = f"{minute + offset:.3f}".rstrip("0").rstrip(".")
        anchor = "end" if len(label) > 5 and minute == end else "middle"
        labels.append(f'<text x="{time_x(minute, end):.2f}" y="168" text-anchor="{anchor}">{label}</text>')
    return "".join(labels)


def plot(rows, column, title, unit, color, goal, total, subtitle):
    current, image = graph(rows, column, unit)
    change = ""
    complete = rows[1:] if rows[0][0] == 0 else rows
    if complete and complete[-1][0] % 1:
        complete = complete[:-1]
    if len(complete) >= 20 and all(r[column] is not None for r in complete[-20:]):
        recent = sum(r[column] for r in complete[-10:]) / 10
        previous = sum(r[column] for r in complete[-20:-10]) / 10
        delta = recent - previous
        style = "good" if (delta < 0 if column == 3 else column < 3 and delta > 0) else "neutral"
        change = (f'<p class="{style}">10-min mean {recent:.1f} {unit} '
                  f'({delta:+.1f} vs previous 10 min)</p>')
    if column in (2, 3) and rows[-1][0] % 1:
        unit = "so far"
    return f"""<section style="--accent:{color}">
    <div class="row"><div><h2>{title} <small>{goal}</small></h2><p>{subtitle}</p>{change}</div>
    <div class="value">{current} <span>{unit}</span><p>{total}</p></div></div>
    <svg viewBox="0 0 1000 178" role="img" aria-label="{title} by simulation minute">
    {image}</svg></section>"""


def trace(segment):
    coords = " ".join(f"{x:.2f},{y:.2f}" for _, x, y in segment)
    _, x, y = segment[-1]
    return (f'<polyline points="{coords}" fill="none" stroke="currentColor" '
            'stroke-width="2.5" stroke-linejoin="round"/>'
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.4" fill="currentColor"/>')


def graph(rows, column, unit=""):
    offset = max(0, rows[0][0] - 1)
    end = rows[-1][0] - offset
    data = [(r[0], r[column]) for r in rows if r[column] is not None]
    latest = rows[-1][column]
    current = "--" if latest is None else (f"{latest:.1f}" if column == 1 else str(latest))
    top = scale(max((v for _, v in data), default=0))

    def y(value):
        return 146 - 128 * value / top

    svg = [time_axis(end, offset)]
    for i in range(5):
        value = top * i / 4
        svg.append(f'<path class="grid" d="M54 {y(value)}H978"/>'
                   f'<text x="44" y="{y(value)+4}" text-anchor="end">{value:g}</text>')
    if not data:
        message = "Waiting for the first capture" if column == 1 else "Waiting for measurements"
        svg.append(f'<text x="516" y="82" text-anchor="middle">{message}</text>')

    segment = []
    hits = []
    for i, (m, v) in enumerate(data):
        x = time_x(m - offset, end)
        start = int(m) if m % 1 else max(0, m - 1)
        left = time_x(start - offset, end)
        width = x - left
        label = f"{v:.2f} s" if column == 1 else f"{v} " + ("rabbits" if column in (2, 3) else unit)
        when = f"Live at {m:.3f} min" if m % 1 else f"Minute {m}"
        if width:
            hits.append(f'<rect class="hit" x="{left:.2f}" y="14" width="{width:.2f}" '
                        f'height="133"><title>{when} | {label}</title></rect>')
        if column in (2, 3):
            # The live bar covers just the elapsed part of the current minute.
            if v and width:
                w = min(48, width * 0.8)
                svg.append(f'<rect class="bar" x="{x-(width+w)/2:.2f}" y="{y(v):.2f}" '
                           f'width="{w:.2f}" height="{146-y(v):.2f}" rx="0.7"/>')
            if m % 1 or i < 9 or data[i-9][0] != m - 9:
                continue
            v = sum(b for _, b in data[i-9:i+1]) / 10
        if segment and segment[-1][0] != start:
            svg.append(trace(segment))
            segment = []
        segment.append((m, x, y(v)))
    if segment:
        svg.append(trace(segment))
    return current, "".join(svg + hits)


def timeline(world):
    """Retain true minute timestamps, even if an older checkpoint lost its prefix."""
    log = world.log
    end = world.time / 60
    rows = [(0, None, None, None, *log.environment.get(0, (None, None, None)))]
    rows.extend((*r, *log.environment.get(r[0], (None, None, None))) for r in series(log))
    live = (len(world.lives), len(world.sim.foxes), world.c.food)
    if end > rows[-1][0]:
        previous = log.minutes[-1] if log.minutes else None
        births = rescues = None
        if previous and previous[0] == int(end) * 60 and end % 1:
            births, rescues = log.births - previous[1], log.rescue_births - previous[2]
        life = log.life_curve[-1][1] if log.life_curve else None
        rows.append((end, life, births, rescues, *live))
    else:
        rows[-1] = (*rows[-1][:4], *live)
    return tuple(rows)


def render(world, *, live=True):
    if getattr(world, "long_run", None):
        return world.long_run.report(world, live)
    log = world.log
    rows = timeline(world)
    end = world.time / 60
    title = "Evolution"
    if world.c.learning == "neat":
        from neat_report import METRICS, network_panel, species_panel

        title = "Asexual NEAT"
        history = world.trainer.minutes.copy()
        if world.lives and (end % 1 or end not in history):
            history[end] = world.trainer.snapshot(world)
        rows = tuple((*r, *(history.get(r[0], {}).get(key) for key in METRICS)) for r in rows)
    window = f"{max(0, rows[0][0] - 1)} &ndash; {round(end, 3):g} simulated minutes"
    if not log.minutes or log.minutes[0][0] > 0:
        window += " &middot; Earlier samples unavailable in this checkpoint"
    life = f"{log.life_curve[-1][1]:.1f} s now" if log.life_curve else "No captures yet"
    counts = "Bars include the current partial minute. The line averages ten completed minutes."
    panels = [
        plot(rows, 1, "Mean lifespan", "s", "#08745e", "Higher is better", life,
             "Mean age at capture across the last 100 completed lives, or all captures so far if fewer."),
        plot(rows, 2, "Natural births", "/ min", "#275fba", "Higher is better",
             f"{log.births:,} born in total", counts),
        plot(rows, 3, "Rabbits added by rescue", "/ min", "#b14b1b", "Lower is better",
             f"{log.rescue_births:,} added in total", counts),
        plot(rows, 4, "Living rabbits", "rabbits", "#6947a4", "Population",
             f"{len(world.lives)} now", "Living rabbits at each sample, including offspring from rescues."),
        plot(rows, 5, "Foxes", "foxes", "#ac473c", "Predators",
             f"{len(world.sim.foxes)} now", "Foxes at each sample. Blank periods have no historical record."),
        plot(rows, 6, "Carrot supply", "carrots", "#91720d", "Food",
             f"{len(world.sim.food)} on field now", "Configured total at minute end, including carrots awaiting respawn. Blank periods have no record."),
    ]
    if world.c.learning == "neat":
        if world.lives:
            panels.insert(0, network_panel(world))
        panels.append(species_panel(history, end))
        for column, (name, unit, color, description) in enumerate(METRICS.values(), start=7):
            panels.append(plot(rows, column, name, unit, color, "NEAT", "", description))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Meadow Lab | {title}</title>
<style>
*{{box-sizing:border-box}} body{{background:#f1f5f2;color:#173b32;font:15px 'Segoe UI',sans-serif;
max-width:1120px;padding:18px;margin:auto;font-variant-numeric:tabular-nums}}
.row{{display:flex;align-items:center;justify-content:space-between;gap:12px}}
h1,h2,p{{margin:0}} h1{{font-size:26px}} h2{{font-size:19px}} p,span{{font-size:13px;color:#536c65;font-weight:400}}
.good,.neutral{{font-weight:600;margin-top:3px}}.good{{color:#127059}}
section{{background:white;border:1px solid #dbe6e0;border-radius:14px;margin:12px 0;padding:14px 20px 6px}}
small{{font-size:12px;color:var(--accent);margin-left:8px}}.value{{color:var(--accent);font-size:24px;
font-weight:650;text-align:right;white-space:nowrap}}svg{{width:100%;display:block;color:var(--accent)}}
text{{fill:#516b62;font:13px 'Segoe UI',sans-serif}}.grid{{stroke:#e4ebe7}}.bar{{fill:currentColor;opacity:.44}}
.hit{{fill:transparent}}.hit:hover{{fill:currentColor;opacity:.12}}footer{{text-align:center}}
select,button{{color:#173b32;font:inherit;background:#fff;border:1px solid #a7bdb6;border-radius:7px;padding:6px;max-width:100%}}
button,select,label{{cursor:pointer}}input{{accent-color:#08745e}}
.controls{{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:12px 0;font-size:14px}}
#network path:hover{{opacity:1;stroke-width:4}}#network circle{{cursor:pointer}}
@media(max-width:650px){{body{{padding:6px}}section{{padding:10px}}small{{display:block;margin:0}}h2{{font-size:16px}}}}
</style></head><body>
<header class="row"><div><h1>{title} progress</h1><p>{window} &middot; {'Live report' if live else 'Snapshot'}</p></div>
<div class="value">{len(world.lives)} <span>alive</span><p>{log.caught:,} caught &middot; {len(world.sim.foxes)} foxes</p></div></header>
<div class="controls"><label><input id="live" type="checkbox" {'checked' if live else ''}> Refresh every 3 seconds</label>
<span>Pause to inspect a snapshot. Chart times are in minutes.</span></div>
{''.join(panels)}
<footer><b>Simulation time (minutes)</b><p>Updated at {world.time:g} simulated seconds.
Totals include the current minute. Hover over a minute for details.</p></footer>
<script>
setInterval(() => {{
    if (document.getElementById('live').checked && !document.hidden) location.reload();
}}, 3000);
</script></body></html>"""

