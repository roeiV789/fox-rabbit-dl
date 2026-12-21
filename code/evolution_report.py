"""Self-contained HTML report. Times are simulated, not wall-clock time."""
from functools import lru_cache
from math import floor, log10


def series(log):
    """Return end minute, mean lifespan, natural births and rescue children."""
    return [(int(b[0] // 60), b[3], b[1] - a[1], b[2] - a[2])
            for a, b in zip(log.minutes, log.minutes[1:]) if b[0] - a[0] == 60]


def scale(maximum):
    # Use a readable integer tick step even for low-count minutes.
    unit = 10 ** floor(log10(max(1, maximum / 4)))
    return 4 * next(n * unit for n in (1, 2, 2.5, 5, 10) if n * unit >= maximum / 4 and n * unit >= 1)


def plot(rows, column, title, unit, color, goal, total, subtitle):
    current, image = graph(rows, column)
    change = ""
    if len(rows) >= 20 and all(r[column] is not None for r in rows[-20:]):
        recent = sum(r[column] for r in rows[-10:]) / 10
        previous = sum(r[column] for r in rows[-20:-10]) / 10
        delta = recent - previous
        style = "good" if (delta < 0 if column == 3 else column < 3 and delta > 0) else "neutral"
        change = (f'<p class="{style}">10-min mean {recent:.1f} {unit} '
                  f'({delta:+.1f} vs previous 10 min)</p>')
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


@lru_cache(maxsize=6)
def graph(rows, column):
    # The report refreshes every second, but complete buckets change once a minute.
    data = [(r[0], r[column]) for r in rows if r[column] is not None]
    current = "--" if not data or rows[-1][column] is None else (f"{data[-1][1]:.1f}" if column == 1 else str(data[-1][1]))
    top = scale(max((v for _, v in data), default=0))
    n = max(1, len(rows))
    start = rows[0][0] - 1 if rows else 0
    width = 924 / n

    def x(minute):
        return 54 + (minute - start - 0.5) * width

    def y(value):
        return 146 - 128 * value / top

    svg = []
    for i in range(5):
        value = top * i / 4
        svg.append(f'<path class="grid" d="M54 {y(value)}H978"/>'
                   f'<text x="44" y="{y(value)+4}" text-anchor="end">{value:g}</text>')
    if rows:
        for j in sorted({round(i * n / min(8, n)) for i in range(min(8, n) + 1)}):
            svg.append(f'<text x="{54+j*width:.2f}" y="168" text-anchor="middle">{start+j}</text>')
    if not data:
        message = "Waiting for a completed minute" if not rows or column >= 4 else "Waiting for the first capture"
        svg.append(f'<text x="516" y="82" text-anchor="middle">{message}</text>')
    else:
        if column not in (2, 3):
            line = data
        else:
            # Count individual rabbits. Five rescue children count as five, not one.
            line = []
            for i, (m, v) in enumerate(data):
                w = min(48, width * 0.8)
                if v:
                    svg.append(f'<rect class="bar" x="{x(m)-w/2:.2f}" y="{y(v):.2f}" '
                               f'width="{w:.2f}" height="{146-y(v):.2f}" rx="0.7"/>')
                if i >= 9:
                    line.append((m, sum(b for _, b in data[i-9:i+1]) / 10))
        if line:
            segment = []
            for m, v in line:
                if segment and m != segment[-1][0] + 1:
                    svg.append(trace(segment))
                    segment = []
                segment.append((m, x(m), y(v)))
            svg.append(trace(segment))
        for m, v in data:
            label = f"{v:.2f} s" if column == 1 else f"{v} " + {5: "foxes", 6: "carrots"}.get(column, "rabbits")
            svg.append(f'<rect class="hit" x="{x(m)-width/2:.2f}" y="14" width="{width:.2f}" '
                       f'height="133"><title>Minute {m} | {label}</title></rect>')
    return current, "".join(svg)


def render(world):
    log = world.log
    rows = tuple((*r, *log.environment.get(r[0], (None, None, None))) for r in series(log))
    latest = rows[-1][0] if rows else None
    window = (f"Minutes {rows[0][0]} &ndash; {latest}" if rows else "No complete minutes yet")
    life = f"{log.life_curve[-1][1]:.1f} s now" if log.life_curve else "No captures yet"
    counts = "Bars show individual rabbits per minute. The line shows the trailing 10-minute mean."
    panels = [
        plot(rows, 1, "Mean lifespan", "s", "#08745e", "Higher is better", life,
             "Mean age at capture across the last 100 completed lives, or all captures so far if fewer."),
        plot(rows, 2, "Natural births", "/ min", "#275fba", "Higher is better",
             f"{log.births:,} born in total", counts),
        plot(rows, 3, "Rabbits added by rescue", "/ min", "#b14b1b", "Lower is better",
             f"{log.rescue_births:,} added in total", counts),
        plot(rows, 4, "Living rabbits", "rabbits", "#6947a4", "Population",
             f"{len(world.lives)} now", "Living rabbits at minute end, including offspring from rescues."),
        plot(rows, 5, "Foxes", "foxes", "#ac473c", "Predators",
             f"{len(world.sim.foxes)} now", "Foxes at minute end. Blank periods have no historical record."),
        plot(rows, 6, "Carrot supply", "carrots", "#91720d", "Food",
             f"{len(world.sim.food)} on field now", "Configured total at minute end, including carrots awaiting respawn. Blank periods have no record."),
    ]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="3"><title>Meadow Lab | Evolution</title>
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
@media(max-width:650px){{body{{padding:6px}}section{{padding:10px}}small{{display:block;margin:0}}h2{{font-size:16px}}}}
</style></head><body>
<header class="row"><div><h1>Evolution progress</h1><p>{window} &middot; Values for the latest complete minute</p></div>
<div class="value">{len(world.lives)} <span>alive</span><p>{log.caught:,} caught &middot; {len(world.sim.foxes)} foxes</p></div></header>
{''.join(panels)}
<footer><b>Simulation time (minutes)</b><p>Updated at {world.time:g} simulated seconds.
Totals include the current minute. Hover over a minute for details.</p></footer></body></html>"""

