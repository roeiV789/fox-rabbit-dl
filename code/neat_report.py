"""SVG panels for the live asexual NEAT report."""
import json
from collections import Counter

from animals import RABBIT_TURNS
from evolution_report import time_axis, time_x
from neat_species import fitness

INPUT_LABELS = [f"{target} {feature}" for target in ("Food", "Rabbit", "Fox")
                for feature in ("sin", "cos", "distance", "visible")] + ["Birth progress"]


def network_record(world, life):
    genome = world.trainer.genomes[life.uid]
    return dict(uid=life.uid, species=world.trainer.species.members[life.uid],
                generation=life.generation, parent=life.parent,
                fitness=round(fitness(life, world.time), 2), hidden=genome.hidden_order(),
                biases=dict(genome.biases),
                edges=[(g.source, g.target, g.weight, int(g.enabled)) for g in genome.genes.values()])


def representatives(world):
    """Sample two complementary views without changing the population or its RNGs."""
    lives = world.lives.values()
    best = max(lives, key=lambda life: (fitness(life, world.time), -life.uid))
    largest = max(lives, key=lambda life: (len(world.trainer.genomes[life.uid].biases),
                                           fitness(life, world.time), -life.uid))
    minute = int(world.time // 60)
    choices = [("Best fitness", best)]
    if largest is not best:
        choices.append(("Most hidden nodes", largest))
    return {f"m{minute}_{life.uid}": dict(network_record(world, life), minute=minute, role=role)
            for role, life in choices}


METRICS = {
    "hidden": ("Mean hidden neurons", "nodes", "#275fba", "Average hidden nodes per living rabbit."),
    "largest": ("Largest network", "hidden nodes", "#6947a4", "Maximum hidden nodes in a living network."),
    "connections": ("Mean enabled connections", "edges", "#08745e", "Only active genes count."),
    "species": ("Living species", "species", "#91720d", "Compatibility groups with at least one survivor."),
    "mean": ("Mean fitness", "points", "#08745e", "Three points per natural birth, one per carrot and 0.01 per second alive."),
    "best": ("Best fitness", "points", "#275fba", "Highest fitness among living rabbits at minute end."),
    "mutations": ("Structural mutations", "changes", "#ac473c", "Successful splits, added connections and toggles during the minute."),
    "inference": ("Inference per decision", "µs", "#6947a4", "Mean wall time for network evaluation and turn selection during the minute."),
}


def network_panel(world, gallery=None):
    """Send compact graph data once, then draw only the selected rabbit locally."""
    t = world.trainer
    leader = max(world.lives.values(), key=lambda v: (fitness(v, world.time), -v.uid))
    rabbits = {}
    options = []
    for life in world.lives.values():
        uid = life.uid
        rabbits[uid] = r = network_record(world, life)
        sid, score, hidden = r["species"], r["fitness"], r["hidden"]
        options.append(f'<option value="{uid}">#{uid} · Species {sid} · {len(hidden)} hidden · {score:.2f} fitness</option>')
    archive = ""
    if gallery:
        rabbits.update(gallery)
        entries = [f'<option value="{key}">Min {r["minute"]} · {r["role"]} · #{r["uid"]} · '
                   f'{len(r["hidden"])} hidden</option>' for key, r in gallery.items()]
        archive = '<optgroup label="Network history">' + ''.join(entries) + '</optgroup>'
    data = json.dumps(dict(leader=leader.uid, inputs=INPUT_LABELS, turns=RABBIT_TURNS, rabbits=rabbits),
                      separators=(",", ":"), allow_nan=False)
    return f"""<section style="--accent:#08745e">
    <div class="row"><div><h2>Rabbit neural network <small id="identity"></small></h2>
    <p id="lineage"></p></div><div class="value"><b id="score"></b> <span>fitness</span>
    <p>{len(t.species.representatives)} living species</p></div></div>
    <div class="controls">
    <label for="rabbit">Network</label>
    <select id="rabbit"><option value="best">Best living network</option>{archive}
    <optgroup label="Living rabbits">{''.join(options)}</optgroup></select>
    <button type="button" id="previous" aria-label="Previous rabbit">←</button>
    <button type="button" id="next" aria-label="Next rabbit">→</button>
    <label><input type="checkbox" id="disabled"> Show disabled connections</label>
    <button type="button" id="reset">All connections</button></div>
    <p id="notice" role="status"></p>
    <svg id="network" viewBox="0 0 1000 336" role="img" aria-label="Selected rabbit neural network"></svg>
    <noscript>Enable JavaScript to inspect individual networks.</noscript>
    <p>Green lines show positive weights and orange lines show negative weights. Dashed lines are disabled.
    Purple neurons use tanh. Click a node to isolate its connections or hover over an edge for its weight.</p>
    <script id="genomes" type="application/json">{data}</script>
    <script>{NETWORK_SCRIPT}</script></section>"""


NETWORK_SCRIPT = r"""
(() => {
    const el = id => document.getElementById(id);
    const {leader, inputs, turns, rabbits} = JSON.parse(el('genomes').textContent);
    const picker = el('rabbit'), disabled = el('disabled'), svg = el('network');
    const state = new URLSearchParams(location.hash.slice(1));
    const requested = state.get('rabbit');
    if (requested && Object.hasOwn(rabbits, requested)) picker.value = requested;
    else if (requested && requested !== 'best') {
        el('notice').textContent = 'Rabbit #' + requested + ' is no longer alive. Showing the leader.';
    }
    disabled.checked = state.has('disabled');
    let focus = null;

    function draw() {
        const r = rabbits[picker.value === 'best' ? leader : picker.value];
        const uid = r.uid;
        const enabled = r.edges.filter(edge => edge[3]);
        el('identity').textContent = 'Rabbit #' + uid + ' · Species ' + r.species +
            (r.minute === undefined ? ' · Living' : ' · Minute ' + r.minute + ' · ' + r.role);
        el('lineage').textContent = (r.parent ? 'Parent #' + r.parent : 'Founder') +
            ' · Generation ' + r.generation + ' · ' + r.hidden.length + (r.hidden.length === 1 ? ' hidden node · ' : ' hidden nodes · ') +
            enabled.length + ' enabled connections';
        el('score').textContent = r.fitness.toFixed(2);
        const layers = [inputs.map((_, i) => i)];
        const depth = new Map(layers[0].map(id => [id, 0]));
        // Hidden IDs arrive in topological order, including inactive connections.
        for (const id of r.hidden) {
            let d = 1;
            for (const [src, dst] of r.edges) if (dst === id) d = Math.max(d, depth.get(src) + 1);
            depth.set(id, d);
            (layers[d] ??= []).push(id);
        }
        layers.push(turns.map((_, i) => inputs.length + i));
        const height = 24 * (1 + Math.max(...layers.map(layer => layer.length)));
        svg.setAttribute('viewBox', '0 0 1000 ' + height);
        const pos = new Map(), nodes = [], links = [];
        layers.forEach((layer, d) => layer.forEach((id, j) => {
            const x = Math.round(160 + 700*d/(layers.length-1));
            const y = Math.round((j+1)*height/(layer.length+1));
            pos.set(id, [x,y]);
            let color = '#6947a4', detail = 'Hidden ' + id;
            if (d === 0) {
                color = '#08745e';
                detail = inputs[id];
                nodes.push(`<text x="${x-16}" y="${y+4}" text-anchor="end">${detail}</text>`);
            } else if (d === layers.length-1) {
                color = '#275fba';
                detail = turns[j] + '°';
                nodes.push(`<text x="${x+16}" y="${y+4}">${detail}</text>`);
            }
            if (d) detail += ' | bias ' + r.biases[id].toFixed(4);
            nodes.push(`<circle data-node="${id}" cx="${x}" cy="${y}" r="8" fill="${color}"
                stroke="${focus === id ? '#162e29' : 'white'}" stroke-width="3">
                <title>${id} · ${detail}</title></circle>`);
        }));
        for (const [src, dst, w, active] of r.edges) {
            if (!active && !disabled.checked) continue;
            if (focus !== null && src !== focus && dst !== focus) continue;
            const [x,y] = pos.get(src), [a,b] = pos.get(dst);
            const color = !active ? '#708080' : w >= 0 ? '#08745e' : '#cc5426';
            const prominent = focus !== null || !active || Math.max(src,dst) >= inputs.length + turns.length;
            links.push(`<path d="M${x} ${y}L${a} ${b}" stroke="${color}" opacity="${prominent ? .8 : .23}"
                stroke-width="${Math.min(5,.7+Math.abs(w)*2)}" stroke-dasharray="${active ? 'none' : '5 4'}">
                <title>${src} → ${dst} | weight ${w}${active ? '' : ' (disabled)'}</title></path>`);
        }
        svg.innerHTML = links.join('') + nodes.join('');
        el('reset').disabled = focus === null;
    }

    function select() {
        el('notice').textContent = '';
        focus = null;
        state.set('rabbit', picker.value);
        if (disabled.checked) state.set('disabled', '1');
        else state.delete('disabled');
        location.replace('#' + state.toString());
        draw();
    }
    function pause() { el('live').checked = false; }
    picker.onpointerdown = picker.onkeydown = pause;
    picker.onchange = disabled.onchange = () => { pause(); select(); };
    for (const [id, step] of [['previous', -1], ['next', 1]]) {
        el(id).onclick = () => {
            pause();
            const count = picker.options.length - 1;
            const current = picker.selectedIndex || Array.from(picker.options).findIndex(o => +o.value === leader);
            picker.selectedIndex = 1 + (current - 1 + step + count) % count;
            select();
        };
    }
    svg.onclick = event => {
        const node = event.target.closest('[data-node]');
        if (!node) return;
        pause();
        const id = Number(node.dataset.node);
        focus = focus === id ? null : id;
        draw();
    };
    el('reset').onclick = () => { focus = null; draw(); };
    draw();
})();
"""


def species_panel(history, end):
    rows = [(minute, record["population"]) for minute, record in history.items() if minute or not end]
    # Show the largest groups over the whole window with a consistent color per ID.
    counts = Counter()
    for _, population in rows:
        counts.update(population)
    colors = ("#08745e", "#275fba", "#db8c28", "#6947a4", "#ac473c", "#4096aa")
    groups = [(sid, color) for (sid, _), color in zip(counts.most_common(6), colors)]
    if len(counts) > len(groups):
        groups.append((None, "#bdc9c4"))
    legend = []
    bars = [time_axis(end)]
    if not rows:
        bars.append('<text x="516" y="82" text-anchor="middle">Waiting for a completed minute</text>')
    for sid, color in groups:
        name = f"Species {sid}" if sid is not None else "Other"
        legend.append(f'<span style="color:{color}">●</span> {name}')
    for minute, population in rows:
        sizes = dict(population)
        total = sum(sizes.values())
        y = 146
        start = int(minute) if minute % 1 else max(0, minute - 1)
        x = time_x(start, end)
        width = time_x(minute, end) - x if end else 3
        for sid, color in groups:
            size = sizes.pop(sid, 0) if sid is not None else sum(sizes.values())
            if size:
                h = 128 * size / total
                y -= h
                name = f"Species {sid}" if sid is not None else "Other"
                bars.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{h:.2f}" fill="{color}">'
                            f'<title>Minute {minute:g} | {name} | {size} of {total} rabbits</title></rect>')
    return f"""<section><h2>Population by species</h2>
    <p>Share of living rabbits by minute. Hover for counts. The six largest groups across the run are shown separately.</p>
    <p>{' &nbsp; '.join(legend)}</p><svg viewBox="0 0 1000 178" role="img" aria-label="Species proportions">
    {''.join(bars)}</svg></section>"""
