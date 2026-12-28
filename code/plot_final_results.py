"""Final figures and tables: RL (all seeds), evolution (when available) and the hand-coded rabbit.

    python plot_final_results.py

Nothing is trained or simulated. First copies new results from this computer's runs folder
(which Git ignores) to results/final/data (which Git keeps):
    runs/experiments/fox_penalty_val30/seed*/   RL, from run_experiment.py
    runs/comparison/forage/                     run_comparison_test.py --forage
    runs/comparison/evolution*/                 run_comparison_test.py CHECKPOINT --name evolution_1
Then draws everything found in results/final/data, so results from both of us end up in the
same figures. Writes PNGs and tables.md to results/final. Needs matplotlib.

Lines are means over trainings, small dots are the separate trainings (seeds).
"""

import argparse
import json
import shutil
import statistics
from pathlib import Path

import plot_results as style  # Shared look: fonts, grid, colors
from plot_results import INK, MUTED, ORANGE, percent, plt, rolling, rows, save, test_mean

HERE = Path(__file__).parent
AQUA = "#00b894"
FOODS = (15, 30, 50, 70, 100)
TRAINED = (30, 50, 70)
LONG = "test_1800s"
LIMIT = 200
CARROT_LABEL = "Carrots (15 and 100 never trained on)"


def collect(source, target, patterns):
    """Copy result files, keeping their folders. Files that only exist in target stay."""
    for pattern in patterns:
        for path in sorted(source.glob(pattern)):
            copy = target / path.relative_to(source)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, copy)


def find_players(experiment, comparison):
    """name -> (color, line style, [one folder per training])."""
    players = {}
    rl = sorted(p.parent for p in experiment.glob("seed*/penalty/test"))
    if rl:
        players["RL"] = (ORANGE, "-", rl)
    evolution = sorted(p.parent for p in comparison.glob("evolution*/test"))
    if evolution:
        players["Evolution"] = (AQUA, "-", evolution)
    if (comparison / "forage" / "test").is_dir():
        players["Hand-coded rabbit"] = (MUTED, (0, (6, 4)), [comparison / "forage"])
    return players


def measures(folders, test, key):
    """{carrots: [one value per training]}, leaving out missing values."""
    found = {food: [] for food in FOODS}
    for folder in folders:
        for r in rows(folder / test / "test_summary.csv"):
            if r[key] != "":
                found[int(r["food"])].append(r[key])
    return {food: values for food, values in found.items() if values}


def average(name, trainings):
    return f"{name}, average of {len(trainings)} trainings" if len(trainings) > 1 else name


def by_carrots(ax, players, test, key, title):
    for name, (color, dash, folders) in players.items():
        data = measures(folders, test, key)
        if len(folders) > 1:
            for i, (food, values) in enumerate(data.items()):
                ax.plot([food] * len(values), values, "o", color=color, alpha=0.4, ms=5, mew=0,
                        label=None if i else f"{name}, each training")
        ax.plot(list(data), [statistics.mean(v) for v in data.values()], color=color, lw=2, ls=dash,
                marker="o" if dash == "-" else None, ms=7, mec="white", label=average(name, folders))
    ax.set(title=title, xlabel=CARROT_LABEL, xticks=FOODS, ylim=(0, None))


def training_figure(folders, out):
    fig, axes = plt.subplots(2, len(folders), figsize=(4.6 * len(folders), 7), sharex=True,
                             sharey="row", squeeze=False)
    top = 0
    for col, folder in enumerate(folders):
        runs, val = rows(folder / "runs.csv"), rows(folder / "validation.csv")
        x, vx = [r["run"] for r in runs], [v["after_run"] for v in val]
        scores = [r["direct_offspring_per_founder"] for r in runs]
        caught = [r["caught"] / (r["start_rabbits"] + r["births"]) for r in runs]
        for ax, values, val_key, test_key in (
                (axes[0, col], scores, "mean_direct_offspring_per_founder",
                 "offspring_per_founder_mean"),
                (axes[1, col], caught, "mean_caught_fraction", "caught_fraction_mean")):
            ax.plot(x, values, ".", color=ORANGE, alpha=0.3, ms=6, label="Training, each run")
            ax.plot(x, rolling(values), color=ORANGE, lw=2, label="Training, mean of last 10 runs")
            ax.plot(vx, [v[val_key] for v in val], color=INK, lw=1.2, marker="o", ms=6.5,
                    mec="white", label=f"Validation ({val[0]['runs']:.0f} games)")
            tested = test_mean(folder, test_key)
            ax.plot([95], [tested], "D", color=INK, mfc=ORANGE, ms=10, mew=1.4,
                    label="Test of the best model (30 games)")
            ax.annotate(f"{tested:.2f}" if ax is axes[0, col] else f"{tested:.0%}", (95, tested),
                        (9, 0), textcoords="offset points", va="center", weight="bold")
        best = max(val, key=lambda v: v["mean_direct_offspring_per_founder"])
        score = best["mean_direct_offspring_per_founder"]
        axes[0, col].annotate("best, saved", (best["after_run"], score), (0, 9),
                              textcoords="offset points", ha="center", color=MUTED)
        axes[0, col].set_title(f"{folder.parent.name.replace('seed', 'Seed ')}: offspring per starting rabbit")
        axes[1, col].set(title="Share of rabbits caught", xlabel="Training run with foxes")
        top = max(top, score, *scores)
    axes[0, 0].set(ylim=(0, top * 1.4), xlim=(0, 112), xticks=range(0, 101, 20))
    percent(axes[1, 0])
    axes[0, 0].legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(h_pad=2, w_pad=2)
    save(fig, out, "1_rl_training.png")


def evolution_figure(folders, out):
    folders = [f for f in folders if rows(f / "training_history.csv")]
    if not folders:
        return
    panels = (("rabbits", "Living rabbits"), ("mean_lifespan", "Mean life of the last 100 caught (s)"),
              ("births", "Births per minute"), ("rescue_births", "Rescue births per minute"),
              ("foxes", "Foxes"), ("carrots", "Carrots"))
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7), sharex=True)
    for folder in folders:
        history = rows(folder / "training_history.csv")
        for ax, (key, title) in zip(axes.flat, panels):
            points = [(r["minute"] / 60, r[key]) for r in history if r[key] != ""]
            if key in ("births", "rescue_births"):  # Saved as running totals
                points = [(b[0], b[1] - a[1]) for a, b in zip(points, points[1:])]
                points = list(zip([p[0] for p in points], rolling([p[1] for p in points])))
            ax.plot(*zip(*points), color=AQUA, lw=1.5, alpha=1 if len(folders) == 1 else 0.6)
            ax.set(title=title, ylim=(0, None))
    for ax in axes[1]:
        ax.set_xlabel("Simulated hours")
    fig.tight_layout(h_pad=2, w_pad=2)
    save(fig, out, "2_evolution_training.png")


def short_figure(players, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    by_carrots(axes[0], players, "test", "offspring_per_founder_mean",
               "Offspring per starting rabbit (higher is better)")
    by_carrots(axes[1], players, "test", "caught_fraction_mean",
               "Share of rabbits caught (lower is better)")
    by_carrots(axes[2], players, "test", "life_expectancy",
               "Life expectancy, seconds (higher is better)")
    percent(axes[1])
    axes[0].legend(loc="upper left")
    fig.tight_layout(w_pad=2.5)
    save(fig, out, "3_short_test.png")


def population(folder):
    """{carrots: (minutes, mean rabbits over the games)}. A game that died out stays at 0."""
    games = {}
    for r in rows(folder / LONG / "population.csv"):
        games.setdefault(int(r["food"]), {}).setdefault(r["seed"], {})[r["seconds"]] = r["rabbits"]
    result = {}
    for food, runs in games.items():
        times = sorted(set().union(*runs.values()))
        result[food] = ([t / 60 for t in times],
                        [statistics.mean(g.get(t, 0) for g in runs.values()) for t in times])
    return result


def population_figure(players, out):
    fig, axes = plt.subplots(1, 5, figsize=(16, 4), sharey=True)
    for name, (color, _, folders) in players.items():
        curves = [c for c in map(population, folders) if c]
        if not curves:
            continue
        for ax, food in zip(axes, FOODS):
            if len(curves) > 1:
                for i, c in enumerate(curves):
                    ax.plot(*c[food], color=color, lw=1, alpha=0.4,
                            label=None if i else f"{name}, each training")
            mean = [statistics.mean(v) for v in zip(*(c[food][1] for c in curves))]
            ax.plot(curves[0][food][0][:len(mean)], mean, color=color, lw=2.2,
                    label=average(name, curves))
    for ax, food in zip(axes, FOODS):
        ax.axhline(LIMIT, color=INK, lw=1, ls=":")
        ax.set(title=f"{food} carrots", xlabel="Minutes", xlim=(0, 30), ylim=(0, 290),
               xticks=(0, 10, 20, 30))
    axes[0].set_ylabel("Living rabbits")
    axes[0].annotate("limit: 200 rabbits", (29.5, LIMIT), (0, 3), textcoords="offset points",
                     ha="right", fontsize=8.5, color=MUTED)
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "4_long_test_over_time.png")


def long_figure(players, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    by_carrots(axes[0], players, LONG, "survivors_mean", "Rabbits alive after 30 minutes")
    axes[0].axhline(LIMIT, color=INK, lw=1, ls=":")
    axes[0].set_ylim(0, 270)
    axes[0].annotate("limit: 200 rabbits", (15, LIMIT), (0, 4), textcoords="offset points",
                     fontsize=8.5, color=MUTED)
    by_carrots(axes[1], players, LONG, "life_expectancy", "Life expectancy, seconds")
    axes[0].legend(loc="lower right")
    fig.tight_layout(w_pad=3)
    save(fig, out, "5_long_test.png")


def cell(values, form):
    if not values:
        return "–"
    text = form(statistics.mean(values))
    return text + (f" ± {form(statistics.stdev(values))}" if len(values) > 1 else "")


def table(header, lines):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
                      *("| " + " | ".join(line) + " |" for line in lines)])


def test_table(players, test, columns):
    lines = []
    for food in FOODS:
        for name, (_, _, folders) in players.items():
            full = measures(folders, test, "limit_fraction_mean").get(food, [0])
            mark = " †" if statistics.mean(full) > 0.10 else ""
            lines.append([str(food), name + mark,
                          *(cell(measures(folders, test, key).get(food, []), form)
                            for _, key, form in columns)])
    return table(["Carrots", "Rabbits", *(title for title, _, _ in columns)], lines)


def training_table(players):
    lines = []
    for folder in players.get("RL", (0, 0, []))[2]:
        easy, final = rows(folder.parent / "no_foxes" / "runs.csv"), rows(folder / "runs.csv")
        info = json.loads((folder / "training_info.json").read_text())
        played = easy + final
        lines.append([f"RL, {folder.parent.name.replace('seed', 'seed ')}",
                      f"{len(easy)} + {len(final)} runs",
                      f"{sum(r['seconds'] for r in played) / 3600:.2f}",
                      f"{sum(r['decisions'] for r in played) / 1e6:.2f}M",
                      f"{sum(r['cpu_seconds'] for r in played) / 60:.0f} min",
                      f"{info['best_validation']['mean_direct_offspring_per_founder']:.3f}, "
                      f"run {info['best_validation']['after_run']}", info["stop_reason"]])
    for folder in players.get("Evolution", (0, 0, []))[2]:
        info = json.loads((folder / "info.json").read_text())
        lines.append([folder.name.replace("_", " "), "1 continuous run",
                      f"{info['simulated_seconds'] / 3600:.2f}", f"{info['decisions'] / 1e6:.2f}M",
                      "not recorded", "–", f"{info['rescue_births']} rescue births"])
    return table(["Training", "Length", "Simulated hours", "Decisions", "CPU time (without validation)",
                  "Best validation", "Ended by / extra help"], lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Final figures and tables")
    p.add_argument("--experiment", default=str(HERE / "runs" / "experiments" / "fox_penalty_val30"))
    p.add_argument("--comparison", default=str(HERE / "runs" / "comparison"))
    p.add_argument("--out", default=str(HERE.parent / "results" / "final"))
    args = p.parse_args(argv)
    out = Path(args.out)
    rl, comparison = out / "data" / "rl", out / "data" / "comparison"
    tests = ("test/test_*.*", f"{LONG}/test_*.*", f"{LONG}/population.csv")
    collect(Path(args.experiment), rl, [
        "experiment.json", *(f"seed*/no_foxes/{f}" for f in ("runs.csv", "training_info.json")),
        *(f"seed*/penalty/{f}" for f in ("runs.csv", "validation.csv", "training_info.json",
                                         "config.json", "model_best.pt", *tests))])
    collect(Path(args.comparison), comparison,
            [f"*/{f}" for f in ("info.json", "training_history.csv", *tests)])
    players = find_players(rl, comparison)
    if "RL" not in players:
        raise SystemExit(f"No tested RL trainings in {args.experiment} or {rl}")
    training_figure(players["RL"][2], out)
    if "Evolution" in players:
        evolution_figure(players["Evolution"][2], out)
    else:
        print("No evolution results yet: figures show RL and the hand-coded rabbit")
    short_figure(players, out)
    population_figure(players, out)
    long_figure(players, out)

    two, share, whole = "{:.2f}".format, "{:.0%}".format, "{:.0f}".format
    common = [("Share caught", "caught_fraction_mean", share),
              ("Life expectancy (s)", "life_expectancy", whole)]
    offspring = ("Offspring per starting rabbit", "offspring_per_founder_mean", two)
    carrots = ("Carrots eaten per starting rabbit", "carrots_per_founder_mean", two)
    text = "\n\n".join([
        "## Training", training_table(players),
        "## Short test (120 s, 10 games per carrot count)",
        test_table(players, "test", [offspring, carrots, *common,
                                     ("Alive at end", "survivors_mean", whole)]),
        "## Long test (1800 s, 5 games per carrot count)",
        test_table(players, LONG, [("Alive at end", "survivors_mean", whole),
                                   ("Games died out", "extinct_runs", two), common[1], offspring,
                                   ("Time at the 200 limit", "limit_fraction_mean", share)]),
        "Mean ± standard deviation between trainings (seeds). † = at the 200-rabbit limit more than "
        "10% of the time, so births were held back."])
    (out / "tables.md").write_text(text + "\n", encoding="utf-8")
    print(f"Saved {out / 'tables.md'}")


if __name__ == "__main__":
    main()
