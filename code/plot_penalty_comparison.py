"""Figures comparing the penalty for being caught: -1 (main results) against -3.

    python plot_penalty_comparison.py

Nothing is trained or simulated. Copies the -3 results from runs/experiments/fox_penalty_3 and
the single no-penalty training from runs/experiments/fox_penalty to results/penalty/data, which
Git keeps, and reads the -1 results from results/final/data. Writes PNGs to results/penalty.

The -3 trainings played one long game per carrot count, so the long figures use only that same
game for every player. Needs matplotlib.
"""

import statistics
from pathlib import Path

import plot_results as style  # noqa: F401  Shared look
from plot_final_results import CARROT_LABEL, FOODS, LIMIT, LONG, average, collect
from plot_results import BLUE, INK, MUTED, ORANGE, percent, plt, rows, save

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
PURPLE = "#8e3fa8"
LONG_SEED = 2000


def score(folder, test, food, key, seed=None):
    """One training's score at one carrot count, from the separate games."""
    games = [r for r in rows(folder / test / "test_runs.csv")
             if r["food"] == food and seed in (None, r["seed"])]
    if key == "life_expectancy":  # 5 decisions per second
        return sum(g["rabbit_decisions"] for g in games) / 5 / sum(g["caught"] for g in games)
    return statistics.mean(g[key] for g in games)


def by_carrots(ax, players, test, key, title, seed=None):
    for name, (color, dash, folders) in players.items():
        data = [[score(f, test, food, key, seed) for f in folders] for food in FOODS]
        if len(folders) > 1:
            ax.plot([food for food in FOODS for _ in folders], [v for d in data for v in d], "o",
                    color=color, alpha=0.4, ms=5, mew=0, label=f"{name}, each training")
        ax.plot(FOODS, [statistics.mean(d) for d in data], color=color, lw=2, ls=dash,
                marker="o" if dash == "-" else None, ms=7, mec="white", label=average(name, folders))
    ax.set(title=title, xlabel=CARROT_LABEL, xticks=FOODS, ylim=(0, None))


def legend_below(fig, ax, columns):
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncols=columns, fontsize=9.5)


def training_figure(players, out):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for name, (color, _, folders) in players.items():
        for i, folder in enumerate(folders):
            val = rows(folder / "validation.csv")
            best = max(val, key=lambda v: v["mean_direct_offspring_per_founder"])
            for ax, key in zip(axes, ("mean_caught_fraction", "mean_direct_offspring_per_founder")):
                ax.plot([v["after_run"] for v in val], [v[key] for v in val], color=color, lw=1.8,
                        alpha=0.75, label=None if i else f"{name}, each training")
                ax.plot(best["after_run"], best[key], "o", color=color, ms=9, mec="white",
                        label=None if i else f"{name}, saved version")
    axes[0].set(title="Share of rabbits caught (lower is better)", xlabel="Training run with foxes")
    axes[1].set(title="Offspring per starting rabbit (higher is better)",
                xlabel="Training run with foxes", ylim=(0, None))
    percent(axes[0])
    legend_below(fig, axes[0], 4)
    fig.tight_layout(w_pad=3, rect=(0, 0.08, 1, 1))
    save(fig, out, "1_during_training.png")


def short_figure(players, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    by_carrots(axes[0], players, "test", "direct_offspring_per_founder",
               "Offspring per starting rabbit (higher is better)")
    by_carrots(axes[1], players, "test", "caught_fraction", "Share of rabbits caught (lower is better)")
    by_carrots(axes[2], players, "test", "life_expectancy",
               "Life expectancy, seconds (higher is better)")
    percent(axes[1])
    legend_below(fig, axes[0], 3)
    fig.tight_layout(w_pad=2.5, rect=(0, 0.12, 1, 1))
    save(fig, out, "2_short_test.png")


def over_time_figure(players, out):
    fig, axes = plt.subplots(1, 5, figsize=(16, 4.6), sharey=True)
    for name, (color, _, folders) in players.items():
        for ax, food in zip(axes, FOODS):
            curves = []
            for i, folder in enumerate(folders):
                game = [(r["seconds"] / 60, r["rabbits"]) for r in rows(folder / LONG / "population.csv")
                        if r["food"] == food and r["seed"] == LONG_SEED]
                curves.append([n for _, n in game])
                if len(folders) > 1:
                    ax.plot(*zip(*game), color=color, lw=1, alpha=0.4,
                            label=None if i else f"{name}, each training")
            ax.plot([t for t, _ in game], [statistics.mean(c) for c in zip(*curves)], color=color,
                    lw=2.2, label=average(name, folders))
    for ax, food in zip(axes, FOODS):
        ax.axhline(LIMIT, color=INK, lw=1, ls=":")
        ax.set(title=f"{food} carrots", xlabel="Minutes", xlim=(0, 30), ylim=(0, 220),
               xticks=(0, 10, 20, 30))
    axes[0].set_ylabel("Living rabbits")
    axes[0].annotate("limit: 200 rabbits", (0.7, LIMIT), (0, 3), textcoords="offset points",
                     fontsize=8.5, color=MUTED)
    legend_below(fig, axes[0], 5)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.08, 1, 1))
    save(fig, out, "3_long_test_over_time.png")


def long_figure(players, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    by_carrots(axes[0], players, LONG, "survivors", "Rabbits alive after 30 minutes", LONG_SEED)
    axes[0].axhline(LIMIT, color=INK, lw=1, ls=":")
    axes[0].set_ylim(0, 220)
    axes[0].annotate("limit: 200 rabbits", (15, LIMIT), (0, 4), textcoords="offset points",
                     fontsize=8.5, color=MUTED)
    by_carrots(axes[1], players, LONG, "life_expectancy", "Life expectancy, seconds", LONG_SEED)
    legend_below(fig, axes[0], 3)
    fig.tight_layout(w_pad=3, rect=(0, 0.12, 1, 1))
    save(fig, out, "4_long_test.png")


def main():
    out, runs = RESULTS / "penalty", HERE / "runs" / "experiments"
    tests = ("test/test_*.*", f"{LONG}/test_*.*", f"{LONG}/population.csv")
    kept = ("runs.csv", "validation.csv", "training_info.json", "config.json", "model_best.pt", *tests)
    collect(runs / "fox_penalty_3", out / "data" / "minus_3", [
        "experiment.json", *(f"seed*/no_foxes/{f}" for f in ("runs.csv", "training_info.json")),
        *(f"seed*/penalty/{f}" for f in kept)])
    collect(runs / "fox_penalty", out / "data" / "none", [f"seed0/no_penalty/{f}" for f in kept])
    final = RESULTS / "final" / "data"
    trained = {
        "Penalty -1": (ORANGE, "-", sorted(final.glob("rl/seed*/penalty"))),
        "Penalty -3": (PURPLE, "-", sorted((out / "data" / "minus_3").glob("seed*/penalty")))}
    hand = {"Hand-coded rabbit": (MUTED, (0, (6, 4)), [final / "comparison" / "forage"])}
    none = {"No penalty (1 training)": (BLUE, "-", [out / "data" / "none" / "seed0" / "no_penalty"])}
    training_figure(trained, out)
    short_figure({**trained, **none, **hand}, out)
    over_time_figure({**trained, **hand}, out)
    long_figure({**trained, **hand}, out)


if __name__ == "__main__":
    main()
