"""Plots for the RL report: training + validation + test, test by carrot count, all trainings.

    python plot_results.py            Seed 0 of runs/experiments/fox_penalty
    python plot_results.py --seed 1   Another repeat

Reads the CSV files only (nothing is trained) and writes PNGs to results/rl_summary.
Needs matplotlib.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
BLUE, ORANGE = "#257de0", "#f47230"  # No penalty, penalty: the same in every figure
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
ARMS = (("no_penalty", "No penalty", BLUE), ("penalty", "Penalty −1 when caught", ORANGE))
SCORE = "Offspring per starting rabbit"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 1, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titleweight": "bold",
    "legend.frameon": False, "savefig.dpi": 170, "savefig.bbox": "tight"})


def rows(path):
    if not Path(path).is_file():
        return []
    with open(path, newline="") as f:
        return [{k: _number(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _number(text):
    try:
        return float(text)
    except ValueError:
        return text


def rolling(values, width=10):
    """Mean of the last `width` runs."""
    return [statistics.mean(values[max(0, i + 1 - width):i + 1]) for i in range(len(values))]


def test_mean(folder, key):
    """Test average over 30/50/70 carrots: the same mix as validation, on unseen seeds."""
    found = [r[key] for r in rows(folder / "test" / "test_summary.csv") if r["food"] in (30, 50, 70)]
    return statistics.mean(found) if found else None


def percent(ax):
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))


def save(fig, out, name):
    fig.savefig(out / name, facecolor="white")
    plt.close(fig)
    print(f"Saved {out / name}")


def training_figure(folder, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), width_ratios=(0.65, 1.6, 1.6))
    first = rows(folder / "no_foxes" / "runs.csv")
    x = [r["run"] for r in first]
    for ax, key, title in ((axes[0, 0], "founder_offspring", "Stage 1: no foxes"),
                           (axes[1, 0], "carrots", "Stage 1: carrots per rabbit")):
        ax.plot(x, [r[key] / r["start_rabbits"] for r in first], color=MUTED, lw=2, marker="o",
                ms=6, mec="white")
        ax.set(title=title, xticks=x, ylim=(0, None), xlabel="Training run")
    axes[0, 0].set_ylabel(SCORE)
    axes[1, 0].set_ylabel("Carrots eaten")

    top = 0
    longest = max(len(rows(folder / arm / "runs.csv")) for arm, _, _ in ARMS)
    for col, (arm, label, color) in enumerate(ARMS, 1):
        runs, val = rows(folder / arm / "runs.csv"), rows(folder / arm / "validation.csv")
        x, vx = [r["run"] for r in runs], [v["after_run"] for v in val]
        scores = [r["direct_offspring_per_founder"] for r in runs]
        caught = [r["caught"] / (r["start_rabbits"] + r["births"]) for r in runs]
        pairs = ((axes[0, col], scores, "mean_direct_offspring_per_founder",
                  "offspring_per_founder_mean"),
                 (axes[1, col], caught, "mean_caught_fraction", "caught_fraction_mean"))
        for ax, values, val_key, test_key in pairs:
            ax.plot(x, values, ".", color=color, alpha=0.3, ms=6, label="Training, each run")
            ax.plot(x, rolling(values), color=color, lw=2, label="Training, mean of last 10 runs")
            scored = [v[val_key] for v in val]
            ax.plot(vx, scored, color=INK, lw=1.2, marker="o", ms=6.5, mec="white",
                    label="Validation (15 games)")
            tested = test_mean(folder / arm, test_key)
            if tested is not None:
                at = x[-1] + 7
                ax.plot([at], [tested], "D", color=INK, mfc=color, ms=10, mew=1.4, clip_on=False,
                        label="Test of the best model (30 unseen games)")
                text = f"{tested:.2f}" if ax is axes[0, col] else f"{tested:.0%}"
                ax.annotate(text, (at, tested), (9, 0), textcoords="offset points",
                            va="center", weight="bold", annotation_clip=False)
            ax.set(xlim=(0, longest + 10), xlabel="Training run with foxes")
        best = max(val, key=lambda v: v["mean_direct_offspring_per_founder"])
        score = best["mean_direct_offspring_per_founder"]
        axes[0, col].annotate("best, saved", (best["after_run"], score), (0, 9),
                              textcoords="offset points", ha="center", color=MUTED)
        axes[0, col].set_title(f"Stage 2: {label.lower()}")
        axes[1, col].set_title("Share of rabbits caught")
        top = max(top, score, *scores)
        percent(axes[1, col])
        axes[0, col].legend(loc="upper left", fontsize=8.5)
    for col in (1, 2):
        axes[0, col].set_ylim(0, top * 1.6)
    fig.tight_layout(h_pad=2, w_pad=2)
    save(fig, out, "1_training_validation_test.png")


def test_figure(folder, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    forage = rows(out / "reference_forage.csv")
    for ax, key, spread, ref, title in (
            (axes[0], "offspring_per_founder_mean", "offspring_per_founder_std",
             "offspring_per_founder", SCORE + " (higher is better)"),
            (axes[1], "caught_fraction_mean", None, "caught_fraction", "Share of rabbits caught (lower is better)")):
        for arm, label, color in ARMS:
            data = sorted(rows(folder / arm / "test" / "test_summary.csv"), key=lambda r: r["food"])
            ax.errorbar([r["food"] for r in data], [r[key] for r in data],
                        yerr=[r[spread] for r in data] if spread else None, color=color, lw=2,
                        marker="o", ms=7, mec="white", elinewidth=1.2, capsize=3, label=label)
        ax.plot([r["carrots"] for r in forage], [r[ref] for r in forage], color=MUTED, lw=1.5,
                ls=(0, (6, 4)), label="Hand-coded forage rabbit")
        ax.set(title=title, xlabel="Carrots on the map (15 and 100 were never trained on)",
               xticks=[15, 30, 50, 70, 100])
    axes[0].set_ylim(0, None)
    axes[0].legend(loc="upper left")
    percent(axes[1])
    fig.tight_layout(w_pad=3)
    save(fig, out, "2_test_by_carrots.png")


def all_trainings_figure(folder, out):
    old = HERE / "runs" / "training"
    panels = (
        ("From scratch", BLUE, [("seed 0", old / "scratch_full")]),
        ("Adaptive difficulty", BLUE, [("seed 0", old / "adaptive"), ("seed 1", old / "adaptive_s1")]),
        ("Adaptive + penalty", ORANGE, [("seed 0", old / "adaptive_death1"),
                                        ("seed 1", old / "adaptive_death1_s1")]),
        ("No foxes first", BLUE, [("seed 0", folder / "no_penalty")]),
        ("No foxes first + penalty", ORANGE, [("seed 0", folder / "penalty")]))
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.7), sharey=True)
    for ax, (title, color, trainings) in zip(axes, panels):
        for style, (label, path) in zip(("-", (0, (2, 1.5))), trainings):
            val = rows(path / "validation.csv")
            if not val:
                continue
            before = 0  # Decisions already spent in the no-fox stage
            if (path.parent / "no_foxes").is_dir():
                info = json.loads((path.parent / "no_foxes" / "training_info.json").read_text())
                before = info["total_decisions"]
            x = [(before + v["total_decisions"]) / 1e6 for v in val]
            y = [v["mean_direct_offspring_per_founder"] for v in val]
            ax.plot(x, y, color=color, lw=2, ls=style, marker="o", ms=5.5, mec="white", label=label)
            tested = test_mean(path, "offspring_per_founder_mean")
            if tested is not None:
                ax.plot([x[-1] + 0.14], [tested], "D", color=INK, mfc=color, ms=8, mew=1.3)
                ax.annotate(f"test {tested:.2f}", (x[-1] + 0.14, tested), (0, 9),
                            textcoords="offset points", ha="center", weight="bold", fontsize=9)
        ax.set(title=title, xlim=(0, 3.4), xlabel="Decisions (millions)")
        if len(trainings) > 1:
            ax.legend(loc="upper left", fontsize=8.5)
    axes[0].set_ylim(0, None)
    axes[0].set_ylabel("Validation: offspring\nper starting rabbit")
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "3_all_trainings.png")


def main(argv=None):
    p = argparse.ArgumentParser(description="Plot training, validation and test results")
    p.add_argument("--experiment", default=str(HERE / "runs" / "experiments" / "fox_penalty"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(HERE.parent / "results" / "rl_summary"))
    args = p.parse_args(argv)
    folder, out = Path(args.experiment) / f"seed{args.seed}", Path(args.out)
    if not (folder / "penalty" / "validation.csv").is_file():
        raise SystemExit(f"No finished training in {folder}. Run run_experiment.py first")
    out.mkdir(parents=True, exist_ok=True)
    training_figure(folder, out)
    test_figure(folder, out)
    all_trainings_figure(folder, out)


if __name__ == "__main__":
    main()
