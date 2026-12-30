import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

results = Path("results")
algorithms = ["Random", "Epsilon-greedy", "UCB", "Thompson"]
scenarios = ["stationary", "switching"]
colors = ["#888888", "#b77135", "#356f9f", "#3c8865"]


def read_csv(name):
    with (results / name).open() as file:
        return list(csv.DictReader(file))


def summarize(runs):
    summary = []
    for scenario in scenarios:
        for algorithm in algorithms:
            rows = [r for r in runs if r["scenario"] == scenario
                    and r["algorithm"] == algorithm]
            row = {"scenario": scenario, "algorithm": algorithm, "trials": len(rows)}
            for metric in ["reward", "first_half_regret", "second_half_regret",
                           "total_regret", "early_second_best", "final_best"]:
                row[metric] = mean(float(r[metric]) for r in rows)
            row["regret_sd"] = stdev(float(r["total_regret"]) for r in rows)
            summary.append(row)
    with (results / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def plot_curves(curves, metric, ylabel, filename):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, scenario in zip(axes, scenarios):
        for algorithm, color in zip(algorithms, colors):
            rows = [r for r in curves if r["scenario"] == scenario
                    and r["algorithm"] == algorithm]
            t = [int(r["end"]) for r in rows]
            y = [float(r[metric]) for r in rows]
            if metric == "best_choice_rate":
                t = [(int(r["start"]) + int(r["end"])) / 2 for r in rows]
                y = [100 * value for value in y]
            else:
                t.insert(0, 0)
                y.insert(0, 0)
            ax.plot(t, y, label=algorithm, color=color, linewidth=1.8)
        if scenario == "switching":
            ax.axvline(1000.5, color="black", linestyle="--", linewidth=1)
        ax.set_title("Fixed rewards" if scenario == "stationary" else "Changing rewards")
        ax.set_xlabel("Round")
        ax.set_xlim(0, 2000)
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(ylabel)
    if metric == "best_choice_rate":
        axes[0].set_ylim(0, 100)
    else:
        axes[0].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(results / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    summarize(read_csv("runs.csv"))
    curves = read_csv("curves.csv")
    plot_curves(curves, "best_choice_rate", "Best arm chosen (%)", "learning.png")
    plot_curves(curves, "cumulative_regret", "Mean cumulative expected regret", "regret.png")
