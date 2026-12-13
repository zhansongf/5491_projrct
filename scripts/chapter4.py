"""Replot transcribed Chapter 4 values or recompute them from five paired LIBERO runs."""

import argparse
import csv
import itertools
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_thesis import differences, plot_episode, read_run, summarize

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
MODES = {
    "baseline": ("baseline", None, "Original π₀", "#183E72"),
    "full_06": ("full", 0.6, "All channels γ=0.6", "#79889B"),
    "pose_03": ("pose", 0.3, "Pose γ=0.3", "#BB590D"),
    "pose_06": ("pose", 0.6, "Pose γ=0.6", "#007B68"),
    "pose_09": ("pose", 0.9, "Pose γ=0.9", "#99395F"),
}
FIGURES = [
    ("baseline",),
    ("baseline", "pose_06"),
    ("baseline", "full_06", "pose_06"),
    ("baseline", "pose_03", "pose_06", "pose_09"),
]


def reference_table(name, columns):
    """Read the manually transcribed percentages or single-episode metrics."""
    with (Path(__file__).resolve().parents[1] / "reference" / name).open(encoding="utf-8") as src:
        return {r["run"]: [float(r[c]) for c in columns] for r in csv.DictReader(src)}


def write_csv(path, header, rows):
    """Write tables with stable column order on Windows and Linux."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def plot_success(scores, output, source):
    """Draw four grouped comparisons using a shared zero-based percentage scale."""
    for number, labels in enumerate(FIGURES, 1):
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        width = min(0.46, 0.84 / len(labels))
        for j, run in enumerate(labels):
            x = np.arange(4) + width * (j - (len(labels) - 1) / 2)
            bars = ax.bar(x, scores[run], width * .94, label=MODES[run][2], color=MODES[run][3])
            ax.bar_label(bars, fmt="%g", padding=3)
        ax.set(xticks=range(4), xticklabels=["Spatial", "Object", "Goal", "LIBERO-10"],
               ylim=(0, 108), ylabel="Success (%)")
        ax.set_title(f"Fig. 4.{number}     {source}", loc="left", pad=36)
        ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.18)
        fig.savefig(output / f"fig4_{number}.png", dpi=160)
        plt.close(fig)


def recompute(root, output, seed):
    """Require the complete matched design before reporting benchmark scores."""
    expected = set(itertools.product(SUITES, range(10), range(1000, 1010)))
    runs, scores = {}, {}
    for name, (mode, gamma, _, _) in MODES.items():
        traces = read_run(root / name)
        if traces.keys() != expected:
            raise ValueError(f"{name}: expected 40 tasks × 10 seeds, got {len(traces)} episodes")
        for key, ep in traces.items():
            a = np.asarray(ep["actions"])
            if (ep["mode"] != mode or ep["gamma"] != gamma or ep["n_action_steps"] != 10
                    or type(ep["success"]) is not bool or a.ndim != 2 or a.shape[1] != 7
                    or len(a) < 1 or not np.isfinite(a).all()):
                raise ValueError(f"Invalid configuration or actions for {name} {key}")
        runs[name] = traces
        scores[name] = [sum(ep["success"] for k, ep in traces.items() if k[0] == s) for s in SUITES]
        # Each suite has exactly 100 episodes, so counts equal percentages.
        info = json.loads((root / name / "eval/eval_info.json").read_text(encoding="utf-8"))
        for suite, score in zip(SUITES, scores[name]):
            group = info["per_group"][suite]
            if group["n_episodes"] != 100 or not np.isclose(group["pc_success"], score):
                raise ValueError(f"LeRobot and traces disagree for {name} {suite}")
    summarize(runs, output / "summary.csv")
    selected = {label: runs[label]["libero_10", 2, seed] for label in ("baseline", "pose_06")}
    metrics = {}
    for label, ep in selected.items():
        delta, boundary = differences(ep)
        if not boundary.size:
            raise ValueError("Selected episode ends before the first chunk boundary")
        metrics[label] = [delta.mean(), boundary.mean()]
    plot_episode(selected, output)
    return scores, metrics


def main():
    """Separate thesis references and measured artifacts and expose deviations."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference", action="store_true")
    source.add_argument("--runs", type=Path)
    parser.add_argument("--seed", type=int, choices=range(1000, 1010), default=1000)
    args = parser.parse_args()
    start = perf_counter()
    output = Path("outputs/reference") if args.reference else args.runs / f"analysis_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    ref = reference_table("success.csv", SUITES)
    episode = reference_table("episode.csv", ["D", "B"])
    if args.reference:
        scores, metrics = ref, episode
        title = "Thesis values · transcription"
    else:
        scores, metrics = recompute(args.runs, output, args.seed)
        title = "Recomputed from LIBERO traces"
        write_csv(output / "comparison.csv", ["run", "suite", "measured", "reference", "delta_pp"],
                  ([r, s, scores[r][i], ref[r][i], scores[r][i] - ref[r][i]]
                   for r in MODES for i, s in enumerate(SUITES)))
    write_csv(output / "success.csv", ["run", *SUITES, "mean_percent"],
              ([r, *scores[r], np.mean(scores[r])] for r in MODES))
    write_csv(output / "episode.csv", ["run", "D", "B"], ([r, *v] for r, v in metrics.items()))
    reductions = []
    for i, metric in enumerate(["D", "B"]):
        a, b = metrics["baseline"][i], metrics["pose_06"][i]
        reductions.append([metric, a, b, round(100 * (a - b) / a, 2) if a else ""])
    write_csv(output / "reductions.csv", ["metric", "baseline", "pose_06", "decrease_percent"], reductions)
    plot_success(scores, output, title)
    print(f"{title} -> {output} ({perf_counter() - start:.2f} s)")


if __name__ == "__main__":
    main()
