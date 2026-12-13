"""Rebuild the CS5491 baseline table and figure from LeRobot JSON with stdlib only."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
RUNS = {"pi0_smoke_authorized_20261122": SUITES[:1], "pi0_four_suite_smoke_20261122": SUITES}


def read_run(root: Path, name: str, suites: tuple) -> tuple:
    """Check task-level outcomes against evaluator totals and local recordings."""
    folder = root / name
    data = json.loads((folder / "eval_info.json").read_text(encoding="utf-8"))
    outcomes = {}
    for task in data["per_task"]:
        suite = task["task_group"]
        values = task["metrics"]["successes"]
        if suite not in suites or suite in outcomes or task["task_id"] != 0:
            raise ValueError(f"Unexpected or duplicate task in {name}: {suite}")
        if len(values) != 1 or type(values[0]) is not bool:
            raise ValueError(f"Expected one Boolean outcome for {suite}")
        # Original JSON paths point to AutoDL. Resolve the committed copies locally.
        video = folder / "videos" / f"{suite}_0" / "eval_episode_0.mp4"
        if not video.stat().st_size:
            raise ValueError(f"Empty video: {video}")
        outcomes[suite] = values[0]
    total = data["overall"]
    count = len(suites)
    wins = sum(outcomes.values())
    if (len(outcomes) != count or total["n_episodes"] != count
            or total["pc_success"] != 100 * wins / count):
        raise ValueError(f"Inconsistent metrics in {name}")
    return (name, count, wins, total["pc_success"], f"{total['eval_s']:.2f}"), outcomes


def draw(outcomes: dict, path: Path) -> None:
    """Show the four task outcomes individually, without estimating suite success rates."""
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="280" viewBox="0 0 760 280">',
             '<rect width="760" height="280" fill="#f6f8fb"/>',
             '<g font-family="Arial,sans-serif" fill="#172d45">',
             '<text x="30" y="43" font-size="24" font-weight="bold">Frozen π₀ · LIBERO baseline</text>',
             '<text x="30" y="76" font-size="17">Task 0 only · one episode per suite · seed 1000</text>']
    for i, suite in enumerate(SUITES):
        x = 30 + i * 177
        label, color = ("Success", "#006958") if outcomes[suite] else ("Failure", "#963c26")
        lines.extend([f'<rect x="{x}" y="106" width="165" height="96" rx="8" fill="{color}"/>',
                      f'<text x="{x+12}" y="137" font-size="16" fill="white">{suite}</text>',
                      f'<text x="{x+12}" y="177" font-size="22" fill="white">{label}</text>'])
    lines.append(f'<text x="30" y="248" font-size="18">{sum(outcomes.values())} of 4 successful episodes</text></g></svg>')
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Write both artifacts and optionally check the published observations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("outputs/report"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    records = [read_run(args.input, name, suites) for name, suites in RUNS.items()]
    rows = [row for row, _ in records]
    outcomes = records[-1][1]
    if args.check and ([row[1:] for row in rows] != [(1, 0, 0, "20.88"), (4, 2, 50, "56.81")]
                        or [outcomes[s] for s in SUITES] != [False, True, True, False]):
        raise ValueError("Results differ from the recorded README table or figure")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "smoke.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "episodes", "successes", "success_percent", "eval_seconds"])
        writer.writerows(rows)
    draw(outcomes, args.output / "smoke.svg")
    print(*rows, sep="\n")
    print(f"Report written to {args.output} in {perf_counter() - start:.3f} s")


if __name__ == "__main__":
    main()
