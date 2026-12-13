"""Select a smoothing configuration from a matched LIBERO summary using finite search."""

import argparse
import csv
import math
from pathlib import Path


def select(path: Path, drop: float) -> str:
    """Minimize mean pose change subject to a success floor, including baseline."""
    if not 0 <= drop <= 100:
        raise ValueError("Allowed drop must be in [0, 100] percentage points")
    runs = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["suite"] != "overall":
                continue
            name = row["run"]
            count = int(row["episodes"])
            success, change = float(row["success_percent"]), float(row["mean_D"])
            if not name or name in runs or count <= 0 or not 0 <= success <= 100:
                raise ValueError(f"Invalid or duplicate overall row for {name}")
            if not math.isfinite(change) or change < 0:
                raise ValueError(f"Invalid mean_D for {name}")
            runs[name] = count, success, change

    if "baseline" not in runs or len(runs) < 2:
        raise ValueError("Include baseline and at least one alternative")
    n, reference, _ = runs["baseline"]
    feasible = []
    for name, (count, success, change) in runs.items():
        # The upstream analysis checks the identities of paired episodes.
        if count != n:
            raise ValueError(f"Unmatched episode count for {name}")
        allowed = success >= reference - drop
        print(f"{name}: success={success:.2f}% D={change:.6g} feasible={allowed}")
        if allowed:
            # Prefer higher success and then alphabetical order on exact ties.
            feasible.append((change, -success, name))
    return min(feasible)[2]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--max-drop-pp", type=float, default=0.0)
    args = parser.parse_args()
    print("Selected:", select(args.summary, args.max_drop_pp))
