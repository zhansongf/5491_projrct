#!/usr/bin/env bash
# Run the five matched conditions serially and record elapsed seconds per stage.
set -euo pipefail
cd "$(dirname "$0")/.."
runs=${1:-/root/autodl-tmp/outputs/cs5491}
python_bin=${PYTHON_BIN:-/root/autodl-tmp/envs/lerobot/bin/python}
mkdir -p "$(dirname "$runs")"
mkdir "$runs"  # Never mix partial outputs with a new experiment.
printf 'run,wall_seconds\n' > "$runs/timing.csv"
for spec in "baseline baseline 0.6" "pose_06 pose 0.6" "full_06 full 0.6" "pose_03 pose 0.3" "pose_09 pose 0.9"; do
    read -r label mode gamma <<< "$spec"
    start=$SECONDS
    bash scripts/evaluate_thesis.sh "$mode" "$gamma" "$runs/$label"
    printf '%s,%d\n' "$label" "$((SECONDS-start))" >> "$runs/timing.csv"
done
"$python_bin" scripts/chapter4.py --runs "$runs" --seed 1000
bash scripts/scene.sh "$runs" 1000
