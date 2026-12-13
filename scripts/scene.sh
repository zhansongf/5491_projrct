#!/usr/bin/env bash
# Extract first and final recorded frames of the same moka-pot episode as the plots.
set -euo pipefail
runs=${1:?Pass the root containing all run directories}
seed=${2:-1000}
[[ "$seed" =~ ^100[0-9]$ ]] || exit 2
dest="$runs/analysis_$seed"
mkdir -p "$dest"
for mode in baseline pose_06; do
    video="$runs/$mode/eval/videos/libero_10_2/eval_episode_$((seed-1000)).mp4"
    # Reverse a single short episode to obtain the last available video frame.
    ffmpeg -loglevel error -y -i "$video" -frames:v 1 "$dest/fig4_5_${mode}_first.png"
    ffmpeg -loglevel error -y -i "$video" -vf reverse -frames:v 1 "$dest/fig4_5_${mode}_last.png"
done
