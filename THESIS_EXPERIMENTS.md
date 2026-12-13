# Chapter 4 reproduction guide

Use the [README](README.md) for setup, checkpoint access and CPU-only replotting.
All GPU commands start at the repository root in the activated LeRobot environment.
Use a fresh directory for each evaluation. Keep the same model, seed schedule,
environment and hardware across conditions.

## Method and experiment design

LeRobot applies the pretrained observation processor to images, language and
robot state. No additional training or offline demonstration preprocessing is
required. Every 10 steps the baseline queues the first 10 predicted actions.
In the modified policies, `scripts/temporal_smoothing.py` retains the remaining
predictions keyed by absolute execution time. Predictions for the same step
receive weights γ^age divided by the sum of all such weights. Age counts
prediction windows, newest first. Each executed step is removed and a new
buffer starts at every reset. Pose mode fuses six channels and passes through
the latest gripper command. Full mode fuses all seven channels. LeRobot
postprocesses the result before simulation. The episode JSON records the
commands sent to the environment.

The following commands expand the [batch runner](scripts/run_chapter4.sh).
Choose either the batch runner or these commands for a given output directory.

```bash
export RUNS=/root/autodl-tmp/outputs/cs5491
bash scripts/evaluate_thesis.sh baseline 0.6 "$RUNS/baseline"
bash scripts/evaluate_thesis.sh pose     0.6 "$RUNS/pose_06"
bash scripts/evaluate_thesis.sh full     0.6 "$RUNS/full_06"
bash scripts/evaluate_thesis.sh pose     0.3 "$RUNS/pose_03"
bash scripts/evaluate_thesis.sh pose     0.9 "$RUNS/pose_09"
python scripts/chapter4.py --runs "$RUNS" --seed 1000
bash scripts/scene.sh "$RUNS" 1000
```

Each run writes `eval/eval_info.json`, videos and 400 JSON files under
`actions/`. Baseline ignores γ. The default γ for the full-action control
is 0.6. Batch size and parallel tasks are both 1, CUDA inference uses
compilation disabled, and every configuration covers 4 suites × 10 tasks ×
10 episodes. Seeds 1000–1009 follow this project's evaluation configuration.
The thesis specifies matched conditions without identifying the original
seed for the plotted episode. The selected task is LIBERO-10 index 2,
[turn on the stove and put the moka pot on it](https://github.com/huggingface/lerobot-libero/blob/14fd6f022ff6647defc24e73563b95aa36670f43/libero/libero/benchmark/libero_suite_task_map.py).
Use the same seed in both analysis commands.

## Output map

The last two commands write to `$RUNS/analysis_1000/`. Re-run them without
repeating inference if all traces and videos are present.

| Thesis item | Artifact | Input and interpretation |
|---|---|---|
| Table 4.1 | README environment table | Reported hardware compared with recorded setup |
| Fig. 4.1 | fig4_1.png | Original π₀ |
| Fig. 4.2 | fig4_2.png | Original vs pose γ=0.6 |
| Fig. 4.3 | fig4_3.png | Original, full and pose at default decay |
| Fig. 4.4 | fig4_4.png | Original and pose γ=0.3, 0.6, 0.9 |
| Figs. 4.1–4.4 | success.csv, comparison.csv | Suite percentages, means and measured minus reference in percentage points |
| Fig. 4.5 | fig4_5_{baseline,pose_06}_{first,last}.png | First and last recorded frames from both policies |
| Fig. 4.6 | pose_components.png | Six command components for the same task and seed |
| Fig. 4.7 | pose_difference.png, episode.csv, reductions.csv | Adjacent changes, D, B and relative decreases |
| Fig. 4.8 | cumulative_translation.png | Cumulative sum of the first three commands, not measured Cartesian position |
| Fig. 4.9 | gripper.png | Seventh command channel |
| All episodes | summary.csv | Per-suite and overall success, mean episode D and B, count contributing to B |

Success is the fraction of episodes that reach the task goal. D averages the
Euclidean norm of consecutive six-channel differences within one episode.
B averages those differences at zero-based steps 10, 20, … . Episodes with
no boundary do not contribute to aggregate B. The qualitative figures use
one episode per policy, each with its own duration. A relative decrease is
100 × (baseline − pose) / baseline. A zero denominator produces a blank.

The analysis checks run identity, all 400 matched keys per method, action
dimensions, stride, finite values and agreement with each LeRobot suite
score. Inspect every nonzero difference in comparison.csv before claiming a
match. Selected-episode metrics cannot be tied to the original seed without
the historical traces. The figures are replotted in a consistent layout.
No trajectories are inferred from screenshots.
