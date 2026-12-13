# CS5491 Artificial Intelligence · Temporal action smoothing for π₀ on LIBERO

Can a robot make smaller changes at action-chunk boundaries without delaying
a grasp? This project evaluates a frozen π₀ checkpoint in simulation. Every
ten steps, the policy predicts a new sequence. For each execution time we
combine overlapping pose predictions with normalized exponential weights
and preserve the newest gripper prediction. We compare this design against
the original policy, smoothing all seven channels, and varying the decay.

This course project adapts the author's undergraduate thesis and shares
[implementation work with CS5487](https://github.com/zhansongf/5487_project/tree/bea130bfbcb35e97de7c862cc08cbf093c63713d).
The earlier synthetic search example is outside the reported experiments.
No retraining or new demonstration dataset is required.

## Reproduce the available outputs on a clean CPU machine

Use Python 3.12 and Git in an empty directory. No GPU, weights or credentials
are needed for these steps. On Windows activate with
`.venv\Scripts\Activate.ps1` in PowerShell instead of the source line.

```bash
git clone https://github.com/zhansongf/5491_projrct.git
cd 5491_projrct
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-report.txt
python scripts/report_smoke.py --check
python scripts/chapter4.py --reference
python -m unittest discover -s tests
```

| Command | Output | What it verifies |
|---|---|---|
| `report_smoke.py --check` | `outputs/report/smoke.csv`, `smoke.svg` | Recounts recorded outcomes, checks video files, times and success totals |
| `chapter4.py --reference` | `outputs/reference/fig4_1.png` through `fig4_4.png`, `success.csv` | Replots suite percentages and calculates means from the thesis |
| Same reference command | `outputs/reference/episode.csv`, `reductions.csv` | Recomputes relative changes from the two reported D and B pairs |
| `unittest discover -s tests` | Console ending in `OK` | Checks figure inputs, percentages, episode differences and boundaries |

Allow a few seconds for the CPU scripts after dependency installation.
With Python 3.12.14 on Windows the smoke report took 0.003 s, the four plots took 0.54 s and the three tests took about 1 s, excluding interpreter startup. Download time depends on the network.

## Chapter 4 reference values

[Suite percentages](reference/success.csv) were transcribed from thesis
Figs. 4.1–4.4. [Episode metrics](reference/episode.csv) come from Fig. 4.7.
These are historical reference values. Only the five smoke episodes under
`results/` have original evaluator JSON and videos here.

| Success (%) | Spatial | Object | Goal | LIBERO-10 | Mean |
|---|---:|---:|---:|---:|---:|
| Original π₀ | 82 | 91 | 81 | 55 | 77.25 |
| All channels, γ=0.6 | 73 | 79 | 75 | 43 | 67.50 |
| Pose, γ=0.3 | 80 | 91 | 81 | 57 | 77.25 |
| Pose, γ=0.6 | 80 | 91 | 82 | 58 | 77.75 |
| Pose, γ=0.9 | 78 | 90 | 80 | 56 | 76.00 |

At γ=0.6, the reported pose-only mean rises by 0.50 percentage points,
with a two-point drop on Spatial and a three-point gain on LIBERO-10.
For the illustrated episode, D changes from 0.0626 to 0.0579 (−7.51%)
and B from 0.1928 to 0.1846 (−4.25%). These two changes concern one
example. They do not establish an average reduction over the benchmark.

![Replot of the reported coefficient ablation](reference/fig4_4.png)

## Recompute from simulation

Start on a fresh Ubuntu GPU instance using the setup below. The
[experiment guide](THESIS_EXPERIMENTS.md) maps each figure to its command
and file. Measured tables and plots are written separately from reference
outputs. Original full episode logs, trajectories and the exact illustrative
seed are missing. The historical curves in Figs. 4.5–4.9 cannot be recovered
from summary numbers. New matched runs generate comparable figures.

For submission, check the PDF against the outputs and identify which values
come from the thesis. Submit the PDF and the public repository URL with the
exact revision returned by `git rev-parse HEAD`. Check course rules for reuse
of prior work and cite it in the report.


## Existing files

- `scripts/`: installation, downloads, baseline and smoothing evaluation, and action analysis.
- `requirements.txt`: resolved third-party dependencies from the actual environment;
  LeRobot, LIBERO and the special Transformers source build are installed separately.
- `environment/requirements-lock.raw.txt`: original `pip freeze`, including local
  source/wheel references. This is a record, not a portable one-command installer.
- `patches/pi0-eval-compatibility.patch`: actual changes against the pinned LeRobot.
- `provenance/`: source commits, file manifests/checksums and environment verification.
- `results/`: original smoke-test JSON metrics and five small recorded videos.

The scripts preserve the tested AutoDL absolute paths under `/root/autodl-tmp`.
They are not generic installers for arbitrary operating systems. Commands below
describe reconstruction of the recorded setup; a clean-machine reconstruction has
not yet been tested.

## Recorded environment and fixed resources

Thesis Table 4.1 reports AutoDL, Ubuntu 22.04, Python 3.10, a 48 GB vGPU,
20 vCPUs on a Xeon Platinum 8481C, PyTorch 2.8.0 and CUDA 12.8 with LeRobot,
MuJoCo and LIBERO. The lock below targets the available baseline environment.
The original thesis environment lock and full-run logs are unavailable.
Differences in the GPU stack may change numerical results.

| Component | Recorded version / revision |
|---|---|
| OS | Ubuntu 22.04.5 LTS, Linux x86_64 |
| Python | 3.10.22 in the project environment |
| PyTorch / CUDA runtime | 2.7.1 / 12.6 |
| torchvision / torchcodec | 0.22.1 / 0.5 |
| LeRobot | v0.4.0, `f25ac02e6c8fa9c467ab8462289e5f4aed3a2e85`, plus this repository's patch |
| LIBERO integration | `huggingface/lerobot-libero`, `14fd6f022ff6647defc24e73563b95aa36670f43` |
| Transformers | 4.53.3, special `fix/lerobot_openpi` source, `dcddb970176382c0fcf4521b0c0e6fc15894dfe0` |
| MuJoCo / robosuite | 3.3.2 / 1.4.0 |
| Final smoke-test GPU | AutoDL NVIDIA vGPU-48GB, 49,140 MiB, driver 580.105.08 |
| Model revision | `45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f` |
| Dataset revision | `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4` |

An earlier single-task diagnostic ran on an AutoDL RTX 4090 with 48 GB reported
VRAM. The committed completed smoke tests were run after reconnecting to the vGPU.

## Reconstruct the recorded AutoDL setup

Prerequisites: an AutoDL Ubuntu instance, NVIDIA driver, Git, and the existing
Miniconda base at `/root/miniconda3` (Python 3.12 was used for the dependency
extraction helper). Use a GPU instance for evaluation. The 2 GiB no-GPU instance
could install packages and run lightweight checks but could not run a full robot scene.

Clone this public project and stage its existing scripts at their tested location:

```bash
git clone https://github.com/zhansongf/5491_projrct.git
cd 5491_projrct
mkdir -p /root/autodl-tmp/lerobot-env-records /root/autodl-tmp/lerobot-src
cp scripts/*.py scripts/*.sh /root/autodl-tmp/lerobot-env-records/

/root/miniconda3/bin/conda create -y -p /root/autodl-tmp/envs/lerobot python=3.10.22 pip
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/envs/lerobot
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y curl build-essential ffmpeg libegl1 libgl1 libglib2.0-0 libosmesa6

git clone https://github.com/huggingface/lerobot.git /root/autodl-tmp/lerobot-src/lerobot
git -C /root/autodl-tmp/lerobot-src/lerobot checkout f25ac02e6c8fa9c467ab8462289e5f4aed3a2e85
git clone https://github.com/huggingface/lerobot-libero.git /root/autodl-tmp/lerobot-src/LIBERO
git -C /root/autodl-tmp/lerobot-src/LIBERO checkout 14fd6f022ff6647defc24e73563b95aa36670f43

python -m pip install setuptools==75.8.0 wheel==0.45.1
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e /root/autodl-tmp/lerobot-src/lerobot
python -m pip install --no-deps --no-build-isolation -e /root/autodl-tmp/lerobot-src/LIBERO
# Run BEFORE installing Transformers. Also creates the LIBERO path configuration.
python /root/autodl-tmp/lerobot-env-records/verify_v040.py
```

The alternate original installation helpers `prepare_v040.py` and `install_v040.sh`
are preserved as records of the initial installation. The pinned `requirements.txt`
above is preferable when reconstructing the resolved environment.

Download the exact [Transformers source archive](https://github.com/huggingface/transformers/archive/dcddb970176382c0fcf4521b0c0e6fc15894dfe0.zip)
using the command below or place the archive at `/root/autodl-tmp/transformers-dcddb970176382c0fcf4521b0c0e6fc15894dfe0.zip`.
The following existing script safely extracts it, builds a wheel, installs it and
records checksums. It expects that the destination source directory does not yet exist.

```bash
REV=dcddb970176382c0fcf4521b0c0e6fc15894dfe0
curl -fL --retry 3 "https://github.com/huggingface/transformers/archive/$REV.zip" -o "/root/autodl-tmp/transformers-$REV.zip"
python /root/autodl-tmp/lerobot-env-records/install_transformers_uploaded.py
python /root/autodl-tmp/lerobot-env-records/verify_transformers.py
python -m pip check
# Apply ONCE to an unmodified pinned LeRobot checkout; backs up both changed files.
python /root/autodl-tmp/lerobot-env-records/patch_pi0_eval.py
```

Expected: Transformers `4.53.3`, patch check `true`, successful `PI0Policy` import,
and `No broken requirements found`. The compatibility changes allow configured
virtual cameras to be generated by PI0 and restore actual tied-parameter aliases
omitted by safetensors. Weight-loading errors are made fatal. Model weights are
not altered. The original source backups and generated run files are not committed.

## Model and data preparation

- [Pinned Pi0 checkpoint](https://huggingface.co/lerobot/pi0_libero_finetuned_v044/tree/45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f):
  nine files, 7,011,579,889 bytes including metadata.
- [Pinned LIBERO demonstration dataset](https://huggingface.co/datasets/lerobot/libero/tree/a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4):
  457 files, 1,935,512,060 bytes; 40 tasks, 1,693 episodes. This is training data;
  simulation evaluation of the pretrained checkpoint does not require it.

```bash
python /root/autodl-tmp/lerobot-env-records/download_model.py
# Optional fallback used when whole-weight downloads stalled; resumes saved ranges.
bash /root/autodl-tmp/lerobot-env-records/run_model_download.sh
# Optional demonstrations, not required for pretrained simulation evaluation:
python /root/autodl-tmp/lerobot-env-records/download_dataset.py
```

Download scripts use the official Hub by default for public resources, fix revisions,
and validate sizes plus SHA-256 / Git blob hashes. They disable implicit token use.
Expected destinations are `/root/autodl-tmp/models/pi0_libero_finetuned_v044` and
`/root/autodl-tmp/datasets/libero`. Manifests are committed in `provenance/`.
The dataset download/verification took about 302 seconds in the recorded completed
download. Model download time varied substantially with network failures and
retries; its post-download verification took about 21 seconds. A reliable total
installation/model-download time has not been recorded.

Pi0 preprocessing also needs the gated `google/paligemma-3b-pt-224` tokenizer.
Using your own Hugging Face account, review the conditions and obtain access on
the [official model page](https://huggingface.co/google/paligemma-3b-pt-224).
On AutoDL, use its official network acceleration when needed, then authenticate
using an environment variable. Supply a read-only token with access to the tokenizer.
Never include a token in source, command arguments, logs or Git history.

```bash
if [ -f /etc/network_turbo ]; then source /etc/network_turbo; fi
export HF_ENDPOINT=https://huggingface.co
read -rs -p "Hugging Face read token: " HF_TOKEN; echo
export HF_TOKEN
hf auth whoami
```

## Run the five Chapter 4 conditions

From the repository root with the environment activated and tokenizer access
configured, use a new output directory. The batch runner executes all five
conditions, checks coverage, computes tables, plots figures and extracts frames.

```bash
export RUNS=/root/autodl-tmp/outputs/cs5491
time bash scripts/run_chapter4.sh "$RUNS"
unset HF_TOKEN
```

For the exact individual evaluation, aggregation, plotting and video commands
see the [Chapter 4 output map](THESIS_EXPERIMENTS.md#output-map). Expect
2,000 episode traces across five directories, `timing.csv` and
`analysis_1000/`. For planning, 56.81 s for four smoke episodes extrapolates
to roughly 95 minutes per 400 episodes or 7.9 hours for five runs. This is
a rough projection only. Task lengths, loading, storage and smoothing cost
can change it substantially. Full runs and GPU installation on a new instance
remain unverified. Record actual times and differences before submission.

## Optional GPU smoke checks

Run before unsetting HF_TOKEN, or repeat the access step above.

These are baseline setup checks, not benchmark scores or smoothing-module results.
No action decoupling or temporal smoothing module is applied. The wrapper calls the official
evaluator and limits each requested suite to task 0 through its `gym_kwargs`
filter. Compilation is disabled for these short tests. Use a new output directory
if the specified one already exists. Activate the project environment first.

```bash
if [ -f /etc/network_turbo ]; then source /etc/network_turbo; fi
export TOKENIZERS_PARALLELISM=false
python /root/autodl-tmp/lerobot-env-records/eval_smoke.py \
  --seed=1000 --env.type=libero --env.task=libero_spatial \
  --eval.batch_size=1 --eval.n_episodes=1 \
  --policy.path=/root/autodl-tmp/models/pi0_libero_finetuned_v044 \
  --policy.n_action_steps=10 --policy.device=cuda --policy.compile_model=false \
  --output_dir=/root/autodl-tmp/outputs/eval/pi0_smoke_authorized_20261122 \
  --env.max_parallel_tasks=1

python /root/autodl-tmp/lerobot-env-records/eval_smoke.py \
  --seed=1000 --env.type=libero \
  --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
  --eval.batch_size=1 --eval.n_episodes=1 \
  --policy.path=/root/autodl-tmp/models/pi0_libero_finetuned_v044 \
  --policy.n_action_steps=10 --policy.device=cuda --policy.compile_model=false \
  --output_dir=/root/autodl-tmp/outputs/eval/pi0_four_suite_smoke_20261122 \
  --env.max_parallel_tasks=1
```

Expected outputs in each run directory: `eval_info.json` and
`videos/<suite>_0/eval_episode_0.mp4`. Original outputs are under `results/`.

| Smoke test | Episodes | Recorded successes | Evaluator-reported time |
|---|---:|---:|---:|
| Spatial task 0 only | 1 | 0 / 1 | 20.88 s |
| Four suites, task 0 in each | 4 | 2 / 4 | 56.81 s |

In the four-suite test, Object and Goal succeeded; Spatial and Long did not.
These times exclude part of model/environment initialization and are not total
shell wall-clock times. Success can vary with hardware/numerics; the raw results
are the observations from the recorded run, not guaranteed outcomes.

## Upstream sources and licenses

This work builds on [LeRobot](https://github.com/huggingface/lerobot),
[LIBERO integration](https://github.com/huggingface/lerobot-libero), and
[Transformers](https://github.com/huggingface/transformers). Source implementations
are obtained from their pinned upstream repositories instead of duplicated here.
Their original license notices and the Gemma model/tokenizer conditions continue
to apply. No new project-wide license has been selected in this snapshot.
