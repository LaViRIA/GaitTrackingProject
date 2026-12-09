# Lower-limb gait reconstruction from four IMUs: reproducibility package

This package holds the code, trained networks and reference results for the paper. It reconstructs the 3D trajectories of the six lower-limb joints (hips, knees, ankles) from four inertial sensors on the thighs and calves. It compares an analytical kinematic pipeline with five neural networks, using ArUco markers filmed by a camera as the ground truth.

This README explains how to reproduce the paper's results with a few shell scripts.

## Contents

```
README.md                              This file
requirements.txt                       Python dependencies (torch is installed separately, see step 1)
data_split.json                        Fixed split by subject: 20 train / 5 validation / 5 test
process_all.py                         Analytical pipeline (Madgwick filter + PCA + forward kinematics)
evaluate_full_neural_vs_analytical.py  Evaluation of all methods on the test subjects (Table 3)
experiment_matrix.py                   Grid search of the analytical-pipeline hyperparameters (Table 2)
train_all.sh                           Trains the five networks with the hyperparameters of the paper
benchmark_timing.py                    Execution-time benchmark (Table 1 and Discussion)
generate_manuscript_figures.py         Figures 2–6
models/                                The five networks (training code and model classes)
nn-results/                            Released checkpoints, and the representative retrained networks
  representative_seed2/                Networks of the representative run (seed 2, RTX 4060) used for the figures
reproducibility/                       One-command scripts for every step below
reference_results/                     Our raw results on three computers, for comparison with yours
docs/                                  CODE_GUIDE.md (each script in detail), REPRODUCIBILITY.md (training notes)
SHA256SUMS                             Checksums of every file (check with: sha256sum -c SHA256SUMS)
```

## Requirements

- Linux with Python 3.12 managed by [uv](https://docs.astral.sh/uv/). Install uv with `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- Training needs an NVIDIA GPU (we used RTX 4060, 5070 and 5080 cards). Evaluation, timing and the figures also run on a CPU.
- About 1 GB of disk space for the environment, plus about 100 MB for each retrained seed.

## Dataset

The dataset is in the public repository linked in the paper's Data Availability Statement: **https://osf.io/xkduy**. It is one file, `DataSet_GaitFromIMU.zip` (20.2 MB, SHA-256 `0d6501d4ba9848967068187e10fcba4f70984d7ae3f0815241a9e4bf00f0478e`).

The scripts expect the subject folders in `DataSet/` at the root of this package (`DataSet/1/`, …, `DataSet/30/`). The zip stores them under `DataSet_Final/DataSet/`, so from the package root run:

```bash
curl -L -o DataSet_GaitFromIMU.zip https://osf.io/download/t94gb/    # or download it from https://osf.io/xkduy
sha256sum DataSet_GaitFromIMU.zip                                     # should match the value above
unzip -q DataSet_GaitFromIMU.zip
mv DataSet_Final/DataSet ./DataSet     # DataSet_Final/Readme.md, which stays behind, describes the file format
ls DataSet                                                            # 1 2 3 ... 30
```

Each subject folder has, for every trial, an IMU file `mcd-<n>.csv` and a ground-truth file `arUcos-<n>.csv`. `DataSet_Final/Readme.md` describes their columns.

To keep the dataset somewhere else, set `DATASET=/path/to/DataSet` for the shell scripts, or pass `--dataset /path/to/DataSet` to the Python scripts.

## Reproducing the results

Run all commands from the package root. Every script works in its own copy of the package under `runs/`, so the released checkpoints and result files are never overwritten.

| Step | Command | Time | Reproduces |
|---|---|---|---|
| 1 | `reproducibility/setup_env.sh` | a few minutes | Creates `.venv/` with the torch build that matches your CUDA driver (CPU build if there is no GPU) |
| 2 | `reproducibility/evaluate_committed.sh` | ~1 min | Evaluation of the released checkpoints: lower block of **Table 3** |
| 3 | `reproducibility/multiseed.sh` | ~40 min per seed on a GPU | Retraining and evaluation with seeds 42, 1, 2, 3, 4: **Table 3** (global accuracy) and **Table 4** (per GPU) |
| 4 | `.venv/bin/python reproducibility/pool_runs.py reference_results/rtx* runs` | seconds | Statistics of Tables 3 and 4, pooling our 15 runs with yours |
| 5 | `reproducibility/timing.sh` | a few minutes | Execution times: **Table 1** and the Discussion |
| 6 | `reproducibility/figures.sh` | ~2 min | **Figures 2–6** and the gait and knee metrics of Section 4.6 (optional) |
| 7 | `.venv/bin/python experiment_matrix.py` | several hours | Hyperparameter grid search: **Table 2** (optional) |

### Reference mode: sagittal (first submission) or 3D (revision)

The optical reference is selected by the environment variable `GAIT_GT_MODE`:

* `3d` (the default of the Python code): joint centres in 3D from the ArUco marker poses (`revision/gt3d.py`). The networks are trained on 3D targets and the analytical pipeline uses the configuration re-tuned on this reference (`process_all.ANALYTICAL_CFG["3d"]`).
* `sagittal`: the reference of the first submission (every joint on a fixed plane at ±hip width/2) and its analytical configuration (`ANALYTICAL_CFG["sagittal"]`).

Steps 2–6 below reproduce the results of the first submission with the released checkpoints, which were trained on the sagittal reference, so their scripts set `GAIT_GT_MODE=sagittal` unless you set it yourself. Running the Python entry points directly without it uses the 3D reference, and their numbers will not match the tables below.

The 3D results of the revision are produced by `revision/train_monster.sh` and `revision/queue_monster3d.sh` (training: five networks × five seeds, plus the TCN Lite loss ablation), `revision/eval_seeds3d.py` (per-seed evaluation, then `reproducibility/aggregate_seeds.py runs/3d_eval/slot* --diverged-above inf`) and the `revision/*.py` analysis scripts (outputs in `runs/revision3d/`; summary with `python -m revision.build_report experiments_3d.md`).

The shell scripts of steps 2, 3, 5 and 6 check that the dataset is in place and that `.venv/` exists, and stop with a message if either is missing.

### Step 2: released checkpoints

This evaluates the five released networks and the analytical pipeline on the 20 trials of the five test subjects. The output is `runs/committed/eval.log`. It should match `nn-results/full_neural_vs_analytical/results-v5.txt`, and the global P95 MPJPE (95th-percentile-trimmed mean per-joint position error) should be close to the reference values:

| | TCN Lite | TTL Lite | Transformer | Analytical |
|---|---|---|---|---|
| RTX 4060 | 0.0656 m | 0.0931 m | 0.0804 m | 0.1274 m |
| RTX 5070 and RTX 5080 | 0.0655 m | 0.0931 m | 0.0804 m | 0.1274 m |

The analytical pipeline is deterministic, so its 0.1274 m should match on any machine.

### Step 3: retraining with five seeds

The paper reports each network as the mean ± SD of five trainings (seeds 42, 1, 2, 3 and 4) on each of three computers. This step repeats those trainings on your computer.

For each seed, `train_all.sh` trains the stance-foot classifier, the static baseline, TCN Lite, TTL Lite and the Transformer, then evaluates them. The results go to `runs/seed_<s>/`: `eval.log`, the training logs in `nn-results/train_logs/`, and the checkpoints.

- To choose the seeds, pass them as arguments: `reproducibility/multiseed.sh 42 1`.
- Finished seeds are skipped, so an interrupted run resumes if you run the same command again.
- To give your runs a label in step 4, set the output folder: `RUNS_DIR=runs/mygpu reproducibility/multiseed.sh`. Then pass `runs/mygpu` in step 4.

### Step 4: pooled statistics

`reproducibility/pool_runs.py` reads `seed_<s>/eval.log` in every folder it is given, and treats each folder as one machine. For each network it prints:
- the pooled mean ± SD and range of the global MPJPE, MAE and RMSE, and of the pelvis-relative MPJPE, which are the columns of Table 3;
- the improvement over the analytical pipeline;
- the per-machine means with a one-way ANOVA (Table 4);
- a two-way seed × machine ANOVA;
- a paired TCN Lite vs. Transformer test.

Add `--out <folder>` to also write `runs.csv` and `summary.txt`. Some examples:

```bash
.venv/bin/python reproducibility/pool_runs.py reference_results/rtx*         # the paper's 15 runs
.venv/bin/python reproducibility/pool_runs.py reference_results/rtx* runs    # ours plus yours (runs/seed_*)
.venv/bin/python reproducibility/pool_runs.py runs                           # yours only
```

The first command recreates `reference_results/summary.txt`, the source of Tables 3 and 4. Its pooled global MPJPE values are:

| Static | Oracle | TCN Lite | TTL Lite | Transformer | Analytical |
|---|---|---|---|---|---|
| 0.260 ± 0.021 m | 0.293 ± 0.017 m | 0.094 ± 0.005 m | 0.098 ± 0.016 m | 0.079 ± 0.005 m (12 runs) | 0.1274 m |

Keep these points in mind when you compare:
- **Expect the same spread, not the same digits.** Training is not bit-reproducible: it uses mixed precision on the GPU and non-deterministic cuDNN kernels. The seed changes the global MPJPE by about ±5 mm, and the GPU model changes it much less (ANOVA across our three GPUs: p ≥ 0.47).
- **The Transformer diverges with seed 3** on all three of our GPUs. Its global MPJPE is about 1.7–1.8 m, because the predicted displacement drifts. A network is treated as diverged above 0.5 m, listed separately, and left out of its mean and SD, as in the paper.
- **TTL Lite with seed 4** is the worst TTL Lite run on every machine.

### Step 5: execution time

`reproducibility/timing.sh` runs `benchmark_timing.py` twice. It measures the latency per 25-sample window (GPU, all CPU threads, one CPU thread), the offline throughput, and the per-frame cost of the analytical pipeline. The results go to `runs/timing/timing_<host>_run{1,2}.{json,log}`; the JSON also records the hardware, the software versions and the checkpoint hashes.

The paper's values come from `reference_results/rtx5070/timing/` (Table 1) and `reference_results/rtx5080/timing/` (Discussion). Timings depend on the hardware, so compare your two runs with each other, not with ours. In our measurements, TCN Lite takes 0.2–0.3 ms per window on one CPU core, and the analytical pipeline takes 0.24–0.32 ms per frame.

### Step 6: figures (optional)

`reproducibility/figures.sh` writes Figures 2–6 to `runs/figures/v2_manuscript/figures/`. It uses the representative retrained networks of `nn-results/representative_seed2/`, the TCN Lite run closest to the pooled mean, so the output matches the paper's figures pixel for pixel.

The log, `runs/figures/figs.log`, also prints the gait parameters and knee-flexion metrics quoted in Section 4.6. To draw the figures with the released checkpoints instead, run `CHECKPOINTS=released reproducibility/figures.sh`.

### Step 7: hyperparameter grid search (optional)

`experiment_matrix.py` evaluates the analytical pipeline on the training subjects for all 20,736 combinations in Table 2, using all CPU cores. The results go to `Results/experiment_matrix/experiment_matrix.csv` (one row per configuration, `;`-separated). At the end it prints the five best configurations and the best one, which should be the selected values of Table 2. It takes several hours on a desktop CPU.

## Reference results

`reference_results/` holds our raw outputs from the three computers in the paper:

| Folder | GPU | CPU |
|---|---|---|
| `rtx4060/` | NVIDIA RTX 4060 8 GB | AMD Ryzen 5 7600 |
| `rtx5070/` | NVIDIA RTX 5070 12 GB | AMD Ryzen 7 9700X |
| `rtx5080/` | NVIDIA RTX 5080 16 GB | Intel Core Ultra 9 285K |

All three used Python 3.12, torch 2.15.0+cu132 and NVIDIA driver 595.99.02. Each folder has:
- `seed_<s>/eval.log`: the evaluation of each retrained seed;
- `committed/eval.log`: the evaluation of the released checkpoints;
- `timing/`: the two timing runs;
- `environment.txt`: the hardware and software, and SHA-256 hashes of the dataset and the split. These hashes are the same on all three machines.

`runs.csv` and `summary.txt` are the output of step 4 on these folders.

The RTX 4060 and RTX 5070 runs were made with an earlier version of the code, which printed its logs in Spanish. The training code was the same. Those runs were then evaluated again with the final hip SLERP clip of 0.5 (Table 2). `pool_runs.py` reads both languages. The emoji symbols that older versions of the code printed were removed from all the logs, to match the current output; no values were changed.

To check that your copy of the dataset is the one we used, compare its hash with `dataset_sha256` in `environment.txt`:

```bash
(cd DataSet && find . -type f | LC_ALL=C sort | xargs -d '\n' sha256sum | sha256sum)
# 8fbb39c3304fef2d66608b38ffb0236e8f9bfff455ac125d5a72c689a458c430
```

## Other entry points

All of these run from the package root, inside the environment (`source .venv/bin/activate`):

```bash
python process_all.py                          # analytical pipeline over the whole dataset (Results/)
python -m models.nn_tcn_lite                    # train one network (likewise for the other modules in models/)
python evaluate_full_neural_vs_analytical.py    # evaluation with the checkpoints currently in nn-results/
```

Unlike the scripts in `reproducibility/`, these write into the package itself (`nn-results/`, `Results/`). See `docs/CODE_GUIDE.md` for every script and its options, and `docs/REPRODUCIBILITY.md` for the exact training commands and the history of the released checkpoints.
