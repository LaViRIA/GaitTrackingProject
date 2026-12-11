# Lower-limb gait reconstruction from four IMUs: reproducibility package

This package holds the code, the trained networks and the reference results of the paper. It reconstructs the 3D trajectories of the six lower-limb joints (hips, knees, ankles) from four inertial sensors on the thighs and shanks. It compares an analytical kinematic pipeline, integration baselines, five neural networks and a TransPose-style network, against a 3D optical reference built from ArUco markers filmed by one camera.

Table, figure and section numbers below refer to the paper. Every command runs from the package root.

## Contents

```
README.md                              This file
requirements.txt                       Python dependencies (torch is installed separately, see setup)
data_split.json                        Fixed split by subject: 20 train / 5 validation / 5 test
process_all.py                         Analytical pipeline (Madgwick filter, PCA, SLERP pelvis, kinematic chain, support foot)
evaluate_full_neural_vs_analytical.py  Evaluation of all methods on the test subjects
train_all.sh                           Trains the networks of one run (called by the queue scripts)
benchmark_timing.py                    Latency benchmark (Table 2)
generate_manuscript_figures.py         Figures 2-6
models/                                The networks: TCN Lite, TTL Lite, Transformer, static network, stance-foot
                                       classifier, TransPose-style network; targets3d.py builds the 3D training targets
revision/                              The 3D reference (gt3d.py), the training queues and every analysis of the paper
released_runs/3d/                      The trained networks of the paper (120 runs; see "Released networks")
reference_results/revision3d_leg/      Our outputs of every analysis below, for comparison with yours
reproducibility/                       Environment setup, restore of the released runs, figures, timing, aggregation
nn-results/, reference_results/rtx*    Networks and results of an earlier draft (sagittal reference; see the last section)
docs/                                  CODE_GUIDE.md (each script), REPRODUCIBILITY.md (training notes of the earlier draft)
SHA256SUMS                             Checksums of every file (check with: sha256sum -c SHA256SUMS)
```

## Requirements

- Linux with Python 3.12 managed by [uv](https://docs.astral.sh/uv/). Install uv with `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- Evaluation, the analyses, timing and the figures run on a CPU. Training needs an NVIDIA GPU (we used RTX 4060, 5070 and 5080 cards).
- About 1 GB of disk for the environment.

Create the environment with `reproducibility/setup_env.sh` (it installs the torch build that matches your CUDA driver, or the CPU build).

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

Each subject folder has, for every trial, an IMU file `mcd-<n>.csv` and a marker file `arUcos-<n>.csv`. To keep the dataset elsewhere, set `DATASET=/path/to/DataSet` for the shell scripts, or pass `--dataset` to the Python scripts. To check that your copy is the one we used:

```bash
(cd DataSet && find . -type f | LC_ALL=C sort | xargs -d '\n' sha256sum | sha256sum)
# 8fbb39c3304fef2d66608b38ffb0236e8f9bfff455ac125d5a72c689a458c430
```

## Settings of the paper

The Python code defaults to the settings of the paper, set by environment variables:

| Variable | Paper value (default) | Meaning |
|---|---|---|
| `GAIT_GT_MODE` | `3d` | Optical reference: joint centres in 3D from the marker poses (`revision/gt3d.py`). `sagittal` selects the earlier draft's reference. |
| `GAIT_MAIN_TAG` | `leg` | Main runs are `runs/3d/<net>_aug15_leg_s<seed>`; analysis outputs go to `runs/revision3d_leg/`. |
| `GAIT_LEG_SCALE` | `1` in 3D mode | Pose targets in units of the leg length (Section 3.6). |
| `GAIT_ROT_AUG_DEG` | `0` | Rotation augmentation during training. **The paper uses 15**; the training queues below set it, so do not call `train_all.sh` or `python -m models.<net>` directly to reproduce the paper's networks. |

The trained networks are found in `runs/3d/` (`revision/common.py`). Five seeds are trained per network (42, 1, 2, 3, 4). A run whose best validation loss exceeds 3 times the median of its network is treated as diverged and replaced by a spare seed (5, 6, 7), as stated in the paper.

## Released networks

`released_runs/3d/` holds the trained networks behind Tables 5–12 and Figures 2–6 (51 MB): the five main runs of TCN Lite, TTL Lite and the Transformer (and the three spare Transformer seeds), the static network and stance-foot classifier, the 81 runs of the ablations of Table 8, and the five runs of the selected TransPose-style network of Table 9. They also include the six TCN Lite runs of the augmentation pilot (Section 3.6), whose scores were not archived (`GAIT_MAIN_TAG="" .venv/bin/python -m revision.pilot3d` computes them). Each run keeps its checkpoint, its training log (reduced to one line per epoch) and the command that trained it. Copy them to `runs/3d/` with

```bash
reproducibility/restore_3d_runs.sh      # existing runs in runs/3d/ are left untouched
```

Not released, because of their size: the 240 trainings of the architecture search (about 220 MB) and the full-width TransPose variant (16 MB per run). Their scores are in `reference_results/revision3d_leg/`, and they can be retrained with the commands of "Retraining".

## Reproducing the tables and figures

With the dataset in place, the environment created and the released runs restored, each command below reproduces one item of the paper on a CPU. Outputs go to `runs/revision3d_leg/` unless stated; compare them with the file of the same name in `reference_results/revision3d_leg/`. Prefix the Python commands with `.venv/bin/python -m`.

| Paper | Command | Output |
|---|---|---|
| Table 2 (latency) | `reproducibility/timing.sh` | `runs/timing/` (compare the ratios; times depend on the CPU) |
| Section 3.2 (detection rates, marker distances, synchronization check, durations) | `GAIT_GT_MODE=sagittal` + `revision.reference_dataset` | `runs/revision/reference_dataset.md` (reference: `reference_results/revision/`) |
| Section 3.2 (3D segment lengths, joint-centre insets) | `revision.eval3d` | `eval3d.md` |
| Section 3.2 (scoring only observed frames) | `revision.observed` | `observed.md` |
| Table 3 (analytical hyperparameters) | `revision.tune3d`, then `revision.tune3d_gain` | `tune3d.md`, `tune3d_gain.json` |
| Table 4 (sensitivity) | `revision.sensitivity` | `sensitivity.md` |
| Table 5 (global accuracy) | `revision.eval_seeds3d`, then `reproducibility/aggregate_seeds.py runs/3d_eval_leg/slot* --diverged-above inf --json runs/revision3d_leg/aggregate3d.json` | `runs/3d_eval_leg/slot*/eval.log`, `aggregate3d.json` |
| Table 6, Sections 4.2, 4.7, 4.9 (per subject, bootstrap, tests, gait phase, drift per metre) | `revision.analysis_main` | `analysis_main.md` |
| Table 7 (integration baselines, analytical ablation) | `revision.baselines` | `baselines.md` |
| Table 8 (ablations of TCN Lite and the Transformer) | `revision.ablation4` | `ablation4.md` |
| Table 9 (TransPose-style network) | `revision.eval_transpose test`, then `TP_FUSION=ve` with the same command (velocity network only) | `transpose_test.md`, `transpose_test_ve.md` |
| Section 4.5 (inference time, TransPose-style vs TCN Lite) | `revision.timing_transpose` | printout (the paper: 0.33 vs 1.23 ms, ratio 3.7, Intel Core i7-13620H) |
| Table 10, Figure 5 (gait parameters, Bland–Altman) | `revision.analysis_main`; `reproducibility/figures.sh` | `analysis_main.md`; `runs/figures3d/figs.log` |
| Table 11 (misplacement, online operation) | `revision.robustness` | `robustness.md` |
| Table 12, Section 4.11 (heading alignment, per-axis errors) | `revision.eval3d` | `eval3d.md` |
| Table A1, Figure A1 (architecture search) | needs the retrained search (see "Retraining"); the figure alone: `revision.arch_figure OUT.png reference_results/revision3d_leg` | `arch_final.md`, `arch_test_winners.md` |
| Figures 2–6 | `reproducibility/figures.sh` | `runs/figures3d/v2_manuscript/figures/` (the script lists which file is which figure) |
| Section 5 (Subject 21) | `revision.subject21` | `subject21.md` |
| Section 5 (weights, memory, processor load) | `GAIT_GT_MODE=sagittal` + `revision.resources` (the network sizes do not depend on the reference) | `runs/revision/resources.md` (reference: `reference_results/revision/`) |

`arch_test_summary.md` in the reference results is a hand-written summary of the three stages of the architecture search.

The networks are not bit-reproducible across machines (mixed precision and non-deterministic cuDNN kernels), but the analyses above are deterministic given the released checkpoints, apart from timing.

## Retraining

The networks of the paper were trained with the queue scripts below, each of which runs every training in its own snapshot of the package under `runs/3d/<run>/` and can be restarted (finished runs, marked by `DONE`, are skipped). `JOBS` is the number of concurrent trainings on one GPU (each needs about 1.1 GB of GPU memory).

| Runs | Command | Trainings |
|---|---|---|
| Main runs of TCN Lite, TTL Lite, Transformer (+ spare seeds 5–7 of the Transformer) | `revision/queue_leg3d.sh main JOBS` | 18 |
| Static network and stance-foot classifier | `revision/queue_leg3d.sh aux JOBS` | 10 |
| Ablations of Table 8 | `revision/queue_arch.sh revision/abl_jobs_stage4.txt 0 1` | 81 |
| TransPose-style network (Table 9) | `revision/run_transpose.sh . JOBS "tps:42 tps:1 tps:2 tps:3 tps:4 tp:42 tp:1 tp:2 tp:3 tp:4"` | 10 |
| Architecture search, stage 1 (screen, 3 seeds) | `revision/queue_arch.sh revision/arch_jobs_stage1a.txt 0 1`, then `…stage1b.txt 0 1` | 222 |
| Architecture search, stage 2 (finalists, seeds 3 and 4) | `revision/queue_arch.sh revision/arch_jobs_stage2.txt 0 1` | 18 |
| Augmentation pilot (Section 3.6; before the leg-length scaling) | `revision/train_monster.sh JOBS tcn "0 15" "42 1 2" GAIT_LEG_SCALE=0`, scored by `GAIT_MAIN_TAG="" .venv/bin/python -m revision.pilot3d` | 6 |

`queue_arch.sh JOBFILE HOSTIDX NHOSTS` splits a job file across machines: on each of N machines with the same package and dataset, run it with `HOSTIDX` = 0 … N−1, then collect the run folders in one `runs/3d/`.

Scoring of the architecture search (validation subjects only, then the test subjects once for the selected architectures):

```bash
.venv/bin/python -m revision.arch_search stage1 "42 1 2" stage1a stage1b tcn:base trans:base ttl:base
.venv/bin/python -m revision.arch_search final "42 1 2 3 4" stage2 tcn:base trans:base ttl:base
.venv/bin/python -m revision.arch_search test_winners "42 1 2 3 4" tcn:d6_w1_h24 trans:h12_a2_l2 ttl:w05_h8_a2 \
    tcn:base trans:base ttl:base --split test_subjects
.venv/bin/python -m revision.eval_transpose val      # selects the TransPose-style variant on validation data
```

After retraining, the commands of the previous section evaluate your runs instead of the released ones.

## Scripts of earlier drafts

The paper was preceded by a draft evaluated against a sagittal-plane reference (every joint on a fixed plane at ±half the hip width) and by an intermediate 3D draft without leg-length scaling. The following files belong to those drafts and are not used for the results of the paper; scripts marked "EARLIER DRAFT" in their header are among them:

- `nn-results/` (released checkpoints of the sagittal draft) and `nn-results/representative_seed2/`;
- `reference_results/rtx4060/`, `rtx5070/`, `rtx5080/`, `runs.csv`, `summary.txt`: five trainings of each network on each of three computers with different GPUs. The paper (Section 3.7) cites them for the absence of a GPU effect (one-way ANOVA, all p ≥ 0.47); `reproducibility/pool_runs.py reference_results/rtx*` recomputes it;
- `reproducibility/evaluate_committed.sh`, `multiseed.sh` (sagittal mode by default), `experiment_matrix.py` and `experiment_matrix_tcn.py` (the earlier grid searches), `analyze_results.py`;
- `revision/queue_monster3d.sh`, `ablation_tcn.sh`, `ablation_extra.sh`, `ablation_summary.py`, `train_local.sh`, `robustness_aug.py`, `fig_robustness.py`, `sanity.py`, and the `ablation` role of `revision/queue_leg3d.sh` (an earlier TCN Lite loss ablation, replaced by that of Table 8);
- `revision/cross_sagittal.py` (sagittal-trained networks scored against the 3D reference) and `revision/build_report.py` (internal report).

To run the sagittal workflow, set `GAIT_GT_MODE=sagittal` (the scripts `evaluate_committed.sh`, `multiseed.sh` and `timing.sh` default to it). `docs/REPRODUCIBILITY.md` documents its training commands and the history of its checkpoints.
