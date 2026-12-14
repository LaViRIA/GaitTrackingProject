# Code guide

What each file of the package does. The [README](../README.md) explains how to reproduce the paper and maps every table and figure to its command; this guide is for readers who want to find their way in the code. Run every command from the package root.

## Inputs

| File | Role |
|---|---|
| `DataSet/<subject>/mcd-<n>.csv` | Raw readings of the four IMUs (right and left thigh `RF`, `LF`; right and left shank `RT`, `LT`), with the participant's measurements in the header |
| `DataSet/<subject>/arUcos-<n>.csv` | Timestamped 3D poses of the five ArUco markers, synchronized with the IMUs |
| `data_split.json` | Split by subject: 20 training, 5 validation, 5 test subjects |
| `generate_split.py` | How `data_split.json` was drawn (random shuffle, seed 32345) |

## Methods

| File | Role |
|---|---|
| `process_all.py` | The analytical pipeline (Section 3.4): input filter, rest calibration (Rodrigues), Madgwick filter or EKF, PCA heading alignment, SLERP pelvis, kinematic chain, support-foot selection. It is also the library that reads the data files, imported by every other script. |
| `revision/gt3d.py` | The 3D optical reference (Section 3.2, Supplementary Section S6): joint centres from the marker poses, constructed far hip |
| `models/targets3d.py` | Training targets against the 3D reference, leg-length scaling, rotation augmentation, the hip gain `K_HIP`, architecture overrides (`GAIT_ARCH`) |
| `models/nn_tcn_lite.py` | TCN Lite, and the loss shared by the sequence models (Section 3.6, Equation 10) |
| `models/nn_ttl_lite.py` | TTL Lite (TCN + Transformer Lite) |
| `models/nn_transformer_multitask.py` | MultiTask Transformer (convolutional front end, BiLSTM, self-attention) |
| `models/nn_pivot_classifier.py` | PivotNet: support-foot classifier of the static modular network |
| `models/nn_static_pivot.py` | PoseNet: pose relative to the support foot, and step-chaining of the static network |
| `models/nn_transpose.py` | TransPose-style network (Section 3.6, Table 6) |
| `train_all.sh` | Training settings of each network (window, strides, batch size, learning rate, epochs, patience); called by the training scripts |

## Training

| File | Role |
|---|---|
| `revision/train_monster.sh` | Trains one network per seed in its own snapshot under `runs/3d/` (restartable) |
| `revision/queue_arch.sh` + `revision/arch_jobs_*.txt`, `revision/abl_jobs_stage4.txt` | Queues of the architecture search and of the ablations of Table S2, which can be split across machines |
| `revision/run_transpose.sh` | Trainings of the TransPose-style network |
| `reproducibility/train_networks.sh`, `ablations.sh`, `arch_search.sh`, `cutoff_check.sh` | Entry points that call the scripts above with the settings of the paper |

## Evaluation and analyses

| File | Role | Paper |
|---|---|---|
| `revision/common.py` | Shared evaluation: run selection with the divergence rule, checkpoint loaders, test or validation trials, metrics, input perturbations. Outputs go to `runs/revision3d_leg/`. | |
| `evaluate_full_neural_vs_analytical.py` | Evaluation of every method on the test trials, called once per seed slot | Table 4 |
| `revision/eval_seeds3d.py`, `reproducibility/aggregate_seeds.py` | The five seed slots, and their aggregation | Table 4 |
| `revision/tune3d.py`, `tune3d_gain.py`, `sensitivity.py` | Hyperparameter selection of the analytical pipeline on the training subjects, and its sensitivity | Tables 3 and S1 |
| `revision/analysis_main.py` | Per-subject errors, bootstrap intervals, tests, drift per metre, gait parameters, per-trial endpoints | Tables 5 and 7; Sections 4.1, 4.3--4.5, 5 |
| `revision/baselines.py` | Strapdown and ZUPT baselines; ablation of the analytical pipeline | Table 8 |
| `revision/ablation4.py` | Ablations of TCN Lite and the Transformer | Table S2 |
| `revision/pilot3d.py` | Augmentation pilot | Supplementary Section S2 |
| `revision/cutoff_check.py` | Input-cutoff screening of TCN Lite on the validation subjects | Supplementary Section S2 |
| `revision/arch_grid.py`, `arch_search.py`, `arch_figure.py` | Architecture search: candidates, scoring and selection, Figure S1 | Table S3, Figure S1 |
| `revision/eval_transpose.py`, `timing_transpose.py` | TransPose-style network: accuracy and inference time | Table 6, Section 4.2 |
| `revision/robustness.py` | Simulated misplacement, causal filter, tape-measured lengths | Section 4.8, Table S4 |
| `revision/eval3d.py` | Reference quality, heading-aligned and per-axis errors, joint-centre insets | Section 4.8, Table S5, Supplementary Section S6 |
| `revision/reference_dataset.py`, `observed.py` | Dataset statistics, anthropometry, marker detection, synchronization check, accelerometer saturation; scoring of observed frames only | Sections 3.2 and 4.6, Supplementary Section S6, Table S6 |
| `revision/subject21.py` | Features of the test subjects against the training subjects | Section 5 |
| `revision/resources.py`, `benchmark_timing.py` | Memory and processor load; latency | Table 2, Supplementary Section S7 |
| `generate_manuscript_figures.py` | Figures 2–6, and the values of Sections 4.4 and 4.5 that it prints | Figures 2–6 |

## Reproduction scripts

`reproducibility/` holds the entry points: environment, dataset download, trainings, testing, tables and figures, and `reproduce_all.sh`, which runs them in order. [`reproducibility/README.md`](../reproducibility/README.md) lists them. `reproducibility/package_3d_runs.py` documents how `released_runs/3d/` was made from our runs.
