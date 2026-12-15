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
| `process_all.py` | The analytical pipeline (Sec. III-D): input filter, rest calibration (Rodrigues), Madgwick filter or EKF, PCA heading alignment, SLERP pelvis, kinematic chain, support-foot selection. It is also the library that reads the data files, imported by every other script. |
| `revision/gt3d.py` | The 3D optical reference (Sec. III-B): joint centres from the marker poses, constructed far hip |
| `models/targets3d.py` | Training targets against the 3D reference, leg-length scaling, rotation augmentation, the hip gain `K_HIP`, architecture overrides (`GAIT_ARCH`) |
| `models/nn_tcn_lite.py` | TCN Lite, and the loss shared by the sequence models (Sec. III-F, Eq. (3)) |
| `models/nn_ttl_lite.py` | TTL Lite (TCN + Transformer Lite) |
| `models/nn_transformer_multitask.py` | MultiTask Transformer (convolutional front end, BiLSTM, self-attention) |
| `models/nn_pivot_classifier.py` | PivotNet: support-foot classifier of the static modular network |
| `models/nn_static_pivot.py` | PoseNet: pose relative to the support foot, and step-chaining of the static network |
| `models/nn_transpose.py` | TransPose-style network (Sec. III-F, Table IV) |
| `train_all.sh` | Training settings of each network (window, strides, batch size, learning rate, epochs, patience); called by the training scripts |

## Training

| File | Role |
|---|---|
| `revision/train_monster.sh` | Trains one network per seed in its own snapshot under `runs/3d/` (restartable) |
| `revision/queue_arch.sh` + `revision/arch_jobs_*.txt`, `revision/abl_jobs_stage4.txt` | Queues of the architecture search and of the ablations (additional results, not in the paper), which can be split across machines |
| `revision/run_transpose.sh` | Trainings of the TransPose-style network |
| `reproducibility/train_networks.sh`, `ablations.sh`, `arch_search.sh`, `cutoff_check.sh` | Entry points that call the scripts above with the settings of the paper |

## Evaluation and analyses

| File | Role | Paper |
|---|---|---|
| `revision/common.py` | Shared evaluation: run selection with the divergence rule, checkpoint loaders, test or validation trials, metrics, input perturbations. Outputs go to `runs/revision3d_leg/`. | |
| `evaluate_full_neural_vs_analytical.py` | Evaluation of every method on the test trials, called once per seed slot | Table III |
| `revision/eval_seeds3d.py`, `reproducibility/aggregate_seeds.py` | The five seed slots, and their aggregation | Table III |
| `revision/tune3d.py`, `tune3d_gain.py`, `sensitivity.py` | Hyperparameter selection of the analytical pipeline on the training subjects, and its sensitivity | additional results (not in the paper) |
| `revision/analysis_main.py` | Per-subject errors, bootstrap intervals, tests, drift per metre, gait parameters, per-trial endpoints | Table V; Secs. IV-A, IV-C, IV-E and V |
| `revision/baselines.py` | Strapdown and ZUPT baselines; ablation of the analytical pipeline | Table VI |
| `revision/ablation4.py` | Ablations of TCN Lite and the Transformer | additional results (not in the paper) |
| `revision/pilot3d.py` | Augmentation pilot | additional results (not in the paper) |
| `revision/cutoff_check.py` | Input-cutoff screening of TCN Lite on the validation subjects | additional results (not in the paper) |
| `revision/arch_grid.py`, `arch_search.py`, `arch_figure.py` | Architecture search: candidates, scoring and selection, figure | additional results (not in the paper) |
| `revision/eval_transpose.py`, `timing_transpose.py` | TransPose-style network: accuracy and inference time | Table IV, Sec. IV-B |
| `revision/robustness.py` | Simulated misplacement, causal filter, tape-measured lengths | Sec. IV-G |
| `revision/eval3d.py` | Reference quality, heading-aligned and per-axis errors, joint-centre insets | Sec. IV-G |
| `revision/reference_dataset.py`, `observed.py` | Dataset statistics, anthropometry, marker detection, synchronization check, accelerometer saturation; scoring of observed frames only | Secs. III-B and III-D |
| `revision/subject21.py` | Features of the test subjects against the training subjects | Sec. V |
| `revision/resources.py`, `benchmark_timing.py` | Memory and processor load; latency | Table II |
| `generate_manuscript_figures.py` | Figs. 2–5, and the values of Secs. IV-D and IV-E that it prints | Figs. 2–5 |

## Reproduction scripts

`reproducibility/` holds the entry points: environment, dataset download, trainings, testing, tables and figures, and `reproduce_all.sh`, which runs them in order. [`reproducibility/README.md`](../reproducibility/README.md) lists them. `reproducibility/package_3d_runs.py` documents how `released_runs/3d/` was made from our runs.
