> **Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs**
>
> Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
>
> Universidad de Guanajuato, Mexico, 2026-2027.
>
> Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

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
| `models/nn_tcn_lite.py` | TCN Lite and its loss (Sec. III-F, Eqs. (4)–(5)); TTL Lite and the Transformer each hold an identical copy of the loss |
| `models/nn_ttl_lite.py` | TTL Lite (TCN + Transformer Lite) |
| `models/nn_transformer_multitask.py` | MultiTask Transformer (convolutional front end, BiLSTM, self-attention) |
| `models/nn_pivot_classifier.py` | PivotNet: support-foot classifier of the static modular network |
| `models/nn_static_pivot.py` | PoseNet: pose relative to the support foot, and step-chaining of the static network |
| `models/nn_transpose.py` | TransPose-style network (Sec. III-F, Table IV) |
| `train_all.sh` | Training settings of each network (window, strides, batch size, learning rate, epochs, patience); called by the training scripts |

## Training

| File | Role |
|---|---|
| `revision/train_run.sh` | Trains one network per seed in its own snapshot under `runs/3d/` (restartable) |
| `revision/queue_arch.sh` + `revision/arch_jobs_*.txt`, `revision/abl_jobs_stage4.txt` | Queues of the architecture search and of the ablations (Secs. III-F and IV-G), which can be split across machines |
| `revision/run_transpose.sh` | Trainings of the TransPose-style network |
| `reproducibility/train_networks.sh`, `ablations.sh`, `arch_search.sh`, `cutoff_check.sh` | Entry points that call the scripts above with the settings of the paper |

## Evaluation and analyses

| File | Role | Paper |
|---|---|---|
| `revision/common.py` | Shared evaluation: run selection with the divergence rule, checkpoint loaders, test or validation trials, metrics, input perturbations. Outputs go to `runs/revision3d_leg/`. | |
| `evaluate_full_neural_vs_analytical.py` | Evaluation of every method on the test trials, called once per seed slot | Table III |
| `revision/eval_seeds3d.py`, `reproducibility/aggregate_seeds.py` | The five seed slots, and their aggregation | Table III |
| `revision/tune3d.py`, `tune3d_gain.py`, `sensitivity.py` | Hyperparameter selection of the analytical pipeline on the training subjects, and its sensitivity | Sec. III-E |
| `revision/analysis_main.py` | Per-subject errors, bootstrap intervals, tests, drift per metre, gait parameters, per-trial endpoints | Table V; Secs. IV-A, IV-C, IV-D, IV-E and V |
| `revision/baselines.py` | Strapdown and ZUPT baselines; ablation of the analytical pipeline | Table VI |
| `revision/ablation4.py` | Ablations of TCN Lite and the Transformer | Secs. III-F, IV-G |
| `revision/cutoff_check.py` | Input-cutoff screening of TCN Lite on the validation subjects | Sec. III-F |
| `revision/arch_grid.py`, `arch_search.py` | Architecture search: candidates, scoring and selection | Secs. III-F, IV-G |
| `revision/eval_transpose.py`, `timing_transpose.py` | TransPose-style network: accuracy and inference time | Table IV, Sec. IV-B |
| `revision/robustness.py` | Simulated misplacement, causal filter, tape-measured lengths | Sec. IV-G |
| `revision/eval3d.py` | Reference quality (incl. the hip-separation ratio κ, the training median of s/d_h), segment lengths, heading-aligned and per-axis errors | Secs. III-B, III-D and IV-G |
| `revision/reference_dataset.py`, `observed.py` | Dataset statistics, anthropometry, marker detection, synchronization check, accelerometer saturation; scoring of observed frames only | Secs. III-B and III-D |
| `revision/subject21.py` | Features of the test subjects against the training subjects | Sec. V |
| `revision/resources.py` | Memory and processor load | Sec. V |
| `benchmark_timing.py` | Latency | Table II |
| `generate_manuscript_figures.py` | Figs. 2–4, and the values in their captions and in Secs. IV-C, IV-D and IV-E that it prints | Figs. 2–4 |

## Reproduction scripts

`reproducibility/` holds the entry points: environment, dataset download, trainings, testing, tables and figures, and `reproduce_all.sh`, which runs them in order. [`reproducibility/README.md`](../reproducibility/README.md) lists them.
