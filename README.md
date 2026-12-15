# Lower-limb gait reconstruction from four IMUs: reproducibility package

This package holds the code, the trained networks and the reference results of the paper. The method reconstructs the 3D trajectories of the six lower-limb joints (hips, knees and ankles) from four inertial sensors worn on the thighs and shanks.

The paper compares several methods against a 3D optical reference, built from ArUco markers filmed by one camera:

- an analytical kinematic pipeline;
- integration baselines;
- five neural networks;
- a TransPose-style network.

Table, figure and section numbers below refer to the paper (Roman numerals for tables and sections, e.g. IV-B is Section IV-B). The paper has no supplementary material: outputs marked "additional results (not in the paper)" are extra analyses that the scripts also produce. Run every command from the package root, which is the folder that holds this README.

## Quick start

```bash
reproducibility/setup_env.sh                  # Python environment in .venv/ (needs uv, see Requirements)
reproducibility/get_dataset.sh                # downloads the dataset from OSF and unpacks it as DataSet/
reproducibility/reproduce_all.sh released     # every table and figure from the released networks (CPU, ~30 min)
```

When it finishes, open `runs/revision3d_leg/INDEX.md`. It lists every table and figure of the paper, the file that now holds it, and the reference file to compare it with.

## Choosing how far to reproduce

Pick one of three levels. Each is a single command, and each one includes the steps of the level above it.

| Option | Command | What it does | Hardware | Time on one machine* |
|---|---|---|---|---|
| **A. Evaluate the released networks** | `reproducibility/reproduce_all.sh released` | Scores our trained networks and recomputes every table and figure of the paper. The architecture-search tables and figure (additional results, not in the paper) are drawn from our saved architecture-search scores. | CPU | ~30 min |
| **B. Retrain the networks** | `reproducibility/reproduce_all.sh retrain` | Retrains every network of the paper with the architectures it reports, including the ablations, the TransPose-style network, the augmentation pilot and the input-cutoff check (the ablations, pilot and cutoff check are additional results (not in the paper); 135 trainings). Then runs A on your networks. | NVIDIA GPU | ~10.5 h |
| **C. Full study** | `reproducibility/reproduce_all.sh full` | B, plus the architecture search (additional results, not in the paper; 240 more trainings), scored on the validation subjects and then once on the test subjects. | NVIDIA GPU | ~25–30 h |

\* The training times were measured on an RTX 5070 running 6 trainings in parallel, and option A on an Intel Core i7-13620H laptop (10 cores) without a GPU. Single trainings vary by up to 2–3×.

**Which one to choose:**

- To check that the reported numbers follow from the data and the trained networks, choose **A**.
- To check that the training procedure gives networks of the same accuracy, choose **B**.
- Choose **C** only if you want to check the choice of architectures itself.

The trainings are not bit-reproducible across machines, because of non-deterministic cuDNN kernels. Retrained networks therefore match the paper within the spread over seeds, not to the last digit.

**Running parts of the study.** Each stage also has its own script. All of them can be restarted: run the same command again after an interruption, and finished trainings (marked by a `DONE` file) are skipped.

| Stage | Script | Paper items | Hardware |
|---|---|---|---|
| Dataset | `reproducibility/get_dataset.sh` | | |
| Released networks | `reproducibility/restore_3d_runs.sh` (copies `released_runs/3d/` to `runs/3d/`) | | |
| Trainings | `reproducibility/train_networks.sh [main] [aux] [transpose] [pilot]` | Networks behind Tables III–VI and Figs. 2–5, and the additional results (not in the paper) (ablations, augmentation pilot) | GPU |
| Architecture search | `reproducibility/arch_search.sh [train1] [score1] [train2] [score2] [test]` | Architecture-search tables and figure (additional results, not in the paper; the figure is drawn by the tables-and-figures script) | GPU, then CPU |
| Ablations | `reproducibility/ablations.sh` | The ablation networks (additional results, not in the paper) | GPU |
| Input-cutoff check | `reproducibility/cutoff_check.sh [train] [score]` | Input cutoff of the networks, validation subjects (additional results, not in the paper) | GPU, then CPU |
| Testing | `reproducibility/test_networks.sh [main] [ablations] [transpose] [pilot]` | Tables III and IV; Sec. IV-B; ablations and augmentation pilot (additional results, not in the paper) | CPU |
| Tables and figures | `reproducibility/tables_figures.sh [tune] [reference] [analyses] [timing] [figures] [index]` | Tables II, V and VI; Figs. 2–5; Secs. III-B, IV-B and V; also additional results (not in the paper) (sensitivity, robustness, dataset statistics, resources) | CPU |

Run without arguments, a script does all of its steps. The header of each script describes its steps, outputs and durations. Typical orders are:

- **Retraining only the main networks:**

  ```bash
  reproducibility/train_networks.sh main aux
  reproducibility/test_networks.sh main
  reproducibility/tables_figures.sh
  ```

- **Adding the ablations to the released networks:**

  ```bash
  reproducibility/restore_3d_runs.sh
  reproducibility/ablations.sh
  reproducibility/test_networks.sh ablations
  ```

  Restoring never overwrites a run that already exists in `runs/3d/`. You can therefore mix released and retrained runs: whatever is in `runs/3d/` is evaluated.

## Requirements

- **Software:** Linux, with Python 3.12 managed by [uv](https://docs.astral.sh/uv/). Install uv with `curl -LsSf https://astral.sh/uv/install.sh | sh`. Then create the environment with `reproducibility/setup_env.sh`. It installs the torch build that matches your CUDA driver, or the CPU build if there is no GPU.
- **Hardware for options B and C:** an NVIDIA GPU. We used RTX 4060, 5070 and 5080 cards.
  - Each training needs about 1.1 GB of GPU memory.
  - The scripts run 6 trainings at a time. Change this with `JOBS=<n>` for `train_networks.sh`, or `LANES=<n>` (trainings per job, 2 jobs at a time) for `arch_search.sh` and `ablations.sh`.
  - Training on a CPU alone would take weeks.
- **Hardware for evaluation:** a CPU is enough for the evaluation, the analyses, the timing and the figures. If a GPU is present, it is used, and the reference files are reproduced up to the last digit (see "Where the results go").
- **Disk:** about 1 GB for the environment, 20 MB for the zipped dataset (60 MB unpacked), and 51 MB for the released networks once restored to `runs/3d/`. Every training keeps a snapshot of the code with its results (about 25 MB), so option B adds about 3.5 GB and option C about 6 GB more.

## Dataset

The dataset is in the public OSF repository cited in the footnote of the paper's title page: **https://osf.io/xkduy**.

- **File:** `DataSet_GaitFromIMU.zip`, 20.2 MB.
- **SHA-256:** `0d6501d4ba9848967068187e10fcba4f70984d7ae3f0815241a9e4bf00f0478e`.

**What it contains.** For each trial, the raw readings of the four IMUs with the participant's measurements in the file header (`mcd-<n>.csv`), and the timestamped 3D poses of the five ArUco markers (`arUcos-<n>.csv`), already synchronized with the IMUs. The camera calibration, the marker pose estimation and the camera–IMU synchronization were done before the dataset was assembled; their code is not part of this package. Every result of the paper is computed from these two files per trial.

**The automatic way.** `reproducibility/get_dataset.sh` downloads the zip, checks it, unpacks it, and checks the unpacked files. If you downloaded the zip by hand, put it in the package root first and run the script.

**By hand.** Run, from the package root:

```bash
curl -L -o DataSet_GaitFromIMU.zip https://osf.io/download/t94gb/    # or download it from https://osf.io/xkduy
sha256sum DataSet_GaitFromIMU.zip                                     # must match the value above
unzip -q DataSet_GaitFromIMU.zip
mv DataSet_Final/DataSet ./DataSet     # the zip stores the subjects under DataSet_Final/DataSet/
```

**Where it must end up.** The subject folders must be directly under `DataSet/`, next to this README:

```
<package root>/
├── README.md
├── reproducibility/
├── revision/
├── ...
├── DataSet/                  <- the dataset, one folder per subject
│   ├── 1/                       mcd-<n>.csv (IMUs) and arUcos-<n>.csv (markers), one pair per trial
│   ├── 2/
│   └── ... 30/
└── DataSet_Final/Readme.md   <- left behind by unzip: the description of the file format
```

**Keeping the data elsewhere.** The training scripts accept `DATASET=/path/to/DataSet`. The evaluation scripts read `DataSet/` at the package root, so make a link there: `ln -s /path/to/DataSet DataSet`.

**Checking your copy.** To confirm that your copy is the one we used:

```bash
(cd DataSet && find . -type f | LC_ALL=C sort | xargs -d '\n' sha256sum | sha256sum)
# 8fbb39c3304fef2d66608b38ffb0236e8f9bfff455ac125d5a72c689a458c430
```

## Where the results go

| Folder | Contents |
|---|---|
| `runs/3d/<run>/` | One folder per trained network: a snapshot of the code, the checkpoint, the training log and `DONE`. Run names are listed in the headers of `train_networks.sh`, `arch_search.sh` and `ablations.sh`. |
| `runs/3d_eval_leg/slot<k>/eval.log` | Evaluation of every method for seed slot k (Table III) |
| `runs/revision3d_leg/` | Every table, as Markdown and JSON, and **`INDEX.md`**, which maps the paper's tables and figures to these files |
| `runs/figures3d/paper_output/figures/` | Figs. 2–5 (the header of `reproducibility/figures.sh` maps the file names to figure numbers) |
| `runs/timing/`, `runs/revision3d/` | Table II, and the augmentation pilot (additional results, not in the paper) |
| `runs/cutoff_check/` | The input-cutoff trainings (additional results, not in the paper; options B and C) |

**Reference outputs.** Our own outputs are in `reference_results/`, under the same file names as in `runs/`:

- `reference_results/revision3d_leg/`: every table, as Markdown and JSON, plus `eval_slots/` (the seed-slot `eval.log` files and `slots.json`, corresponding to `runs/3d_eval_leg/`). `arch_test_summary.md` is our hand-written summary of the architecture search.
- `reference_results/revision3d/pilot3d.json`: the augmentation pilot.
- `reference_results/figures3d/figs.log`: the values that the figure script prints (gait metrics of Sec. IV-E, the Sec. IV-D values of the median trial).
- `reference_results/timing/`: the latency measurements of Table II, on the two computers named there, with their hardware in `environment.txt`.

Most reference files were computed with the networks on a GPU. Three were computed on a CPU (an Intel Core i7-13620H laptop): `transpose_val*.md`, which also include the full-width TransPose runs of option B; `timing_transpose.txt`, the CPU inference comparison of Sec. IV-B; and `resources.md`, the memory and processor load measurements (additional results, not in the paper).

**Deterministic parts.** Given the same networks, the evaluation and the analyses are deterministic, apart from timing. Timing depends on the machine, so compare its ratios rather than its absolute values.

**GPU and CPU inference.** Our reference outputs were computed with the networks running on a GPU. On a CPU, rounding differs, and the error accumulates over the trajectory, so the numbers that involve a network move slightly:

- global MPJPE by at most 0.15 cm;
- p-values and figures by similarly small amounts.

The results that do not involve a network are identical: the analytical hyperparameter and sensitivity results, the analytical rows of Tables III and VI, and the dataset statistics. The architecture-search results come from our stored scores in option A. On a machine with an NVIDIA GPU, the evaluation uses it automatically. Another GPU, driver or library version can still change the last digit of a few network values (we observed differences of at most 0.01 cm in the MPJPE and 0.03 in p-values between two of our GPU computers).

## Settings of the paper

The code defaults to the settings of the paper, which are set by environment variables. The scripts above set them for you.

| Variable | Paper value | Meaning |
|---|---|---|
| `GAIT_GT_MODE` | `3d` (default, and the only value accepted) | Optical reference: joint centres in 3D from the marker poses (`revision/gt3d.py`). |
| `GAIT_MAIN_TAG` | `leg` (default) | Main runs are `runs/3d/<net>_aug15_leg_s<seed>`; analysis outputs go to `runs/revision3d_leg/`. |
| `GAIT_LEG_SCALE` | `1` (default in 3D mode) | Pose targets in units of the leg length (Sec. III-F). |
| `GAIT_ROT_AUG_DEG` | **15** (the default is 0) | Rotation augmentation during training. The training scripts set it, so do not call `train_all.sh` or `python -m models.<net>` directly to reproduce the paper's networks. |

The settings of each training (window, strides, batch size, learning rate, epochs, patience) are in `train_all.sh`, which the training scripts call. The command-line defaults of the modules in `models/` are not the paper's settings: `python -m models.nn_tcn_lite` without arguments, for example, trains with a 50-sample window for 300 epochs.

**Seeds and divergence.** Five seeds are trained per network: 42, 1, 2, 3 and 4. A run whose best validation loss exceeds 3 times the median of its network is treated as diverged, and is replaced by a spare seed (5, 6, 7), as stated in the paper. `runs/3d_eval_leg/slots.json` records the diverged main seeds and, under `spares`, the best validation loss of each spare seed and whether it diverged (for the Transformer, seed 3 and spare seed 7).

**Released models.** The per-trial analyses, Tables V and VI, the robustness tests, the heading and observed-frame analyses and Figs. 2–5 use one run per network: the run with the lowest validation loss among its five main seeds (TCN Lite 42, Transformer 5, TTL Lite 2, static network 42, pivot classifier 2; `revision/common.released_seed`). No test data enters this choice. Differences between networks are tested with Welch's t-test over runs (`aggregate3d.txt`); the ablations of the same network with a t-test paired by seed. The augmentation pilot is decided on the validation subjects; its test scores are reported in `pilot3d.json` under `test_subjects`.

## Released networks

`released_runs/3d/` (51 MB) holds the 120 trained networks behind Tables III–VI, Figs. 2–5 and the additional results not in the paper:

- the five main runs each of TCN Lite, TTL Lite and the Transformer, plus the three spare Transformer seeds;
- the static network and the stance-foot classifier;
- the 81 ablation runs (additional results, not in the paper);
- the five runs of the selected TransPose-style network (Table IV);
- the six runs of the augmentation pilot.

Each run keeps its checkpoint, its training log (reduced to one line per epoch; stored under `nn-results/train_logs/transpose.log` for the TransPose-style runs), and the command that trained it. `reproducibility/restore_3d_runs.sh` copies them to `runs/3d/`.

**Not released, because of their size:** the 240 trainings of the architecture search (about 220 MB), the full-width TransPose variant (16 MB per run) and the 10 trainings of the input-cutoff check. Their scores are in `reference_results/revision3d_leg/`. In option A, the TransPose files therefore contain the quarter-width rows only, and the cutoff check is not rerun. Option B retrains the TransPose variants and the cutoff check, and option C also the architecture search.

## Notes on the architecture search

The architecture search (additional results, not in the paper) proceeds in four stages:

1. **Stage 1a:** a capacity grid, 44 candidates with 3 seeds each.
2. **Stage 1b:** refinements around the best stage-1a candidates, 30 candidates with 3 seeds each.
3. **Stage 2:** the 3 finalists of each family get 2 more seeds.
4. **Test:** the selected architectures are scored once on the test subjects.

**Candidate lists are fixed in the repository.** The candidates of stage 1b and stage 2 are the ones our stage-1 ranking selected. They are listed in `revision/arch_grid.py` and in the job files `revision/arch_jobs_stage*.txt`, so a reproduction trains exactly the networks we trained. With retrained networks, the rankings in `arch_stage1.md` and `arch_final.md` can differ from ours within the seed spread. Compare them with the reference before reading the test step.

**The paper architectures are scored from the main runs.** The architectures of the paper are the `base` candidates of the search, and they are scored from the main runs. The search therefore needs the main runs first, which `reproduce_all.sh full` trains before it.

## Using several machines

`arch_search.sh` and `ablations.sh` can split their trainings across N machines that have the same package and dataset:

1. On machine i, run the training steps with `HOSTIDX=i NHOSTS=N` (i = 0 … N−1). For example: `HOSTIDX=1 NHOSTS=3 reproducibility/arch_search.sh train1`.
2. Copy all the `runs/3d/` folders to one machine.
3. Run the scoring steps there.

`train_networks.sh` runs on one machine.

## Paper item → command

The commands below are for running a single analysis by hand. Prefix the Python commands with `GAIT_GT_MODE=3d GAIT_MAIN_TAG=leg .venv/bin/python -m` (these are the defaults). Outputs go to `runs/revision3d_leg/` unless stated otherwise.

| Paper | Command | Output |
|---|---|---|
| Table II (latency) | `reproducibility/timing.sh` | `runs/timing/` |
| Sec. III-B (detection rates, marker distances, synchronization check, durations, anthropometry); Sec. III-D (accelerometer saturation) | `revision.reference_dataset` | `reference_dataset.md` |
| Sec. III-B (3D segment lengths, joint-centre insets); Sec. IV-G | `revision.eval3d` | `eval3d.md` |
| Sec. III-B (scoring only observed frames) | `revision.observed` | `observed.md` |
| Augmentation pilot (additional results, not in the paper) | `GAIT_MAIN_TAG=""` + `revision.pilot3d` | `runs/revision3d/pilot3d.json` |
| Analytical hyperparameters (additional results, not in the paper; the selection is described in Sec. III-E) | `revision.tune3d`, then `revision.tune3d_gain` | `tune3d.md`, `tune3d_gain.json` |
| Sensitivity of the analytical pipeline (additional results, not in the paper) | `revision.sensitivity` | `sensitivity.md` |
| Table III (global accuracy) | `revision.eval_seeds3d`, then `reproducibility/aggregate_seeds.py runs/3d_eval_leg/slot* --diverged-above inf --json runs/revision3d_leg/aggregate3d.json` | `runs/3d_eval_leg/slot*/eval.log`, `aggregate3d.json` |
| Table V, Secs. IV-A, IV-C and IV-D | `revision.analysis_main` | `analysis_main.md` |
| Table VI (integration baselines, analytical ablation) | `revision.baselines` | `baselines.md` |
| Ablations (additional results, not in the paper) | `revision.ablation4` | `ablation4.md` |
| Table IV and Sec. IV-B (TransPose-style network) | `revision.eval_transpose val` (variant selection), `TP_FUSION=foot` and `TP_FUSION=ve` + `revision.eval_transpose val` (each translation branch alone), `revision.eval_transpose test`, then `TP_FUSION=ve` + `revision.eval_transpose test` | `transpose_{val,val_foot,val_ve,test,test_ve}.md` |
| Sec. IV-B (inference time vs TransPose-style) | `revision.timing_transpose` | `timing_transpose.txt` (written by `tables_figures.sh timing`) |
| Input cutoff of the networks (additional results, not in the paper) | `reproducibility/cutoff_check.sh` | `cutoff_check.md` |
| Sec. IV-G (misplacement, online operation) | `revision.robustness` | `robustness.md` |
| Architecture search (additional results, not in the paper) | `revision.arch_search` (stages in `reproducibility/arch_search.sh`) | `arch_stage1.md`, `arch_final.md`, `arch_test_winners.md` |
| Figs. 2–5 (the architecture-search figure is not in the paper) | `reproducibility/figures.sh` | `runs/figures3d/paper_output/figures/`; gait metrics of Sec. IV-E and the Sec. IV-D values of the median trial in `runs/figures3d/figs.log` |
| Sec. V (Subject 21) | `revision.subject21` (features); `revision.analysis_main` (per-subject errors, table A4; per-trial endpoints of every model, table B4) | `subject21.md`, `analysis_main.md` |
| Weights, memory, processor load (additional results, not in the paper) | `revision.resources` | `resources.md` |

## Contents

```
README.md                              This file
requirements.txt                       Python dependencies (torch is installed by setup_env.sh)
data_split.json                        Fixed split by subject: 20 train / 5 validation / 5 test
generate_split.py                      How data_split.json was drawn (random shuffle of the 30 subjects, seed 32345)
process_all.py                         Analytical pipeline (Madgwick filter, PCA, SLERP pelvis, kinematic chain, support foot)
evaluate_full_neural_vs_analytical.py  Evaluation of all methods on the test subjects
train_all.sh                           Trains the networks of one run (called by the training scripts)
benchmark_timing.py                    Latency benchmark (Table II)
generate_manuscript_figures.py         Figs. 2–5
models/                                The networks: TCN Lite, TTL Lite, Transformer, static network, stance-foot
                                       classifier, TransPose-style network; targets3d.py builds the 3D training targets
revision/                              The 3D reference (gt3d.py), the training queues and every analysis of the paper
reproducibility/                       The entry-point scripts above, plus environment setup, timing and aggregation
released_runs/3d/                      The trained networks of the paper (see "Released networks")
reference_results/                     Our outputs, for comparison with yours (see "Where the results go")
docs/CODE_GUIDE.md                     What each script does
SHA256SUMS                             Checksums of every file (check with: sha256sum -c SHA256SUMS)
```
