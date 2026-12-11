# Lower-limb gait reconstruction from four IMUs: reproducibility package

This package holds the code, the trained networks and the reference results of the paper. The method reconstructs the 3D trajectories of the six lower-limb joints (hips, knees and ankles) from four inertial sensors worn on the thighs and shanks.

The paper compares several methods against a 3D optical reference, built from ArUco markers filmed by one camera:

- an analytical kinematic pipeline;
- integration baselines;
- five neural networks;
- a TransPose-style network.

Table, figure and section numbers below refer to the paper. Run every command from the package root, which is the folder that holds this README.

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
| **A. Evaluate the released networks** | `reproducibility/reproduce_all.sh released` | Scores our trained networks and recomputes every table and figure. Table A1 and Figure A1 are drawn from our saved architecture-search scores. | CPU | ~30 min |
| **B. Retrain the networks** | `reproducibility/reproduce_all.sh retrain` | Retrains every network of the paper with the architectures it reports, including the ablations of Table 8, the TransPose-style network and the augmentation pilot (125 trainings). Then runs A on your networks. | NVIDIA GPU | ~10 h |
| **C. Full study** | `reproducibility/reproduce_all.sh full` | B, plus the architecture search of Appendix A (240 more trainings), scored on the validation subjects and then once on the test subjects. | NVIDIA GPU | ~25–30 h |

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
| Trainings | `reproducibility/train_networks.sh [main] [aux] [transpose] [pilot]` | Networks behind Tables 5–7 and 9–12, Figures 2–6, Section 3.6 | GPU |
| Architecture search | `reproducibility/arch_search.sh [train1] [score1] [train2] [score2] [test]` | Table A1 (Figure A1 is drawn by the tables-and-figures script) | GPU, then CPU |
| Ablations | `reproducibility/ablations.sh` | The networks of Table 8 | GPU |
| Testing | `reproducibility/test_networks.sh [main] [ablations] [transpose] [pilot]` | Tables 5, 8 and 9; Section 3.6 | CPU |
| Tables and figures | `reproducibility/tables_figures.sh [tune] [reference] [analyses] [timing] [figures] [index]` | Tables 2–4, 6, 7 and 10–12; Figures 2–6 and A1; Sections 3.2, 4.5 and 5 | CPU |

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
- **Hardware for evaluation:** a CPU is enough for the evaluation, the analyses, the timing and the figures. If a GPU is present, it is used, and the reference files are reproduced exactly (see "Where the results go").
- **Disk:** about 1 GB for the environment. Every training keeps a snapshot of the code with its results (about 25 MB), so option B adds about 3 GB and option C about 6 GB more.

## Dataset

The dataset is in the public OSF repository cited in the paper's Data Availability Statement: **https://osf.io/xkduy**.

- **File:** `DataSet_GaitFromIMU.zip`, 20.2 MB.
- **SHA-256:** `0d6501d4ba9848967068187e10fcba4f70984d7ae3f0815241a9e4bf00f0478e`.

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
| `runs/3d_eval_leg/slot<k>/eval.log` | Evaluation of every method for seed slot k (Table 5) |
| `runs/revision3d_leg/` | Every table, as Markdown and JSON, and **`INDEX.md`**, which maps the paper's tables and figures to these files |
| `runs/figures3d/v2_manuscript/figures/` | Figures 2–6 and A1 (the header of `reproducibility/figures.sh` maps the file names to figure numbers) |
| `runs/revision/`, `runs/timing/`, `runs/revision3d/` | Dataset statistics and resources (Sections 3.2 and 5), Table 2, and the augmentation pilot |

**Reference outputs.** Our own outputs are in `reference_results/revision3d_leg/` (and `reference_results/revision/`), under the same file names. `reference_results/revision3d_leg/arch_test_summary.md` is our hand-written summary of the architecture search.

**Deterministic parts.** Given the same networks, the evaluation and the analyses are deterministic, apart from timing. Timing depends on the machine, so compare its ratios rather than its absolute values.

**GPU and CPU inference.** Our reference outputs were computed with the networks running on a GPU. On a CPU, rounding differs, and the error accumulates over the trajectory, so the numbers that involve a network move slightly:

- global MPJPE by at most 0.15 cm;
- p-values and figures by similarly small amounts.

The analytical-only results (Tables 3, 4 and 11, the dataset statistics, and Figure A1) are identical. On a machine with an NVIDIA GPU, the evaluation uses it automatically and reproduces the reference files exactly.

## Settings of the paper

The code defaults to the settings of the paper, which are set by environment variables. The scripts above set them for you.

| Variable | Paper value | Meaning |
|---|---|---|
| `GAIT_GT_MODE` | `3d` (default) | Optical reference: joint centres in 3D from the marker poses (`revision/gt3d.py`). `sagittal` selects the earlier draft's reference. |
| `GAIT_MAIN_TAG` | `leg` (default) | Main runs are `runs/3d/<net>_aug15_leg_s<seed>`; analysis outputs go to `runs/revision3d_leg/`. |
| `GAIT_LEG_SCALE` | `1` (default in 3D mode) | Pose targets in units of the leg length (Section 3.6). |
| `GAIT_ROT_AUG_DEG` | **15** (the default is 0) | Rotation augmentation during training. The training scripts set it, so do not call `train_all.sh` or `python -m models.<net>` directly to reproduce the paper's networks. |

**Seeds and divergence.** Five seeds are trained per network: 42, 1, 2, 3 and 4. A run whose best validation loss exceeds 3 times the median of its network is treated as diverged, and is replaced by a spare seed (5, 6, 7), as stated in the paper.

## Released networks

`released_runs/3d/` (51 MB) holds the 120 trained networks behind Tables 5–12, Figures 2–6 and Section 3.6:

- the five main runs each of TCN Lite, TTL Lite and the Transformer, plus the three spare Transformer seeds;
- the static network and the stance-foot classifier;
- the 81 ablation runs of Table 8;
- the five runs of the selected TransPose-style network (Table 9);
- the six runs of the augmentation pilot.

Each run keeps its checkpoint, its training log (reduced to one line per epoch) and the command that trained it. `reproducibility/restore_3d_runs.sh` copies them to `runs/3d/`.

**Not released, because of their size:** the 240 trainings of the architecture search (about 220 MB), and the full-width TransPose variant (16 MB per run). Their scores are in `reference_results/revision3d_leg/`. Option C, or `train_networks.sh transpose`, retrains them.

## Notes on the architecture search

The search follows Appendix A:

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
| Table 2 (latency) | `reproducibility/timing.sh` | `runs/timing/` |
| Section 3.2 (detection rates, marker distances, synchronization, durations) | `GAIT_GT_MODE=sagittal` + `revision.reference_dataset` | `runs/revision/reference_dataset.md` |
| Section 3.2 (3D segment lengths, joint-centre insets); Table 12, Section 4.11 | `revision.eval3d` | `eval3d.md` |
| Section 3.2 (scoring only observed frames) | `revision.observed` | `observed.md` |
| Section 3.6 (augmentation pilot) | `GAIT_MAIN_TAG=""` + `revision.pilot3d` | `runs/revision3d/pilot3d.json` |
| Table 3 (analytical hyperparameters) | `revision.tune3d`, then `revision.tune3d_gain` | `tune3d.md`, `tune3d_gain.json` |
| Table 4 (sensitivity) | `revision.sensitivity` | `sensitivity.md` |
| Table 5 (global accuracy) | `revision.eval_seeds3d`, then `reproducibility/aggregate_seeds.py runs/3d_eval_leg/slot* --diverged-above inf --json runs/revision3d_leg/aggregate3d.json` | `runs/3d_eval_leg/slot*/eval.log`, `aggregate3d.json` |
| Tables 6 and 10, Sections 4.2, 4.7, 4.9 | `revision.analysis_main` | `analysis_main.md` |
| Table 7 (integration baselines, analytical ablation) | `revision.baselines` | `baselines.md` |
| Table 8 (ablations) | `revision.ablation4` | `ablation4.md` |
| Table 9 (TransPose-style network) | `revision.eval_transpose val`, `revision.eval_transpose test`, then `TP_FUSION=ve` + `revision.eval_transpose test` | `transpose_{val,test,test_ve}.md` |
| Section 4.5 (inference time vs TransPose-style) | `revision.timing_transpose` | printout (paper: 0.33 vs 1.23 ms, ratio 3.7, Intel Core i7-13620H) |
| Table 11 (misplacement, online operation) | `revision.robustness` | `robustness.md` |
| Table A1 (architecture search) | `revision.arch_search` (stages in `reproducibility/arch_search.sh`) | `arch_stage1.md`, `arch_final.md`, `arch_test_winners.md` |
| Figures 2–6, Figure A1 | `reproducibility/figures.sh` | `runs/figures3d/v2_manuscript/figures/`; gait metrics of Section 4.8 in `runs/figures3d/figs.log` |
| Section 5 (Subject 21) | `revision.subject21` | `subject21.md` |
| Section 5 (weights, memory, processor load) | `GAIT_GT_MODE=sagittal` + `revision.resources` (the network sizes do not depend on the reference) | `runs/revision/resources.md` |

## Contents

```
README.md                              This file
requirements.txt                       Python dependencies (torch is installed by setup_env.sh)
data_split.json                        Fixed split by subject: 20 train / 5 validation / 5 test
process_all.py                         Analytical pipeline (Madgwick filter, PCA, SLERP pelvis, kinematic chain, support foot)
evaluate_full_neural_vs_analytical.py  Evaluation of all methods on the test subjects
train_all.sh                           Trains the networks of one run (called by the training scripts)
benchmark_timing.py                    Latency benchmark (Table 2)
generate_manuscript_figures.py         Figures 2-6
models/                                The networks: TCN Lite, TTL Lite, Transformer, static network, stance-foot
                                       classifier, TransPose-style network; targets3d.py builds the 3D training targets
revision/                              The 3D reference (gt3d.py), the training queues and every analysis of the paper
reproducibility/                       The entry-point scripts above, plus environment setup, timing and aggregation
released_runs/3d/                      The trained networks of the paper (see "Released networks")
reference_results/revision3d_leg/      Our outputs, for comparison with yours
nn-results/, reference_results/rtx*    Networks and results of an earlier draft (sagittal reference; see below)
docs/                                  CODE_GUIDE.md (each script), REPRODUCIBILITY.md (training notes of the earlier draft)
SHA256SUMS                             Checksums of every file (check with: sha256sum -c SHA256SUMS)
```

## Scripts of earlier drafts

The paper was preceded by two drafts:

- a draft evaluated against a sagittal-plane reference, with every joint on a fixed plane at ±half the hip width;
- an intermediate 3D draft without leg-length scaling.

The files below belong to those drafts and are not used for the results of the paper. Scripts marked "EARLIER DRAFT" in their header are among them.

- `nn-results/` (the released checkpoints of the sagittal draft) and `nn-results/representative_seed2/`.
- `reference_results/rtx4060/`, `rtx5070/`, `rtx5080/`, `runs.csv` and `summary.txt`: five trainings of each network on each of three computers with different GPUs.
  - Section 3.7 of the paper cites them for the absence of a GPU effect (one-way ANOVA, all p ≥ 0.47).
  - `reproducibility/pool_runs.py reference_results/rtx*` recomputes it.
- `reproducibility/evaluate_committed.sh`, `multiseed.sh` (sagittal mode by default), `experiment_matrix.py` and `experiment_matrix_tcn.py` (the earlier grid searches), and `analyze_results.py`.
- `revision/queue_monster3d.sh`, `ablation_tcn.sh`, `ablation_extra.sh`, `ablation_summary.py`, `train_local.sh`, `robustness_aug.py`, `fig_robustness.py` and `sanity.py`.
- The `ablation` role of `revision/queue_leg3d.sh`: an earlier TCN Lite loss ablation, replaced by that of Table 8.
- `revision/cross_sagittal.py` (sagittal-trained networks scored against the 3D reference) and `revision/build_report.py` (an internal report).

To run the sagittal workflow, set `GAIT_GT_MODE=sagittal`. The scripts `evaluate_committed.sh`, `multiseed.sh` and `timing.sh` default to it. `docs/REPRODUCIBILITY.md` documents its training commands and the history of its checkpoints.
