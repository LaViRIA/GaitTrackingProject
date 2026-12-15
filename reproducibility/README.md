# Reproducibility scripts

The main [README.md](../README.md) at the package root explains which option to choose, the dataset, and where the outputs go. Each script's header lists its steps, outputs and durations.

| Script | What it does |
|---|---|
| `setup_env.sh` | Creates `.venv/` with uv (the CUDA or CPU build of torch) |
| `get_dataset.sh` | Downloads the dataset from OSF, checks it and unpacks it as `DataSet/` |
| `reproduce_all.sh released\|retrain\|full` | The whole reproduction in one command (options A, B, C of the README) |
| `restore_3d_runs.sh` | Copies the released networks (`released_runs/3d/`) to `runs/3d/` |
| `train_networks.sh` | Trainings: main networks, static network and stance-foot classifier, TransPose-style network, augmentation pilot (GPU) |
| `arch_search.sh` | Architecture search (additional results, not in the paper): trainings and scoring (GPU, then CPU) |
| `ablations.sh` | Trainings of the ablations (additional results, not in the paper, GPU) |
| `cutoff_check.sh` | Input-cutoff check (additional results, not in the paper): trainings and scoring on the validation subjects (GPU, then CPU) |
| `test_networks.sh` | Scoring: Tables III and IV, Sec. IV-B, augmentation pilot (CPU) |
| `tables_figures.sh` | The remaining tables, timing, Figs. 2–5, and `runs/revision3d_leg/INDEX.md` (CPU) |
| `figures.sh` | Figs. 2–5 (called by `tables_figures.sh`) |
| `timing.sh` | Latency benchmark of Table II (called by `tables_figures.sh`) |
| `aggregate_seeds.py` | Per-seed summary of the evaluation slots (Table III) |
| `index_outputs.py` | Writes `INDEX.md`: each table and figure, its output file and its reference file |
| `package_3d_runs.py` | How `released_runs/3d/` was made from our runs (for the authors) |
| `_common.sh` | Shared helpers, sourced by the shell scripts |
