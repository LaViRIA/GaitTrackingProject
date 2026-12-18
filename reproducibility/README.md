> **Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs**
>
> Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
>
> Universidad de Guanajuato, Mexico, 2026-2027.
>
> Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

# Reproducibility scripts

The main [README.md](../README.md) at the package root explains which option to choose, the dataset, and where the outputs go. Each script's header lists its steps, outputs and durations.

| Script | What it does |
|---|---|
| `setup_env.sh` | Creates `.venv/` with uv (the CUDA or CPU build of torch) |
| `get_dataset.sh` | Downloads the dataset from OSF, checks it and unpacks it as `DataSet/` |
| `reproduce_all.sh released\|retrain\|full` | The whole reproduction in one command (options A, B, C of the README) |
| `restore_3d_runs.sh` | Copies the released networks (`released_runs/3d/`) to `runs/3d/` |
| `train_networks.sh` | Trainings: main networks, static network and stance-foot classifier, TransPose-style network (GPU) |
| `arch_search.sh` | Architecture search (Secs. III-F and IV-G): trainings and scoring (GPU, then CPU) |
| `ablations.sh` | Trainings of the ablations (Secs. III-F and IV-G, GPU) |
| `cutoff_check.sh` | Input-cutoff check (Sec. III-F): trainings and scoring on the validation subjects (GPU, then CPU) |
| `test_networks.sh` | Scoring: Tables III and IV, Sec. IV-B, and the ablations (CPU) |
| `tables_figures.sh` | The remaining tables, timing, Figs. 2–4, and `runs/revision3d_leg/INDEX.md` (CPU) |
| `figures.sh` | Figs. 2–4 (called by `tables_figures.sh`) |
| `timing.sh` | Latency benchmark of Table II (called by `tables_figures.sh`) |
| `aggregate_seeds.py` | Per-seed summary of the evaluation slots, with Welch's tests between networks (Table III, Sec. IV-A) |
| `index_outputs.py` | Writes `INDEX.md`: each table and figure, its output file and its reference file |
| `_common.sh` | Shared helpers, sourced by the shell scripts |
