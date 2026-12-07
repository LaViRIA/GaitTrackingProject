# Reproducibility scripts

See the main [README.md](../README.md) at the package root. It covers the dataset, the order of the steps and the reference results.

| Script | Step |
|---|---|
| `setup_env.sh` | 1. Create `.venv/` |
| `evaluate_committed.sh` | 2. Evaluate the released checkpoints |
| `multiseed.sh` | 3. Retrain and evaluate with several seeds |
| `pool_runs.py` | 4. Pooled and per-machine statistics (Tables 3 and 4) |
| `aggregate_seeds.py` | Per-seed summary of one machine's runs, with checkpoint hashes |
| `timing.sh` | 5. Execution-time benchmark |
| `figures.sh` | 6. Figures 2–6 |
| `_common.sh` | Shared helpers, sourced by the shell scripts |
