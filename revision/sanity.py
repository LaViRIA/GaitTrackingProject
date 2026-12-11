# EARLIER DRAFT: quick sanity check of the sagittal-era checkpoints; not used for the results of the paper.
from revision.common import build_trials, metrics
trials = build_trials(cache="baseline.pkl")
print(len(trials), "trials")
for m in ["analytical", "tcn_released", "trans_released", "tcn_seed2", "trans_seed2"]:
    print(m, {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics(trials, m).items()})
