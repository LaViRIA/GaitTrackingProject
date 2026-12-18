# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""Edge check of the 3D re-tuning (revision/tune3d.py): the selected Madgwick gain (0.01)
lies at the lower edge of the hyperparameter grid, so the sweep is extended downward with the
other parameters at their selected values (80 training trials). Writes OUT/tune3d_gain.json."""
import json

from revision.common import OUT, build_trials, metrics
from revision.tune3d import as_cfg

GAINS = [0.0025, 0.005, 0.0075, 0.01]


def main():
    sel = json.loads((OUT / "tune3d.json").read_text())["selected"]
    cfgs = {f"g={g}": as_cfg({**sel, "madgwick_gain": g}) for g in GAINS}
    tr = build_trials(ana_cfgs=cfgs, nets=(), split_subset="train_subjects")
    res = {g: metrics(tr, f"g={g}") for g in GAINS}
    for g in GAINS:
        print(g, round(res[g]["MPJPE"], 4), round(res[g]["RelMPJPE"], 4), flush=True)
    (OUT / "tune3d_gain.json").write_text(json.dumps({str(g): res[g] for g in GAINS}, indent=1))


if __name__ == "__main__":
    main()
