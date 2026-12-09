"""
Augmentation pilot of the 3D switch: TCN Lite trained on the 3D reference with and
without simulated sensor misplacement (runs/3d/tcn_aug{0,15}_s{42,1,2}), scored on the
20 test trials against the 3D reference: clean data, 20 deg about Z, and 20 deg about
random axes (5 draws, same as revision/robustness.py).

Decision rule (plan): adopt the augmentation for all networks if its mean clean MPJPE is
lower than without it and its pelvis-relative MPJPE is not worse by more than 0.3 cm.
Usage: .venv/bin/python -m revision.pilot3d
"""
import json

import numpy as np

from revision.common import CKPTS, OUT, Perturbation, build_trials, metrics, run_dir, NET_CKPT

SENSORS = ["RF", "RT", "LF", "LT"]


def main():
    tags = []
    for aug in (0, 15):
        for s in (42, 1, 2):
            tag = f"aug{aug}_s{s}"
            CKPTS[tag] = {"tcn": str(run_dir("tcn", s, aug) / NET_CKPT["tcn"])}
            tags.append(tag)
    conds = {"clean": [Perturbation()],
             "Z20": [Perturbation(rotation_deg={s: np.array([0, 0, 20.0]) for s in SENSORS})]}
    rng = np.random.default_rng(1)
    rnd = []
    for deg in (5, 10, 20):
        for rep in range(5):
            rv = {}
            for s in SENSORS:
                u = rng.normal(size=3)
                rv[s] = deg * u / np.linalg.norm(u)
            if deg == 20:
                rnd.append(Perturbation(rotation_deg=rv))
    conds["R20"] = rnd
    res = {}
    for cname, perts in conds.items():
        per = {t: [] for t in tags}
        for p in perts:
            tr = build_trials(pert=p, ana_cfgs={}, nets=tuple(tags))
            for t in tags:
                m = metrics(tr, f"tcn_{t}")
                per[t].append((m["MPJPE"], m["RelMPJPE"]))
        res[cname] = {t: [float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))] for t, v in per.items()}
        print(cname, {t: [round(a, 4) for a in v] for t, v in res[cname].items()}, flush=True)
    summ = {}
    for cname in res:
        for aug in (0, 15):
            v = np.array([res[cname][f"aug{aug}_s{s}"] for s in (42, 1, 2)])
            summ[f"{cname}_aug{aug}"] = {"MPJPE": [float(v[:, 0].mean()), float(v[:, 0].std(ddof=1))],
                                         "RelMPJPE": [float(v[:, 1].mean()), float(v[:, 1].std(ddof=1))]}
    adopt = (summ["clean_aug15"]["MPJPE"][0] < summ["clean_aug0"]["MPJPE"][0]
             and summ["clean_aug15"]["RelMPJPE"][0] <= summ["clean_aug0"]["RelMPJPE"][0] + 0.003)
    out = {"per_run": res, "summary": summ, "adopt_augmentation": bool(adopt)}
    (OUT / "pilot3d.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summ, indent=1))
    print("ADOPT augmentation:", adopt)


if __name__ == "__main__":
    main()
