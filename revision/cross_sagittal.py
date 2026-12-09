"""Sagittal-trained networks (seeds 1-4 of the first submission, RTX 4060; checkpoints in
runs/sag_seeds/seed_<s>/) scored against the current reference (GAIT_GT_MODE). In sagittal
mode it reproduces their eval.log values; in 3D mode it gives the 2D-vs-3D comparison."""
import json, sys
import revision.common as C
from revision.common import build_trials, metrics, GT_MODE
import process_all as pa
for s in (1, 2, 3, 4):
    d = C.ROOT / "runs/sag_seeds" / f"seed_{s}/nn-results"
    C.CKPTS[f"sag{s}"] = {"tcn": str(d / "tcn_lite/checkpoints/best_tcn_lite.pt"),
                          "trans": str(d / "transformer_multitask/checkpoints/best_multitask_model_trans.pt")}
ana = {"analytical": {}}
if GT_MODE == "3d":
    ana["analytical_first_submission"] = {**pa.ANALYTICAL_CFG["sagittal"], "hip_sep_mode": "tape", "length_mode": "sagittal"}
tr = build_trials(ana_cfgs=ana, nets=tuple(f"sag{s}" for s in (1, 2, 3, 4)))
out = {}
for k in list(ana) + [f"{n}_sag{s}" for n in ("tcn", "trans") for s in (1, 2, 3, 4)]:
    m = metrics(tr, k); out[k] = m
    print(GT_MODE, k, round(m["MPJPE"], 4), round(m["RelMPJPE"], 4), flush=True)
json.dump(out, open(C.OUT / "cross_sagittal_seeds.json", "w"), indent=1)
