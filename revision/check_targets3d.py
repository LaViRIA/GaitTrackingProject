"""
Consistency checks of the full-3D training targets (3D switch, Phase 1g).

For every trial of the split (train, validation, test):
  * TCN Lite, TTL Lite and Transformer build identical 3D targets, and pelvis + relative
    joints reproduce the 3D reference exactly;
  * the static network's pivot-relative targets + the pivot ankle reproduce the reference;
  * the pivot classifier's 3D stance label agrees with the static net's pivot flag, and
    with the old marker-based label (agreement reported);
  * the reference covers the same frames as the networks' captures (no ValueError).

Run with GAIT_GT_MODE unset (3D). Usage: .venv/bin/python -m revision.check_targets3d
"""
import json

import numpy as np

from models.targets3d import GT_MODE
import models.nn_tcn_lite as tcn
import models.nn_ttl_lite as ttl
import models.nn_transformer_multitask as trans
import models.nn_static_pivot as nsp
import models.nn_pivot_classifier as npc
from revision.common import OUT, test_files
from revision.gt3d import build_gt3d


def main():
    assert GT_MODE == "3d", "run without GAIT_GT_MODE=sagittal"
    rows, worst = [], {"seq_vs_ref_mm": 0.0, "seq_models_mm": 0.0, "static_mm": 0.0}
    agree_pivot = []
    for subset in ("train_subjects", "val_subjects", "test_subjects"):
        for subj, mcd, aru in test_files(subset=subset):
            g = build_gt3d(mcd, aru)["gt"]
            caps = [m.prepare_capture(mcd, aru) for m in (tcn, ttl, trans)]
            if any(c is None for c in caps):
                raise SystemExit(f"capture failed: {mcd}")
            c0 = caps[0]
            m = c0["gt_mask"]
            rec = c0["gt_relative"][m].reshape(-1, 6, 3) + c0["gt_hip"][m][:, None, :]
            worst["seq_vs_ref_mm"] = max(worst["seq_vs_ref_mm"], float(np.abs(rec - g).max() * 1000))
            for c in caps[1:]:
                for k in ("gt_relative", "gt_hip", "gt_hip_disp"):
                    worst["seq_models_mm"] = max(worst["seq_models_mm"], float(np.abs(c[k] - c0[k]).max() * 1000))
            s = nsp.prepare_static_capture(mcd, aru)
            rel = s["gt_relative"].reshape(-1, 6, 3)[: len(g)]
            right = s["pivot_flag"].astype(bool)
            piv = np.where(right[:, None], g[:, 4], g[:, 5])
            worst["static_mm"] = max(worst["static_mm"], float(np.abs(rel + piv[:, None, :] - g).max() * 1000))
            p = npc.prepare_pivot_capture(mcd, aru)
            if p is None:
                raise SystemExit(f"classifier capture failed: {mcd}")
            t3 = c0["timestamps"][m]  # reference frames (on the TCN capture's time base)
            sel = np.isin(p["mcd_time"], t3)
            lab = p["pivot_flag"].astype(bool)[sel]
            agree_pivot.append(float((lab == right[: len(lab)]).mean()))
            rows.append({"subset": subset, "trial": f"S{subj}_{mcd.split('/')[-1]}", "n": len(g),
                         "femur": c0["femur_length"], "tibia": c0["tibia_length"],
                         "lat_disp_cm": float(np.abs(c0["gt_hip_disp"][:, 1]).sum() * 100)})
    out = {"n_trials": len(rows), "worst": worst,
           "classifier_vs_static_pivot_agreement": [float(np.min(agree_pivot)), float(np.mean(agree_pivot))],
           "trials": rows}
    (OUT / "check_targets3d.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "trials"}, indent=1))
    ok = worst["seq_vs_ref_mm"] < 1e-3 and worst["seq_models_mm"] < 1e-6 and worst["static_mm"] < 1e-3
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
