"""
Assemble runs/revision/*.md into one report with the section letters used in the
gap analysis and the response draft.

Usage: .venv/bin/python -m revision.build_report <output.md>
In 3D mode (GAIT_GT_MODE=3d, the default) it assembles runs/revision3d/*.md into the
report of the 3D switch (experiments_3d.md); GAIT_GT_MODE=sagittal gives the
first-revision report (experiments.md).
"""
import re
import sys

from revision.common import GT_MODE, OUT


def body(name):
    p = OUT / name
    if not p.exists():
        return f"*Not available: {name} has not been generated yet.*\n"
    txt = p.read_text()
    txt = re.sub(r"^# .*\n", "", txt, count=1)  # drop the file's own title
    return re.sub(r"^(#{2,3}) ", lambda mm: "#" + mm.group(1) + " ", txt, flags=re.M)  # nest under the section


def split_main():
    txt = (OUT / "analysis_main.md").read_text()
    parts = re.split(r"^## ", txt, flags=re.M)
    return {p.split("\n", 1)[0][:2]: "\n".join(p.split("\n")[1:]) for p in parts[1:]}


HEADER = """# Revision experiments: results

Produced by the scripts in `GaitTrackingProject/revision/` (branch `revision-experiments`); raw outputs are in `GaitTrackingProject/runs/revision/`. Every script reproduces the paper's baseline before reporting new numbers: analytical 0.1274 m, released TCN Lite 0.0656 m, released Transformer 0.0804 m, and representative seed-2 TCN Lite 0.0945 m (`revision/sanity.py`).

Unless stated otherwise, "TCN Lite (seed 2)" and "Transformer (seed 2)" are the representative retrained networks used for the paper's figures, and "released" are the committed checkpoints (a favourable single run, see Table 3). MPJPE is the paper's metric: P95-trimmed per joint, mean of the six joints.

| § | Content | Answers |
|---|---|---|
| A | Statistics: untrimmed metrics, distributions, joint groups, left/right, per subject, paired tests, bootstrap CIs | R1 MC7, minors; R2 #4; R3 |
| A-B | Error by gait phase, drift per metre, per-trial drift | R1 MC8; R2 #4; R4 #3 |
| B | Optical reference uncertainty, dataset statistics, observed-frames-only evaluation | R1 MC5, MC12, minors; R2 #5, #7; R3 |
| C | Gait parameters: cadence re-check, stance %, Bland–Altman | R1 MC16 |
| D | Integration baselines (strapdown, ZUPT) and analytical stage ablation | R1 MC3, MC4, MC17; R2 #3, #6; editor |
| E | One-at-a-time parameter sensitivity of the analytical pipeline | R2 #2; R4 #1 |
| F | Robustness to sensor misplacement, causal filtering, anthropometric lengths | R1 MC9, minors; R2 #5 |
| G | TCN Lite loss-term ablation | R1 MC3; editor |
| H | Literature (see `literature.md`) | R1 minors; R2 #1 |
| I | Test-subject features vs training (Subject 21) | R1 MC8; R4 #3 |
| J | Memory and processor load | R1 MC11; R4 |
| K | Full-3D reference from the marker poses; 3D evaluation; TCN Lite trained on 3D targets | R1 MC5; R2 #5; R3 |
| L | TCN Lite trained with simulated sensor misplacement; CPU control | R1 MC9; R2 #5 |
"""


def gt3d_quality():
    import json
    import numpy as np
    p = OUT / "gt3d_check.json"
    if not p.exists():
        return "*Not available: run `python -m revision.gt3d`.*\n"
    d = json.loads(p.read_text())
    keys = [("hip_sep", "hip-centre separation s (m)"), ("hip_width", "anthropometric hip width (m)"),
            ("d_hip", "near hip-joint-centre depth behind the marker (m)"),
            ("femur_near_sd", "within-trial SD, near femur (m)"), ("femur_far_sd", "within-trial SD, far femur (m)"),
            ("tibia_near_sd", "within-trial SD, near tibia (m)"), ("tibia_far_sd", "within-trial SD, far tibia (m)"),
            ("pelvis_lateral_sd_cm", "within-trial SD of the pelvis lateral position (cm)")]
    rows = ["| Quantity | mean | SD |", "|---|---|---|"]
    for k, lab in keys:
        v = np.array([r[k] for r in d])
        rows.append(f"| {lab} | {v.mean():.4f} | {v.std():.4f} |")
    v = np.array([r["femur_near_mean"] - r["femur_far_mean"] for r in d])
    rows.append(f"| near minus far femur length (m) | {v.mean():.4f} | {v.std():.4f} |")
    return f"\n### K-ref. Quality of the 3D reference ({len(d)} trials, `runs/revision/gt3d_check.json`)\n\n" + "\n".join(rows) + "\n"


HEADER3D = """# Revision experiments in 3D: results

All results below use the full-3D optical reference (`GaitTrackingProject/revision/gt3d.py`: joint centres from the ArUco marker poses, far hip constructed from the near hip marker), produced by the scripts in `GaitTrackingProject/revision/` (branch `revision-3d`) with `GAIT_GT_MODE=3d` (the default); raw outputs are in `GaitTrackingProject/runs/revision3d_leg/` (main runs with leg-length-normalised pose targets; the earlier 3D runs without it are in `runs/revision3d/`, selected with `GAIT_MAIN_TAG=""`). The sagittal-plane results of the first submission are reproducible with `GAIT_GT_MODE=sagittal` (report: `experiments.md`) and go to Appendix A of the manuscript.

What changed with respect to the sagittal evaluation:

* **Reference:** joint centres in 3D from the marker poses (lateral motion and the hip-joint-centre separation of about 17 cm included), instead of every joint on a fixed plane at ±hip width/2.
* **Networks:** all five networks retrained on 3D targets with 3D segment lengths, five seeds each (42, 1, 2, 3, 4). Static network and pivot classifier: RTX 4060. TCN Lite, TTL Lite and the Transformer: ±15° random-axis sensor-rotation augmentation (adopted after a TCN Lite pilot) and **leg-length-normalised pose targets** (the pose head predicts the pelvis-relative pose in units of femur + tibia length and is multiplied back; without it the networks ignored the leg-length input and predicted the same leg for every subject, see `runs/revision3d/`), trained on RTX 5070 GPUs (three identical machines). Divergence rule on validation data only: a run whose best validation loss exceeds 3× the median of its network's main seeds is replaced by the next spare seed (Transformer seed 3 replaced by seed 5; spare seed 7 also diverged, so 2 of 8 Transformer runs diverged).
* **Analytical pipeline:** re-tuned on the 80 training trials against the 3D reference (`process_all.ANALYTICAL_CFG["3d"]`: cutoff 13 Hz, Madgwick gain 0.01, hip-joint-centre separation 0.546 × tape hip width; otherwise as in the first submission).

"TCN Lite (seed 2)" / "Transformer (seed 2)" are the representative runs used for the figures; "released" is the main-seed run with the lowest validation loss. MPJPE is P95-trimmed per joint, mean of the six joints, anchored at frame 0 (translation only) unless stated.
"""


def table3_3d():
    import json
    import numpy as np
    agg = json.loads((OUT / "aggregate3d.json").read_text())["summary"]
    order = ["TCN Lite", "TTL Lite", "Transformer", "Analytical", "Static", "Oracle"]
    rows = ["| Method | MPJPE (cm) | Rel. MPJPE (cm) | MAE (cm) | RMSE (cm) | per-seed MPJPE (cm) |", "|---|---|---|---|---|---|"]
    for m in order:
        f = lambda k: agg[k][m]  # noqa: E731
        sd = lambda k: f"{f(k)['mean']*100:.2f} ± {f(k)['sd']*100:.2f}" if f(k)["sd"] > 1e-9 else f"{f(k)['mean']*100:.2f}"  # noqa: E731
        rows.append(f"| {m} | {sd('mpjpe')} | {sd('rel_mpjpe')} | {sd('mae')} | {sd('rmse')} | "
                    + ", ".join(f"{v*100:.1f}" for v in f("mpjpe")["values"]) + " |")
    out = "Five seed slots (`runs/3d_eval/slot*/eval.log`, `reproducibility/aggregate_seeds.py`), mean ± SD over seeds.\n\n" + "\n".join(rows) + "\n"
    p = OUT / "cross_sagittal_seeds.json"
    if p.exists():
        c = json.loads(p.read_text())
        def grp(pre):
            ks = [k for k in c if k.startswith(pre) and k != "trans_sag3"]  # trans seed 3 diverged in the first submission
            v = np.array([c[k]["MPJPE"] for k in ks]) * 100
            r = np.array([c[k]["RelMPJPE"] for k in ks]) * 100
            return f"{v.mean():.2f} ± {v.std(ddof=1):.2f} | {r.mean():.2f} ± {r.std(ddof=1):.2f} | {len(v)}"
        out += ("\n### Sagittal-trained models scored against the 3D reference\n\n"
                "The networks of the first submission (seeds 1–4; the seed-42 checkpoints were not kept; Transformer seed 3 diverged) "
                "and the first-submission analytical configuration, scored against the same 3D reference:\n\n"
                "| Method | MPJPE (cm) | Rel. MPJPE (cm) | runs |\n|---|---|---|---|\n"
                f"| TCN Lite, sagittal-trained | {grp('tcn_sag')} |\n"
                f"| Transformer, sagittal-trained | {grp('trans_sag')} |\n"
                f"| Analytical, first-submission configuration | {c['analytical_first_submission']['MPJPE']*100:.2f} | {c['analytical_first_submission']['RelMPJPE']*100:.2f} | 1 |\n"
                f"| Analytical, re-tuned on 3D | {c['analytical']['MPJPE']*100:.2f} | {c['analytical']['RelMPJPE']*100:.2f} | 1 |\n")
    return out


def main3d(out):
    m = split_main()
    sec = [HEADER3D]
    sec.append("\n## T3. Main comparison (Table 3)\n" + table3_3d())
    sec.append("\n## A. Statistics\n" + m.get("A.", ""))
    sec.append("\n## A-B. Error by gait phase and drift\n" + m.get("B.", ""))
    sec.append("\n## B. Reference quality, heading and per-axis errors\n" + body("eval3d.md"))
    sec.append("\n### B-obs. Evaluation on observed optical frames only\n" + body("observed.md"))
    sec.append("\n## C. Gait parameters\n" + m.get("C.", ""))
    sec.append("\n## D. Baselines and analytical stage ablation\n" + body("baselines.md"))
    sec.append("\n## E. Analytical re-tuning on the 3D reference (Table 2)\n" + body("tune3d.md"))
    sec.append("\n### E-sens. Parameter sensitivity (Table 4)\n" + body("sensitivity.md"))
    sec.append("\n## F. Robustness\n" + body("robustness.md"))
    sec.append("\n## G. Loss-term ablation of TCN Lite\n" + body("ablation3d.md"))
    sec.append("\n## I. Test subjects vs training distribution\n" + body("subject21.md"))
    open(out, "w").write("\n".join(sec))
    print("wrote", out)


def main():
    out = sys.argv[1]
    if GT_MODE == "3d":
        return main3d(out)
    m = split_main()
    sec = [HEADER]
    sec.append("\n## A. Statistics\n" + m.get("A.", ""))
    sec.append("\n## A-B. Error by gait phase and drift\n" + m.get("B.", ""))
    sec.append("\n## B. Optical reference and dataset\n" + body("reference_dataset.md"))
    sec.append("\n### B-obs. Evaluation on observed optical frames only\n" + body("observed.md"))
    sec.append("\n## C. Gait parameters\n" + m.get("C.", ""))
    sec.append("\n## D. Baselines and analytical stage ablation\n" + body("baselines.md"))
    sec.append("\n## E. Parameter sensitivity\n" + body("sensitivity.md"))
    sec.append("\n## F. Robustness\n" + body("robustness.md"))
    sec.append("\n## G. Loss-term ablation of TCN Lite\n" + body("ablation.md"))
    sec.append("\n## H. Literature\n\nSee `literature.md` and `revision_refs.bib`.\n")
    sec.append("\n## I. Test subjects vs training distribution\n" + body("subject21.md"))
    sec.append("\n## J. Resources\n" + body("resources.md"))
    sec.append("\n## K. Full-3D evaluation\n" + gt3d_quality() + "\n" + body("eval3d.md"))
    sec.append("\n## L. Misplacement-augmented TCN Lite\n" + body("robustness_aug.md"))
    txt = "\n".join(sec)
    # demote headings inside included bodies by one level where they were '##'
    open(out, "w").write(txt)
    print("wrote", out)


if __name__ == "__main__":
    main()
