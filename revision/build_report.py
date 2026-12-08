"""
Assemble runs/revision/*.md into one report with the section letters used in the
gap analysis and the response draft.

Usage: .venv/bin/python -m revision.build_report <output.md>
"""
import re
import sys

from revision.common import OUT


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


def main():
    out = sys.argv[1]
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
