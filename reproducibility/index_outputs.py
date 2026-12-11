"""Write runs/revision3d_leg/INDEX.md: each table and figure of the paper, the file that holds it in
your runs, whether it exists, and the reference file to compare it with.
Usage: .venv/bin/python reproducibility/index_outputs.py"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R3, RS = "runs/revision3d_leg", "runs/revision"
F = "runs/figures3d/v2_manuscript/figures"
ITEMS = [  # (paper item, produced by, output, reference)
    ("Table 2 (latency)", "tables_figures.sh timing", "runs/timing/", "Table 2 of the paper (compare ratios)"),
    ("Table 3 (analytical hyperparameters)", "tables_figures.sh tune", f"{R3}/tune3d.md", None),
    ("Table 4 (sensitivity)", "tables_figures.sh analyses", f"{R3}/sensitivity.md", None),
    ("Table 5 (global accuracy, 5 seeds)", "test_networks.sh main", f"{R3}/aggregate3d.json", None),
    ("Table 6, Sections 4.2, 4.7, 4.9", "tables_figures.sh analyses", f"{R3}/analysis_main.md", None),
    ("Table 7 (integration baselines)", "tables_figures.sh analyses", f"{R3}/baselines.md", None),
    ("Table 8 (ablations)", "test_networks.sh ablations", f"{R3}/ablation4.md", None),
    ("Table 9 (TransPose-style network)", "test_networks.sh transpose", f"{R3}/transpose_test.md", None),
    ("Table 9 (velocity network only)", "test_networks.sh transpose", f"{R3}/transpose_test_ve.md", None),
    ("Table 10 (gait parameters)", "tables_figures.sh analyses", f"{R3}/analysis_main.md", None),
    ("Table 11 (misplacement, online operation)", "tables_figures.sh analyses", f"{R3}/robustness.md", None),
    ("Table 12, Section 4.11; Section 3.2 (segment lengths)", "tables_figures.sh reference", f"{R3}/eval3d.md", None),
    ("Section 3.2 (observed frames only)", "tables_figures.sh reference", f"{R3}/observed.md", None),
    ("Section 3.2 (dataset statistics)", "tables_figures.sh reference", f"{RS}/reference_dataset.md",
     "reference_results/revision/reference_dataset.md"),
    ("Section 3.6 (augmentation pilot)", "test_networks.sh pilot", "runs/revision3d/pilot3d.json",
     "Section 3.6 of the paper (scores not archived)"),
    ("Section 4.5 (inference time vs TransPose-style)", "tables_figures.sh timing", f"{R3}/timing_transpose.txt",
     "0.33 vs 1.23 ms, ratio 3.7 (i7-13620H)"),
    ("Section 5 (Subject 21)", "tables_figures.sh analyses", f"{R3}/subject21.md", None),
    ("Section 5 (weights, memory, load)", "tables_figures.sh analyses", f"{RS}/resources.md",
     "reference_results/revision/resources.md"),
    ("Table A1 (architecture search, validation)", "arch_search.sh", f"{R3}/arch_final.md", None),
    ("Table A1 (selected architectures, test)", "arch_search.sh", f"{R3}/arch_test_winners.md", None),
    ("Figure 2 (3D joint trajectories)", "tables_figures.sh figures", f"{F}/fig6_3d_joint_trajectories_en.png", "Figure 2 of the paper"),
    ("Figure 3 (temporal error)", "tables_figures.sh figures", f"{F}/fig2_temporal_error_comparison_en.png", "Figure 3 of the paper"),
    ("Figure 4 (error distribution)", "tables_figures.sh figures", f"{F}/fig3_statistical_error_distribution_en.png", "Figure 4 of the paper"),
    ("Figure 5 (Bland-Altman, gait parameters)", "tables_figures.sh figures", f"{F}/fig5_biomechanical_agreement_en.png", "Figure 5 of the paper"),
    ("Figure 6 (trajectory and drift)", "tables_figures.sh figures", f"{F}/fig4_trajectory_and_drift_analysis_en.png", "Figure 6 of the paper"),
    ("Figure A1 (architecture search)", "tables_figures.sh figures", f"{F}/fig8_architecture_search_2x2.png",
     "Figure A1 of the paper"),
]


def main():
    md = ["# Tables and figures of the paper", "",
          "Produced by the scripts in reproducibility/. Status: whether the output exists in your runs.", "",
          "| Paper | Script | Your output | Status | Compare with |", "|---|---|---|---|---|"]
    for item, script, out, ref in ITEMS:
        if ref is None:
            ref = out.replace(R3 + "/", "reference_results/revision3d_leg/")
        if (ROOT / out).exists():
            ok = "present"
        elif "arch_search" in script:  # option A does not rerun the search: our scores are the reference
            ok = "not rerun (use the reference)"
        else:
            ok = "**missing**"
        md.append(f"| {item} | {script} | `{out}` | {ok} | {ref if ' ' in ref else '`' + ref + '`'} |")
    (ROOT / R3).mkdir(parents=True, exist_ok=True)
    (ROOT / R3 / "INDEX.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
