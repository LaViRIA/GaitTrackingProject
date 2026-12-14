"""Write runs/revision3d_leg/INDEX.md: each table and figure of the paper, the file that holds it in
your runs, whether it exists, and the reference file to compare it with.
Usage: .venv/bin/python reproducibility/index_outputs.py"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R3 = "runs/revision3d_leg"
F = "runs/figures3d/v2_manuscript/figures"
ITEMS = [  # (paper item, produced by, output, reference)
    ("Table 2 and Section S7 (latency)", "tables_figures.sh timing", "runs/timing/",
     "reference_results/timing/ (compare ratios; absolute times depend on the machine)"),
    ("Table 3 (analytical hyperparameters)", "tables_figures.sh tune", f"{R3}/tune3d.md", None),
    ("Table S1 (sensitivity)", "tables_figures.sh analyses", f"{R3}/sensitivity.md", None),
    ("Table 4 (global accuracy, 5 seeds)", "test_networks.sh main", f"{R3}/aggregate3d.json", None),
    ("Table 5, Sections 4.1, 4.3, 4.4", "tables_figures.sh analyses", f"{R3}/analysis_main.md", None),
    ("Table 8 (integration baselines)", "tables_figures.sh analyses", f"{R3}/baselines.md", None),
    ("Table S2 (ablations)", "test_networks.sh ablations", f"{R3}/ablation4.md", None),
    ("Table 6 (TransPose-style network)", "test_networks.sh transpose", f"{R3}/transpose_test.md", None),
    ("Table 6 (velocity network only)", "test_networks.sh transpose", f"{R3}/transpose_test_ve.md", None),
    ("Section 4.2 (TransPose-style, variant selection on validation)", "test_networks.sh transpose",
     f"{R3}/transpose_val.md", None),
    ("Section 4.2 (each translation branch alone, validation)", "test_networks.sh transpose",
     f"{R3}/transpose_val_foot.md", None),
    ("Section 4.2 (velocity network alone, validation)", "test_networks.sh transpose", f"{R3}/transpose_val_ve.md", None),
    ("Table 7 (gait parameters)", "tables_figures.sh analyses", f"{R3}/analysis_main.md", None),
    ("Table S4 (misplacement, online operation)", "tables_figures.sh analyses", f"{R3}/robustness.md", None),
    ("Table S5, Section 4.8; Section 3.2 and S6 (segment lengths)", "tables_figures.sh reference", f"{R3}/eval3d.md", None),
    ("Section 3.2 and S6 (observed frames only)", "tables_figures.sh reference", f"{R3}/observed.md", None),
    ("Section 3.2 and Table S6 (dataset statistics and anthropometry)", "tables_figures.sh reference", f"{R3}/reference_dataset.md", None),
    ("Section S2 (augmentation pilot)", "test_networks.sh pilot", "runs/revision3d/pilot3d.json",
     "reference_results/revision3d/pilot3d.json"),
    ("Section S2 (input cutoff of the networks, validation)", "cutoff_check.sh (retrain and full only)",
     f"{R3}/cutoff_check.md", None),
    ("Section 4.2 (inference time vs TransPose-style)", "tables_figures.sh timing", f"{R3}/timing_transpose.txt", None),
    ("Section 5 (Subject 21)", "tables_figures.sh analyses", f"{R3}/subject21.md", None),
    ("Section S7 (weights, memory, load)", "tables_figures.sh analyses", f"{R3}/resources.md", None),
    ("Table S3 (architecture search, validation)", "arch_search.sh", f"{R3}/arch_final.md", None),
    ("Table S3 (selected architectures, test)", "arch_search.sh", f"{R3}/arch_test_winners.md", None),
    ("Figure 2 (3D joint trajectories)", "tables_figures.sh figures", f"{F}/fig6_3d_joint_trajectories_en.png", "Figure 2 of the paper"),
    ("Figure 3 (temporal error)", "tables_figures.sh figures", f"{F}/fig2_temporal_error_comparison_en.png", "Figure 3 of the paper"),
    ("Figure 4 (error distribution)", "tables_figures.sh figures", f"{F}/fig3_statistical_error_distribution_en.png", "Figure 4 of the paper"),
    ("Figure 5 (trajectory and drift)", "tables_figures.sh figures", f"{F}/fig4_trajectory_and_drift_analysis_en.png", "Figure 5 of the paper"),
    ("Figure 6 (Bland-Altman, gait parameters)", "tables_figures.sh figures", f"{F}/fig5_biomechanical_agreement_en.png", "Figure 6 of the paper"),
    ("Sections 4.4 and 4.5 (gait metrics, Figure 5 and 6 values)", "tables_figures.sh figures",
     "runs/figures3d/figs.log", "reference_results/figures3d/figs.log"),
    ("Figure S1 (architecture search)", "tables_figures.sh figures", f"{F}/fig8_architecture_search_2x2.png",
     "Figure S1 of the Supplementary Materials"),
]


def main():
    md = ["# Tables and figures of the paper", "",
          "Produced by the scripts in reproducibility/. Status: whether the output exists in your runs.", "",
          "| Paper | Script | Your output | Status | Compare with |", "|---|---|---|---|---|"]
    for item, script, out, ref in ITEMS:
        if ref is None:
            ref = out.replace(R3 + "/", "reference_results/revision3d_leg/")
        p = ROOT / out
        exists = (p.is_dir() and any(p.iterdir())) if out.endswith("/") else p.exists()
        if exists:
            ok = "present"
        elif "arch_search" in script or "cutoff_check" in script:  # not rerun by option A
            ok = "not rerun (use the reference)"
        else:
            ok = "**missing**"
        md.append(f"| {item} | {script} | `{out}` | {ok} | {ref if ' ' in ref else '`' + ref + '`'} |")
    (ROOT / R3).mkdir(parents=True, exist_ok=True)
    (ROOT / R3 / "INDEX.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
