"""Write runs/revision3d_leg/INDEX.md: each table and figure of the paper, the file that holds it in
your runs, whether it exists, and the reference file to compare it with.
Usage: .venv/bin/python reproducibility/index_outputs.py"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R3 = "runs/revision3d_leg"
F = "runs/figures3d/paper_output/figures"
ITEMS = [  # (paper item, produced by, output, reference)
    ("Table II (latency)", "tables_figures.sh timing", "runs/timing/",
     "reference_results/timing/ (compare ratios; absolute times depend on the machine)"),
    ("Analytical hyperparameters (additional results, not in the paper; Sec. III-E)", "tables_figures.sh tune", f"{R3}/tune3d.md", None),
    ("Sensitivity (additional results, not in the paper)", "tables_figures.sh analyses", f"{R3}/sensitivity.md", None),
    ("Table III (global accuracy, 5 seeds)", "test_networks.sh main", f"{R3}/aggregate3d.json", None),
    ("Per-subject results (additional, not in the paper), Secs. IV-A, IV-C, IV-D", "tables_figures.sh analyses", f"{R3}/analysis_main.md", None),
    ("Table VI (integration baselines)", "tables_figures.sh analyses", f"{R3}/baselines.md", None),
    ("Ablations (additional results, not in the paper)", "test_networks.sh ablations", f"{R3}/ablation4.md", None),
    ("Table IV (TransPose-style network)", "test_networks.sh transpose", f"{R3}/transpose_test.md", None),
    ("Table IV (velocity network only)", "test_networks.sh transpose", f"{R3}/transpose_test_ve.md", None),
    ("Sec. IV-B (TransPose-style, variant selection on validation)", "test_networks.sh transpose",
     f"{R3}/transpose_val.md", None),
    ("Sec. IV-B (each translation branch alone, validation)", "test_networks.sh transpose",
     f"{R3}/transpose_val_foot.md", None),
    ("Sec. IV-B (velocity network alone, validation)", "test_networks.sh transpose", f"{R3}/transpose_val_ve.md", None),
    ("Table V (gait parameters)", "tables_figures.sh analyses", f"{R3}/analysis_main.md", None),
    ("Misplacement and online operation (additional results, not in the paper; Sec. IV-G)", "tables_figures.sh analyses", f"{R3}/robustness.md", None),
    ("Reference quality, Sec. IV-G; Sec. III-B (segment lengths)", "tables_figures.sh reference", f"{R3}/eval3d.md", None),
    ("Sec. III-B (observed frames only)", "tables_figures.sh reference", f"{R3}/observed.md", None),
    ("Sec. III-B (dataset statistics and anthropometry)", "tables_figures.sh reference", f"{R3}/reference_dataset.md", None),
    ("Augmentation pilot (additional results, not in the paper)", "test_networks.sh pilot", "runs/revision3d/pilot3d.json",
     "reference_results/revision3d/pilot3d.json"),
    ("Input cutoff of the networks, validation (additional results, not in the paper)", "cutoff_check.sh (retrain and full only)",
     f"{R3}/cutoff_check.md", None),
    ("Sec. IV-B (inference time vs TransPose-style)", "tables_figures.sh timing", f"{R3}/timing_transpose.txt", None),
    ("Sec. V (Subject 21)", "tables_figures.sh analyses", f"{R3}/subject21.md", None),
    ("Weights, memory, load (additional results, not in the paper)", "tables_figures.sh analyses", f"{R3}/resources.md", None),
    ("Architecture search, validation (additional results, not in the paper)", "arch_search.sh", f"{R3}/arch_final.md", None),
    ("Selected architectures, test (additional results, not in the paper)", "arch_search.sh", f"{R3}/arch_test_winners.md", None),
    ("Fig. 2 (3D joint trajectories)", "tables_figures.sh figures", f"{F}/fig6_3d_joint_trajectories_en.png", "Fig. 2 of the paper"),
    ("Temporal error (additional figure, not in the paper)", "tables_figures.sh figures", f"{F}/fig2_temporal_error_comparison_en.png", "additional figure, not in the paper"),
    ("Fig. 3 (error distribution)", "tables_figures.sh figures", f"{F}/fig3_statistical_error_distribution_en.png", "Fig. 3 of the paper"),
    ("Fig. 4 (trajectory and drift)", "tables_figures.sh figures", f"{F}/fig4_trajectory_and_drift_analysis_en.png", "Fig. 4 of the paper"),
    ("Fig. 5 (Bland-Altman, gait parameters)", "tables_figures.sh figures", f"{F}/fig5_biomechanical_agreement_en.png", "Fig. 5 of the paper"),
    ("Secs. IV-D and IV-E (gait metrics, Fig. 4 and 5 values)", "tables_figures.sh figures",
     "runs/figures3d/figs.log", "reference_results/figures3d/figs.log"),
    ("Architecture search (additional figure, not in the paper)", "tables_figures.sh figures", f"{F}/fig8_architecture_search_2x2.png",
     "additional figure, not in the paper"),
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
