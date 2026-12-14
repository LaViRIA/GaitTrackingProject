# Architecture search: summary (stages 1–3)

The winners were chosen on the 5 validation subjects only: 240 trainings over 3 + 2 seeds (`arch_stage1.md`, `arch_final.md`). They were then scored **once** on the 20 test trials, 5 seeds each (`arch_test_winners.md`). Differences from the architectures of the paper: Welch t-test over seeds (different architectures are not paired by seed). The architectures of the paper were fixed before the search; the search is a sensitivity analysis and its test scores were not used to choose.

- **Metric.** Global and pelvis-relative MPJPE (cm, P95-trimmed), the same metric as Table 4.
- **Current models.** These are the Table 4 runs, which they reproduce: TCN 9.74, Transformer 9.72 (seed set 42, 1, 2, 5, 4, where spare seed 5 replaces the diverged seed 3), TTL 10.27.

| Family | Winner (id) | Params | Val. MPJPE, winner / current | **Test MPJPE, winner** | **Test MPJPE, current** | Δ (test), Welch | Test Rel. MPJPE, winner / current |
|---|---|---|---|---|---|---|---|
| TCN | `d6_w1_h24`: 6 blocks [8,16,32,32,32,32], dilations 1–32, head 24 | 22,893 (current 14,549) | 8.27 / 8.72 | **9.43 ± 0.74** | 9.74 ± 0.59 | −0.31 (p = 0.49) | 4.85 / 4.77 |
| Transformer | `h12_a2_l2`: BiLSTM 2 × 12, 2 attention layers × 4 heads | 18,935 (current 27,455) | 9.38 / 10.01 | **9.79 ± 0.62** | 9.72 ± 1.47 | +0.07 (p = 0.93) | 5.14 / 5.11 |
| TTL | `w05_h8_a2`: TCN [8,8,16], BiLSTM 8, 2 attention layers | 10,893 (current 98,869) | 8.16 / 10.22 | **10.01 ± 0.62** | 10.27 ± 0.70 | −0.26 (p = 0.56) | 4.89 / 4.76 |

## Reading

- **No significant improvement in test MPJPE.** No winner improves significantly on its current model. The validation gains (TCN 0.45 cm, Transformer 0.6 cm, TTL 2.1 cm) shrink to 0.3 cm or less on the test subjects. This is the expected optimism of picking the best of many candidates on a 5-subject validation set.
- **The family ranking is unchanged.** TCN ≈ Transformer < TTL in global MPJPE.
- **The search mainly buys robustness and economy:**
  - The Transformer winner has a third fewer parameters, its seed SD is less than half the current one's (0.62 against 1.47), and it diverged in none of its 5 seeds. The current Transformer diverged in 2 of 8.
  - The TTL winner has a ninth of the current TTL's parameters at equal or slightly better global error.
- **Pelvis-relative error worsens slightly for the selected TCN and TTL models** (+0.1 cm). The trade-off seen in the screen holds for TTL (capacity helps the local pose a little and hurts the global trajectory), while the selected TCN also trades 0.08 cm of pose accuracy for 0.31 cm lower global error.
- **Size and shape matter little within a broad range.** Accuracy is flat over roughly 10–60k parameters. Larger models (> 100k) are consistently worse in global MPJPE (screen, `arch_stage1_*.png`). This answers the "ad hoc architecture" criticism: the current architectures are within noise of the best in their families.
