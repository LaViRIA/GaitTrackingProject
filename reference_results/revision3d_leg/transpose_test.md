# TransPose-style network vs TCN Lite (test_subjects)

P95-trimmed global and pelvis-relative MPJPE (cm), mean ± SD over seeds; ATE: mean pelvis position error; END: pelvis error at the last frame (cm).

| model | params | seeds (diverged) | MPJPE | Rel. MPJPE | ATE | END |
|---|---|---|---|---|---|---|
| TCN Lite (paper) | 14,549 | [42, 1, 2, 3, 4] | 9.74 ± 0.59 | 4.77 ± 0.05 | 9.49 ± 0.88 | 16.98 ± 1.79 |
| TransPose-style, TransPose widths (256/64/64/256) | 4,044,445 | [42, 1, 2, 3, 4] ([]) | 20.34 ± 3.93 | 4.53 ± 0.05 | 22.46 ± 3.89 | 45.49 ± 7.82 |
| TransPose-style, quarter widths (64/16/16/64) | 261,565 | [42, 1, 2, 3, 4] ([]) | 19.60 ± 1.21 | 4.53 ± 0.04 | 21.37 ± 1.16 | 42.72 ± 3.34 |

Comparison with TCN Lite on the test trials:
- tp MPJPE: Δ = +10.59 cm (Welch p = 0.003); seed-paired Δ = +10.59 ± 4.20 (p = 0.005, n = 5)
- tp RelMPJPE: Δ = -0.24 cm (Welch p = 0.000); seed-paired Δ = -0.24 ± 0.10 (p = 0.007, n = 5)
- tps MPJPE: Δ = +9.86 cm (Welch p = 0.000); seed-paired Δ = +9.86 ± 1.63 (p = 0.000, n = 5)
- tps RelMPJPE: Δ = -0.24 cm (Welch p = 0.000); seed-paired Δ = -0.24 ± 0.08 (p = 0.003, n = 5)
