# TransPose-style network vs TCN Lite (val_subjects)

P95-trimmed global and pelvis-relative MPJPE (cm), mean ± SD over seeds; ATE: mean pelvis position error; END: pelvis error at the last frame (cm).

| model | params | seeds (diverged) | MPJPE | Rel. MPJPE | ATE | END |
|---|---|---|---|---|---|---|
| TCN Lite (paper) | 14,549 | [42, 1, 2, 3, 4] | 8.70 ± 0.49 | 3.69 ± 0.03 | 7.68 ± 0.41 | 12.87 ± 1.05 |
| TransPose-style, TransPose widths (256/64/64/256) | 4,044,445 | [42, 1, 2, 3, 4] ([]) | 21.46 ± 3.89 | 3.56 ± 0.04 | 22.47 ± 3.94 | 44.82 ± 8.65 |
| TransPose-style, quarter widths (64/16/16/64) | 261,565 | [42, 1, 2, 3, 4] ([]) | 23.16 ± 1.09 | 3.44 ± 0.03 | 23.84 ± 0.95 | 47.06 ± 2.72 |

Validation scores of one translation branch alone (Section 4.2); the variant is selected with the fused translation (transpose_val).
