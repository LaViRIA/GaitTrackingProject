# TransPose-style network vs TCN Lite (val_subjects)

P95-trimmed global and pelvis-relative MPJPE (cm), mean ± SD over seeds; ATE: mean pelvis position error; END: pelvis error at the last frame (cm).

| model | params | seeds (diverged) | MPJPE | Rel. MPJPE | ATE | END |
|---|---|---|---|---|---|---|
| TCN Lite (paper) | 14,549 | [42, 1, 2, 3, 4] | 8.70 ± 0.49 | 3.69 ± 0.03 | 7.68 ± 0.41 | 12.87 ± 1.05 |
| TransPose-style, TransPose widths (256/64/64/256) | 4,044,445 | [42, 1, 2, 3, 4] ([]) | 13.98 ± 1.10 | 3.56 ± 0.04 | 13.91 ± 1.38 | 27.26 ± 2.88 |
| TransPose-style, quarter widths (64/16/16/64) | 261,565 | [42, 1, 2, 3, 4] ([]) | 12.07 ± 0.38 | 3.44 ± 0.03 | 11.80 ± 0.45 | 22.40 ± 0.99 |

Validation scores of one translation branch alone (Section 4.2); the variant is selected with the fused translation (transpose_val).
