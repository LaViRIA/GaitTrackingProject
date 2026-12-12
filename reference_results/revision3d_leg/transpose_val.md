# TransPose-style network vs TCN Lite (val_subjects)

P95-trimmed global and pelvis-relative MPJPE (cm), mean ± SD over seeds; ATE: mean pelvis position error; END: pelvis error at the last frame (cm).

| model | params | seeds (diverged) | MPJPE | Rel. MPJPE | ATE | END |
|---|---|---|---|---|---|---|
| TCN Lite (paper) | 14,549 | [42, 1, 2, 3, 4] | 8.70 ± 0.49 | 3.69 ± 0.03 | 7.68 ± 0.41 | 12.87 ± 1.05 |
| TransPose-style, TransPose widths (256/64/64/256) | 4,044,445 | [42, 1, 2, 3, 4] ([]) | 20.42 ± 3.88 | 3.56 ± 0.04 | 21.20 ± 3.96 | 42.20 ± 8.73 |
| TransPose-style, quarter widths (64/16/16/64) | 261,565 | [42, 1, 2, 3, 4] ([]) | 21.80 ± 0.99 | 3.44 ± 0.03 | 22.21 ± 0.85 | 43.77 ± 2.37 |

Selected on validation (lowest mean MPJPE; within 1 SE, fewest parameters): **tps** (quarter widths (64/16/16/64)).
