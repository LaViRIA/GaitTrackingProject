# 3D reference: quality, heading and per-axis errors (3D switch)

Reference: `revision/gt3d.py` (joint centres from the ArUco marker poses; far hip constructed from the near hip marker). Metrics in m. MPJPE and RelMPJPE are P95-trimmed per joint as in Table III; per-axis errors, lateral pelvis ATE and the observed-only MPJPE are untrimmed means. Networks: the five main seeds (divergence rule applied) of TCN Lite and the Transformer, trained on the 3D reference with ±15° rotation augmentation.

## Reference quality (all 100 trials)

Hip-joint-centre separation 16.6 cm on average, 0.540 ± 0.075 of the tape hip width. Within-trial SD of segment lengths on frames where both markers were detected (a rigid segment would give 0):

| quantity | mean | SD | max |
|---|---|---|---|
| femur far SD (cm) | 3.20 | 1.09 | 6.65 |
| femur near SD (cm) | 1.29 | 0.41 | 2.53 |
| pelvis lateral SD (cm) | 4.09 | 1.23 | 7.92 |
| pelvis lateral range (cm) | 16.08 | 5.05 | 37.93 |
| tibia far SD (cm) | 1.39 | 0.57 | 4.63 |
| tibia near SD (cm) | 1.28 | 0.38 | 3.16 |

## Anchored at frame 0 (translation only; primary)

| Method | MPJPE | RelMPJPE | MPJPE_untrimmed | |dX| | |dY| | |dZ| | lat. pelvis ATE | MPJPE obs. (untrimmed) |
|---|---|---|---|---|---|---|---|---|
| Analytical | 0.1182 | 0.0680 | 0.1282 | 0.0676 | 0.0880 | 0.0282 | 0.0869 | 0.1298 |
| TCN Lite s42 | 0.0978 | 0.0477 | 0.1114 | 0.0774 | 0.0550 | 0.0259 | 0.0503 | 0.1090 |
| TCN Lite s1 | 0.1004 | 0.0485 | 0.1125 | 0.0778 | 0.0515 | 0.0280 | 0.0458 | 0.1101 |
| TCN Lite s2 | 0.0872 | 0.0470 | 0.0976 | 0.0678 | 0.0464 | 0.0270 | 0.0409 | 0.0950 |
| TCN Lite s3 | 0.1019 | 0.0474 | 0.1148 | 0.0803 | 0.0570 | 0.0262 | 0.0527 | 0.1120 |
| TCN Lite s4 | 0.0998 | 0.0478 | 0.1089 | 0.0731 | 0.0526 | 0.0296 | 0.0469 | 0.1069 |
| TCN Lite, mean ± SD over 5 seeds | 0.0974 ± 0.0059 | 0.0477 ± 0.0005 | 0.1090 ± 0.0067 | 0.0753 ± 0.0049 | 0.0525 ± 0.0040 | 0.0273 ± 0.0015 | 0.0473 ± 0.0045 | 0.1066 ± 0.0068 |
| Transformer s42 | 0.1166 | 0.0517 | 0.1277 | 0.0888 | 0.0612 | 0.0304 | 0.0569 | 0.1257 |
| Transformer s1 | 0.0834 | 0.0499 | 0.0916 | 0.0539 | 0.0516 | 0.0261 | 0.0476 | 0.0899 |
| Transformer s2 | 0.1084 | 0.0510 | 0.1200 | 0.0855 | 0.0595 | 0.0260 | 0.0537 | 0.1187 |
| Transformer s5 | 0.0852 | 0.0513 | 0.0948 | 0.0623 | 0.0452 | 0.0293 | 0.0396 | 0.0928 |
| Transformer s4 | 0.0922 | 0.0515 | 0.1009 | 0.0621 | 0.0519 | 0.0316 | 0.0472 | 0.0988 |
| Transformer, mean ± SD over 5 seeds | 0.0972 ± 0.0147 | 0.0511 ± 0.0007 | 0.1070 ± 0.0160 | 0.0705 ± 0.0156 | 0.0539 ± 0.0065 | 0.0287 ± 0.0025 | 0.0490 ± 0.0067 | 0.1052 ± 0.0161 |

## Common frames: every method on the 7124 frames valid for all methods (trimmed and untrimmed MPJPE, m)

| Method | MPJPE | MPJPE_untrimmed |
|---|---|---|
| Analytical | 0.1171 | 0.1269 |
| TCN Lite s42 | 0.0978 | 0.1114 |
| TCN Lite s1 | 0.1004 | 0.1125 |
| TCN Lite s2 | 0.0872 | 0.0976 |
| TCN Lite s3 | 0.1019 | 0.1148 |
| TCN Lite s4 | 0.0998 | 0.1089 |
| TCN Lite, mean ± SD over 5 seeds | 0.0974 ± 0.0059 | 0.1090 ± 0.0067 |
| Transformer s42 | 0.1166 | 0.1277 |
| Transformer s1 | 0.0834 | 0.0916 |
| Transformer s2 | 0.1084 | 0.1200 |
| Transformer s5 | 0.0852 | 0.0948 |
| Transformer s4 | 0.0922 | 0.1009 |
| Transformer, mean ± SD over 5 seeds | 0.0972 ± 0.0147 | 0.1070 ± 0.0160 |

## Anchored at frame 0 and yaw-aligned (secondary)

Walking-path heading of the reference relative to the camera X axis (line fit of the pelvis path): -1.77 ± 1.72° (range -4.6 to 2.3°). Fitted |yaw| correction per trial: Analytical 3.7° (max 9.8°); TCN Lite 1.8° (max 6.0°); Transformer 1.8° (max 6.9°).

| Method | MPJPE | RelMPJPE | MPJPE_untrimmed | |dX| | |dY| | |dZ| | lat. pelvis ATE | MPJPE obs. (untrimmed) |
|---|---|---|---|---|---|---|---|---|
| Analytical | 0.0878 | 0.0669 | 0.0940 | 0.0667 | 0.0406 | 0.0282 | 0.0290 | 0.0939 |
| TCN Lite s42 | 0.0855 | 0.0482 | 0.0988 | 0.0784 | 0.0312 | 0.0259 | 0.0217 | 0.0970 |
| TCN Lite s1 | 0.0875 | 0.0486 | 0.0998 | 0.0782 | 0.0316 | 0.0280 | 0.0221 | 0.0977 |
| TCN Lite s2 | 0.0789 | 0.0473 | 0.0893 | 0.0680 | 0.0312 | 0.0270 | 0.0217 | 0.0869 |
| TCN Lite s3 | 0.0883 | 0.0479 | 0.1013 | 0.0808 | 0.0323 | 0.0262 | 0.0234 | 0.0990 |
| TCN Lite s4 | 0.0876 | 0.0481 | 0.0966 | 0.0739 | 0.0325 | 0.0296 | 0.0231 | 0.0950 |
| TCN Lite, mean ± SD over 5 seeds | 0.0856 ± 0.0039 | 0.0480 ± 0.0005 | 0.0972 ± 0.0047 | 0.0759 ± 0.0050 | 0.0317 ± 0.0006 | 0.0273 ± 0.0015 | 0.0224 ± 0.0008 | 0.0951 ± 0.0048 |
| Transformer s42 | 0.0998 | 0.0524 | 0.1112 | 0.0892 | 0.0324 | 0.0304 | 0.0228 | 0.1097 |
| Transformer s1 | 0.0706 | 0.0500 | 0.0783 | 0.0545 | 0.0314 | 0.0261 | 0.0217 | 0.0767 |
| Transformer s2 | 0.0947 | 0.0517 | 0.1061 | 0.0864 | 0.0321 | 0.0260 | 0.0219 | 0.1049 |
| Transformer s5 | 0.0772 | 0.0515 | 0.0869 | 0.0627 | 0.0318 | 0.0293 | 0.0224 | 0.0852 |
| Transformer s4 | 0.0809 | 0.0515 | 0.0882 | 0.0625 | 0.0314 | 0.0316 | 0.0219 | 0.0863 |
| Transformer, mean ± SD over 5 seeds | 0.0846 ± 0.0122 | 0.0514 ± 0.0009 | 0.0941 ± 0.0139 | 0.0711 ± 0.0157 | 0.0318 ± 0.0004 | 0.0287 ± 0.0025 | 0.0221 ± 0.0004 | 0.0925 ± 0.0141 |

## Sensitivity to the marker-to-joint-centre inset (MPJPE, m; main setting 5.0 / 3.5 cm)

| inset knee/ankle (cm) | Analytical | TCN Lite s42 (released) | Transformer s5 (released) |
|---|---|---|---|
| 0 / 0.0 | 0.1148 | 0.0972 | 0.0827 |
| 3 / 2.0 | 0.1165 | 0.0970 | 0.0837 |
| 5 / 3.5 | 0.1182 | 0.0978 | 0.0852 |
| 7 / 5.0 | 0.1204 | 0.0993 | 0.0873 |
