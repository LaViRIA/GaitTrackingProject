# Revision analyses on the baseline predictions

Test set: 20 trials of subjects ['14', '15', '18', '21', '24'].

## A. Statistics

### A1. Global metrics (P95-trimmed as in the paper, and untrimmed)

| Method | MPJPE | MPJPE_untrimmed | MAE | RMSE | RelMPJPE | frames |
|---|---|---|---|---|---|---|
| Analytical | 0.1182 | 0.1282 | 0.0521 | 0.0670 | 0.0680 | 7231 |
| TCN Lite (seed 2, representative) | 0.0872 | 0.0976 | 0.0390 | 0.0496 | 0.0470 | 7124 |
| Transformer (seed 2) | 0.1084 | 0.1200 | 0.0476 | 0.0622 | 0.0510 | 7124 |
| TCN Lite (released) | 0.0978 | 0.1114 | 0.0421 | 0.0559 | 0.0477 | 7124 |
| Transformer (released) | 0.0852 | 0.0948 | 0.0379 | 0.0478 | 0.0513 | 7124 |

### A2. Distribution of per-frame mean joint error (m), common frames, untrimmed

| Method | mean | median | IQR | P95 | max |
|---|---|---|---|---|---|
| Analytical | 0.1269 | 0.1112 | 0.085–0.150 | 0.2498 | 0.3796 |
| TCN Lite (seed 2, representative) | 0.0976 | 0.0818 | 0.062–0.110 | 0.2330 | 0.3868 |
| Transformer (seed 2) | 0.1200 | 0.0996 | 0.073–0.144 | 0.2513 | 0.4224 |
| TCN Lite (released) | 0.1114 | 0.0814 | 0.059–0.139 | 0.2906 | 0.4725 |
| Transformer (released) | 0.0948 | 0.0813 | 0.063–0.105 | 0.2271 | 0.3460 |

### A3. Error by joint group and side, cm: mean (median), common frames, untrimmed

| Method | Hip | Knee | Ankle | Right leg | Left leg |
|---|---|---|---|---|---|
| Analytical | 12.8 (11.5) | 12.9 (11.6) | 12.4 (11.5) | 12.8 (11.7) | 12.5 (11.4) |
| TCN Lite (seed 2, representative) | 8.2 (6.7) | 10.4 (8.7) | 10.7 (9.3) | 9.8 (8.4) | 9.7 (8.3) |
| Transformer (seed 2) | 11.4 (10.3) | 12.3 (10.2) | 12.3 (10.2) | 12.0 (10.3) | 12.0 (10.1) |
| TCN Lite (released) | 10.6 (8.4) | 11.4 (8.4) | 11.5 (8.7) | 11.3 (8.6) | 11.0 (8.4) |
| Transformer (released) | 8.1 (6.9) | 9.9 (8.4) | 10.4 (9.3) | 9.5 (8.3) | 9.5 (8.1) |

Left vs right (per-trial mean error, paired Wilcoxon over 20 trials):

- Analytical: right 13.0 cm, left 12.6 cm, p = 0.409
- TCN Lite (seed 2, representative): right 9.8 cm, left 9.9 cm, p = 1.000
- Transformer (seed 2): right 12.0 cm, left 12.1 cm, p = 0.985
- TCN Lite (released): right 11.3 cm, left 11.3 cm, p = 0.812
- Transformer (released): right 9.6 cm, left 9.7 cm, p = 0.622

Near-camera vs far leg (direction R → right leg faces the camera, per dataset README):

- Analytical: near 13.4 cm, far 12.1 cm, p = 0.021
- TCN Lite (seed 2, representative): near 9.3 cm, far 10.4 cm, p = 0.001
- Transformer (seed 2): near 11.6 cm, far 12.5 cm, p = 0.015
- TCN Lite (released): near 10.6 cm, far 12.0 cm, p = 0.000
- Transformer (released): near 9.1 cm, far 10.2 cm, p = 0.001

### A4. Per-subject mean error (m), 4 trials each, common frames, untrimmed

| Subject | analytical | tcn_seed2 | trans_seed2 | tcn_released | trans_released |
|---|---|---|---|---|---|
| 14 | 0.1004 | 0.0744 | 0.1157 | 0.0814 | 0.0671 |
| 15 | 0.1649 | 0.1241 | 0.1234 | 0.1312 | 0.1007 |
| 18 | 0.1204 | 0.0842 | 0.0859 | 0.0620 | 0.0792 |
| 21 | 0.1386 | 0.1358 | 0.1754 | 0.2012 | 0.1621 |
| 24 | 0.1143 | 0.0748 | 0.1021 | 0.0893 | 0.0731 |

### A5. Paired comparisons with the analytical pipeline (per-trial mean error, 20 trials)

| Method | trials better | median diff (cm) | Wilcoxon p (trials) | subjects better | paired t p (subjects) |
|---|---|---|---|---|---|
| TCN Lite (seed 2, representative) | 15/20 | -3.74 | 0.00486 | 5/5 | 0.0148 |
| Transformer (seed 2) | 10/20 | -0.495 | 0.841 | 3/5 | 0.652 |
| TCN Lite (released) | 13/20 | -2.29 | 0.0696 | 4/5 | 0.513 |
| Transformer (released) | 14/20 | -3.39 | 0.0073 | 4/5 | 0.0997 |

### A6. Subject-cluster bootstrap 95 % CI (5000 resamples of the 5 test subjects)

| Method | MPJPE | 95% CI | reduction vs analytical, 95% CI | P(reduction>0) |
|---|---|---|---|---|
| Analytical | 0.1182 | 0.1038–0.1372 |  |  |
| TCN Lite (seed 2, representative) | 0.0872 | 0.0731–0.1100 | +17.7 to +32.3 % | 1.0000 |
| Transformer (seed 2) | 0.1084 | 0.0907–0.1347 | -11.2 to +24.5 % | 0.7970 |
| TCN Lite (released) | 0.0978 | 0.0716–0.1456 | -13.3 to +38.5 % | 0.8864 |
| Transformer (released) | 0.0852 | 0.0688–0.1172 | +7.7 to +36.7 % | 0.9948 |

With only five test subjects the subject-level CIs are wide; they quantify the between-subject generalisation uncertainty that the SD over five runs of Table 4 does not capture.

## B. Error by gait phase and drift

### B1. Knee and ankle error in the stance vs swing phase of the same leg (GT phase from ankle forward speed)

| Method | stance (cm) | swing (cm) | swing/stance |
|---|---|---|---|
| Analytical | 12.10 | 13.38 | 1.11 |
| TCN Lite (seed 2, representative) | 10.35 | 10.85 | 1.05 |
| Transformer (seed 2) | 12.12 | 12.50 | 1.03 |
| TCN Lite (released) | 11.48 | 11.38 | 0.99 |
| Transformer (released) | 9.75 | 10.76 | 1.10 |

### B2. Pelvis-relative error (cm) over the right-leg gait cycle (10 % bins, heel strike = 0 %)

| Method | 0-10% | 10-20% | 20-30% | 30-40% | 40-50% | 50-60% | 60-70% | 70-80% | 80-90% | 90-100% |
|---|---|---|---|---|---|---|---|---|---|---|
| Analytical | 9.4 | 9.1 | 8.9 | 9.1 | 9.6 | 8.8 | 8.5 | 9.0 | 9.6 | 9.4 |
| TCN Lite (seed 2, representative) | 6.1 | 7.0 | 7.3 | 6.4 | 5.8 | 5.8 | 6.6 | 7.3 | 6.5 | 5.9 |
| Transformer (seed 2) | 6.8 | 8.5 | 8.0 | 6.1 | 5.9 | 6.4 | 7.2 | 7.6 | 6.9 | 6.7 |
| TCN Lite (released) | 6.2 | 7.0 | 7.4 | 6.6 | 5.8 | 5.9 | 6.7 | 7.2 | 6.5 | 6.1 |
| Transformer (released) | 6.6 | 8.3 | 8.5 | 6.7 | 6.0 | 6.3 | 7.5 | 8.2 | 7.0 | 6.5 |

### B3. Pelvis drift vs distance walked (per trial)

| Method | ATE (cm) | endpoint (cm) | endpoint median (cm) | drift rate (cm/m) | drift rate median (cm/m) | worst endpoint (cm) |
|---|---|---|---|---|---|---|
| Analytical | 12.4 | 19.7 | 16.6 | 9.1 | 8.6 | 39.6 |
| TCN Lite (seed 2, representative) | 8.0 | 14.6 | 12.0 | 6.1 | 5.2 | 35.8 |
| Transformer (seed 2) | 11.2 | 20.3 | 16.6 | 8.9 | 8.4 | 40.5 |
| TCN Lite (released) | 10.4 | 19.1 | 18.1 | 8.1 | 7.7 | 47.5 |
| Transformer (released) | 8.0 | 13.0 | 8.6 | 6.0 | 4.9 | 33.8 |

Walked distance per trial: 2.45 ± 0.25 m (range 1.76–2.71 m).
Drift rate = least-squares slope through the origin of pelvis error vs distance walked; a value of 5 cm/m extrapolates to ~0.5 m after 10 m.

### B4. Per-trial pelvis endpoint error (cm) and drift rate (cm/m)

| trial | dist (m) | analytical end | analytical rate | tcn_seed2 end | tcn_seed2 rate | trans_seed2 end | trans_seed2 rate | tcn_released end | trans_released end |
|---|---|---|---|---|---|---|---|---|---|
| S24_mcd-0 | 2.7 | 16.2 | 8.4 | 5.6 | 3.0 | 16.5 | 5.9 | 18.1 | 8.8 |
| S24_mcd-1 | 2.3 | 27.5 | 11.8 | 9.8 | 4.4 | 15.9 | 6.5 | 16.3 | 7.2 |
| S24_mcd-2 | 2.5 | 15.1 | 6.6 | 9.7 | 4.5 | 15.5 | 7.4 | 14.2 | 6.5 |
| S24_mcd-3 | 2.4 | 30.4 | 11.8 | 10.6 | 4.8 | 16.4 | 6.6 | 12.8 | 7.4 |
| S18_mcd-0 | 2.7 | 26.9 | 12.7 | 15.4 | 5.2 | 12.7 | 5.3 | 9.5 | 5.1 |
| S18_mcd-1 | 2.4 | 9.2 | 4.2 | 6.7 | 3.3 | 13.9 | 5.8 | 3.6 | 8.2 |
| S18_mcd-2 | 2.6 | 9.5 | 5.8 | 9.6 | 2.9 | 11.5 | 6.5 | 7.9 | 7.8 |
| S18_mcd-3 | 2.4 | 12.2 | 7.5 | 7.0 | 3.7 | 10.6 | 4.0 | 3.5 | 8.5 |
| S14_mcd-0 | 2.5 | 17.0 | 8.8 | 13.4 | 5.1 | 25.9 | 10.5 | 19.0 | 9.1 |
| S14_mcd-1 | 1.8 | 10.5 | 7.7 | 8.0 | 5.2 | 19.7 | 11.4 | 11.7 | 5.1 |
| S14_mcd-2 | 2.6 | 17.3 | 5.4 | 18.5 | 6.4 | 34.0 | 12.7 | 20.8 | 15.4 |
| S14_mcd-3 | 1.8 | 14.0 | 9.8 | 7.5 | 5.3 | 18.8 | 11.2 | 9.6 | 8.0 |
| S21_mcd-0 | 2.6 | 28.8 | 12.1 | 8.6 | 5.4 | 34.8 | 15.5 | 29.9 | 22.1 |
| S21_mcd-1 | 2.7 | 15.7 | 4.1 | 35.8 | 12.7 | 16.8 | 7.7 | 47.5 | 22.3 |
| S21_mcd-2 | 2.3 | 28.2 | 12.3 | 15.0 | 5.5 | 40.5 | 16.0 | 34.6 | 33.8 |
| S21_mcd-3 | 2.4 | 27.0 | 9.8 | 32.6 | 12.5 | 21.0 | 10.2 | 35.8 | 30.0 |
| S15_mcd-0 | 2.6 | 9.7 | 7.4 | 15.1 | 5.6 | 30.6 | 9.7 | 26.7 | 19.7 |
| S15_mcd-1 | 2.6 | 31.8 | 14.2 | 23.6 | 10.2 | 7.3 | 6.3 | 18.2 | 6.4 |
| S15_mcd-2 | 2.6 | 7.8 | 3.2 | 16.3 | 4.8 | 28.3 | 9.1 | 22.9 | 19.5 |
| S15_mcd-3 | 2.5 | 39.6 | 18.5 | 22.7 | 11.3 | 16.0 | 9.5 | 18.7 | 8.7 |

## C. Gait parameters (per trial, n = 20)

| Method | cadence, paper method | minima/ankle | cadence, knee autocorr. | stance % | net speed (m/s) | R knee peak (°) | R knee ROM (°) |
|---|---|---|---|---|---|---|---|
| Optical GT | 95.4 ± 12.8 | 2.9 | 86.4 ± 10.9 | 57.7 ± 3.6 | 0.69 ± 0.12 | 60.0 ± 13.1 | 58.5 ± 13.5 |
| Analytical | 99.0 ± 13.3 | 2.7 | 82.9 ± 9.5 | 63.9 ± 2.9 | 0.66 ± 0.13 | 60.2 ± 6.4 | 59.3 ± 6.3 |
| TCN Lite (seed 2, representative) | 86.8 ± 16.9 | 2.1 | 83.1 ± 9.3 | 52.1 ± 4.7 | 0.67 ± 0.10 | 44.5 ± 5.3 | 43.8 ± 5.7 |
| Transformer (seed 2) | 92.5 ± 17.9 | 2.2 | 82.5 ± 9.4 | 43.0 ± 7.3 | 0.66 ± 0.12 | 36.4 ± 3.4 | 33.0 ± 3.6 |
| TCN Lite (released) | 81.7 ± 8.4 | 2.2 | 83.0 ± 9.4 | 55.3 ± 3.8 | 0.65 ± 0.11 | 45.2 ± 3.2 | 44.1 ± 3.8 |
| Transformer (released) | 84.2 ± 12.6 | 1.8 | 83.0 ± 9.3 | 39.8 ± 5.6 | 0.67 ± 0.11 | 34.9 ± 3.0 | 33.1 ± 4.3 |

'cadence, paper method' reproduces the manuscript's heel-strike detector (ankle-height minima ≥ 0.7 s apart, prominence ≥ 8 mm, consecutive minima taken as one stride). 'minima/ankle' is the mean number of minima it found per ankle and trial. 'cadence, knee autocorr.' uses the stride period from the autocorrelation of the knee-flexion angle, which does not depend on the ankle height. Stance % uses the ankle forward-speed threshold of B1.

### C2. Bland–Altman (method − GT) per trial

| Method | cadence (knee) steps/min | stance % | net speed m/s | knee peak ° |
|---|---|---|---|---|
| Analytical | -3.43 [-20.11, +13.26] r=0.68 | +6.23 [+3.18, +9.28] r=0.92 | -0.03 [-0.09, +0.03] r=0.98 | +0.19 [-26.25, +26.63] r=0.23 |
| TCN Lite (seed 2, representative) | -3.28 [-19.62, +13.06] r=0.69 | -5.58 [-20.20, +9.04] r=-0.51 | -0.02 [-0.11, +0.06] r=0.94 | -15.47 [-43.56, +12.62] r=0.03 |
| Transformer (seed 2) | -3.91 [-20.70, +12.87] r=0.67 | -14.64 [-31.75, +2.48] r=-0.12 | -0.04 [-0.13, +0.06] r=0.91 | -23.62 [-50.74, +3.51] r=0.00 |
| TCN Lite (released) | -3.32 [-19.49, +12.85] r=0.69 | -2.34 [-14.70, +10.01] r=-0.37 | -0.05 [-0.13, +0.04] r=0.94 | -14.79 [-42.15, +12.57] r=-0.05 |
| Transformer (released) | -3.38 [-19.58, +12.82] r=0.69 | -17.88 [-30.12, -5.64] r=0.20 | -0.03 [-0.10, +0.05] r=0.95 | -25.10 [-52.64, +2.44] r=-0.10 |
