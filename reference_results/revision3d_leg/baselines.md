# Baselines and analytical stage ablation

All rows use the same 20 test trials and the paper's P95-trimmed metrics. The two integration baselines reuse the analytical pelvis-relative pose, so they differ only in the global displacement.

| Method | MPJPE | MPJPE untrimmed | Rel. MPJPE | pelvis endpoint (m) | ΔMPJPE vs full |
|---|---|---|---|---|---|
| Analytical pipeline (full) | 0.1182 | 0.1282 | 0.0680 | 0.1971 | 0.0000 |
|   EKF instead of Madgwick | 0.1300 | 0.1399 | 0.0682 | 0.2359 | 0.0118 |
|   without PCA heading alignment | 0.1763 | 0.1924 | 0.0709 | 0.3373 | 0.0581 |
|   pelvis = right femur (no SLERP) | 0.1225 | 0.1323 | 0.0705 | 0.2052 | 0.0044 |
|   without swing override | 0.1182 | 0.1282 | 0.0680 | 0.1971 | 0.0000 |
|   support foot from optical reference (oracle: slower ankle) | 0.1244 | 0.1349 | 0.0680 | 0.2187 | 0.0062 |
|   support foot from optical reference (oracle: lower ankle) | 0.1620 | 0.1860 | 0.0680 | 0.3547 | 0.0438 |
| Strapdown double integration (femoral IMUs) | 0.3448 | 0.4157 | 0.0680 | 1.0395 |  |
| Strapdown + ZUPT (shank IMUs; stance = analytical support foot) | 0.3442 | 0.3786 | 0.0680 | 0.9056 |  |
| Strapdown + ZUPT (shank IMUs; stance = low-rate IMU detector) | 0.2479 | 0.2795 | 0.0680 | 0.7121 |  |
| Strapdown + ZUPT (shank IMUs; stance from optical reference) | 0.4700 | 0.5104 | 0.0680 | 1.0864 |  |
| TCN Lite (released) | 0.0978 | 0.1114 | 0.0477 | 0.1907 |  |
| Transformer (released) | 0.0852 | 0.0948 | 0.0513 | 0.1297 |  |

Agreement of the IMU support-foot heuristic with the optical support foot (after the 1 s rest): 78.0 ± 6.3 % of samples.
