# Architecture search: final (val subjects)

Global MPJPE and pelvis-relative MPJPE (cm, P95-trimmed), mean over the non-diverged seeds; SE = SD/sqrt(n). Diverged: best validation loss > 3x the family median. Selected: fewest parameters among the candidates within one SE of the best mean.

## tcn

Best mean: `tcn:d6_w1_h24`; within 1 SE: `tcn:d6_w1_h24`; **selected: `tcn:d6_w1_h24`**.

| rank | candidate | params | n | diverged | MPJPE | SD | Rel. MPJPE | per seed |
|---|---|---|---|---|---|---|---|---|
| 1 | tcn:d6_w1_h24 | 22,893 | 5 | 0 | 8.27 | 0.57 | 3.77 | s42: 8.3, s1: 7.3, s2: 8.8, s3: 8.5, s4: 8.4 |
| 2 | tcn:d6_w1_k3 | 17,045 | 5 | 0 | 8.60 | 0.31 | 3.70 | s42: 8.3, s1: 8.8, s2: 8.3, s3: 8.6, s4: 9.0 |
| 3 | tcn:d4_w1_p01 | 14,549 | 5 | 0 | 8.65 | 0.43 | 3.66 | s42: 9.1, s1: 8.3, s2: 8.1, s3: 8.9, s4: 8.8 |
| 4 | tcn:base (paper) | 14,549 | 5 | 0 | 8.72 | 0.50 | 3.69 | s42: 9.3, s1: 8.5, s2: 8.0, s3: 8.6, s4: 9.2 |

## trans

Best mean: `trans:h12_a2_l2`; within 1 SE: `trans:h12_a2_l2`; **selected: `trans:h12_a2_l2`**.

| rank | candidate | params | n | diverged | MPJPE | SD | Rel. MPJPE | per seed |
|---|---|---|---|---|---|---|---|---|
| 1 | trans:h12_a2_l2 | 18,935 | 5 | 0 | 9.38 | 0.75 | 4.08 | s42: 8.3, s1: 8.9, s2: 10.1, s3: 9.7, s4: 9.9 |
| 2 | trans:base (paper) | 27,455 | 4 | 1 | 10.01 | 1.14 | 4.07 | s42: 11.5, s1: 8.8, s2: 10.3, s4: 9.6 |
| 3 | trans:h12_a3_l1 | 20,159 | 5 | 0 | 10.21 | 2.97 | 4.04 | s42: 8.4, s1: 10.5, s2: 8.2, s3: 15.3, s4: 8.7 |
| 4 | trans:h12_a2_n12 | 22,583 | 5 | 0 | 10.46 | 2.33 | 4.06 | s42: 9.6, s1: 9.6, s2: 8.4, s3: 14.5, s4: 10.3 |

## ttl

Best mean: `ttl:w05_h8_a2`; within 1 SE: `ttl:w05_h8_a2`, `ttl:w05_h16_a3`; **selected: `ttl:w05_h8_a2`**.

| rank | candidate | params | n | diverged | MPJPE | SD | Rel. MPJPE | per seed |
|---|---|---|---|---|---|---|---|---|
| 1 | ttl:w05_h8_a2 | 10,893 | 5 | 0 | 8.16 | 0.42 | 3.79 | s42: 8.0, s1: 8.2, s2: 8.1, s3: 8.8, s4: 7.7 |
| 2 | ttl:w05_h16_a3 | 36,397 | 5 | 0 | 8.29 | 0.33 | 3.69 | s42: 8.6, s1: 7.9, s2: 8.2, s3: 8.6, s4: 8.2 |
| 3 | ttl:w05_h16_a2 | 27,853 | 5 | 0 | 8.52 | 0.32 | 3.70 | s42: 8.4, s1: 8.7, s2: 8.0, s3: 8.6, s4: 8.8 |
| 4 | ttl:base (paper) | 98,869 | 5 | 0 | 10.22 | 0.99 | 3.61 | s42: 9.1, s1: 10.6, s2: 11.3, s3: 10.8, s4: 9.3 |
