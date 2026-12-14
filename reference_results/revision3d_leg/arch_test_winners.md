# Architecture search: test_winners (test subjects)

Global MPJPE and pelvis-relative MPJPE (cm, P95-trimmed), mean over the non-diverged seeds; SE = SD/sqrt(n). Diverged: best validation loss > 3x the family median. Selected: fewest parameters among the candidates within one SE of the best mean.

## tcn

Best mean: `tcn:d6_w1_h24`; within 1 SE: `tcn:d6_w1_h24`, `tcn:base`; **selected: `tcn:base`**.

| rank | candidate | params | n | diverged | MPJPE | SD | Rel. MPJPE | per seed |
|---|---|---|---|---|---|---|---|---|
| 1 | tcn:d6_w1_h24 | 22,893 | 5 | 0 | 9.43 | 0.74 | 4.85 | s42: 9.4, s1: 9.0, s2: 9.0, s3: 10.7, s4: 9.0 |
| 2 | tcn:base (paper) | 14,549 | 5 | 0 | 9.74 | 0.59 | 4.77 | s42: 9.8, s1: 10.0, s2: 8.7, s3: 10.2, s4: 10.0 |

Difference from the architecture of the paper (Welch t-test over seeds; different architectures are not paired by seed):

- `tcn:d6_w1_h24`: -0.31 cm (Welch p = 0.49)

## trans

Best mean: `trans:base`; within 1 SE: `trans:base`, `trans:h12_a2_l2`; **selected: `trans:h12_a2_l2`**.

| rank | candidate | params | n | diverged | MPJPE | SD | Rel. MPJPE | per seed |
|---|---|---|---|---|---|---|---|---|
| 1 | trans:base (paper) | 27,455 | 5 | 0 | 9.72 | 1.47 | 5.11 | s42: 11.7, s1: 8.3, s2: 10.8, s5: 8.5, s4: 9.2 |
| 2 | trans:h12_a2_l2 | 18,935 | 5 | 0 | 9.79 | 0.62 | 5.14 | s42: 9.2, s1: 9.2, s2: 10.5, s3: 9.8, s4: 10.3 |

Difference from the architecture of the paper (Welch t-test over seeds; different architectures are not paired by seed):

- `trans:h12_a2_l2`: +0.07 cm (Welch p = 0.93)

## ttl

Best mean: `ttl:w05_h8_a2`; within 1 SE: `ttl:w05_h8_a2`, `ttl:base`; **selected: `ttl:w05_h8_a2`**.

| rank | candidate | params | n | diverged | MPJPE | SD | Rel. MPJPE | per seed |
|---|---|---|---|---|---|---|---|---|
| 1 | ttl:w05_h8_a2 | 10,893 | 5 | 0 | 10.01 | 0.62 | 4.89 | s42: 10.7, s1: 10.1, s2: 10.0, s3: 10.3, s4: 9.0 |
| 2 | ttl:base (paper) | 98,869 | 5 | 0 | 10.27 | 0.70 | 4.76 | s42: 10.7, s1: 10.4, s2: 10.7, s3: 10.5, s4: 9.1 |

Difference from the architecture of the paper (Welch t-test over seeds; different architectures are not paired by seed):

- `ttl:w05_h8_a2`: -0.26 cm (Welch p = 0.56)
