# Evaluation on observed optical frames only

Share of evaluated IMU frames whose marker was detected within ±20 ms, and share lying in a gap longer than 100 ms (i.e. > 100 ms from the nearest detection):

| joint marker | observed | in gap > 100 ms | in gap > 300 ms |
|---|---|---|---|
| hip | 98.0 % | 0.4 % | 0.0 % |
| knee R | 81.8 % | 8.1 % | 0.1 % |
| knee L | 86.2 % | 5.0 % | 0.0 % |
| ankle R | 91.0 % | 2.2 % | 1.2 % |
| ankle L | 94.8 % | 0.0 % | 0.0 % |

## MPJPE (m), P95-trimmed per joint as in the paper unless noted

| Method | MPJPE (paper, interpolated GT) | MPJPE observed only | untrimmed, interpolated | untrimmed, observed | knee (obs.) | ankle (obs.) |
|---|---|---|---|---|---|---|
| Analytical | 0.1182 | 0.1200 | 0.1282 | 0.1299 | 0.1225 | 0.1169 |
| TCN Lite (seed 2) | 0.0872 | 0.0854 | 0.0976 | 0.0955 | 0.0891 | 0.0959 |
| Transformer (seed 2) | 0.1084 | 0.1073 | 0.1200 | 0.1188 | 0.1083 | 0.1102 |
| TCN Lite (released) | 0.0978 | 0.0960 | 0.1114 | 0.1092 | 0.0966 | 0.0998 |
| Transformer (released) | 0.0852 | 0.0836 | 0.0948 | 0.0931 | 0.0863 | 0.0933 |

Reduction vs analytical on observed frames: TCN Lite (seed 2) +28.8 %; Transformer (seed 2) +10.6 %; TCN Lite (released) +20.0 %; Transformer (released) +30.3 %

Note: 3D reference (ArUco marker poses); the far-side hip is constructed from the near (camera-side) hip marker, so it counts as observed whenever that marker is detected.
