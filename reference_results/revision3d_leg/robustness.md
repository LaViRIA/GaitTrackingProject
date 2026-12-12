# Robustness to sensor placement and deployment conditions (global MPJPE, m, P95-trimmed)

| Condition | Analytical | TCN Lite | Transformer |
|---|---|---|---|
| baseline | 0.1182 | 0.0978 | 0.0852 |
| all sensors 5° about X (long axis, strap twist) | 0.1176 | 0.0987 | 0.0854 |
| all sensors 10° about X (long axis, strap twist) | 0.1177 | 0.1026 | 0.0876 |
| all sensors 20° about X (long axis, strap twist) | 0.1207 | 0.1242 | 0.1056 |
| all sensors 5° about Y (medio-lateral) | 0.1182 | 0.1026 | 0.0864 |
| all sensors 10° about Y (medio-lateral) | 0.1182 | 0.1109 | 0.0889 |
| all sensors 20° about Y (medio-lateral) | 0.1183 | 0.1396 | 0.1008 |
| all sensors 5° about Z (antero-posterior) | 0.1176 | 0.1003 | 0.0864 |
| all sensors 10° about Z (antero-posterior) | 0.1175 | 0.1064 | 0.0888 |
| all sensors 20° about Z (antero-posterior) | 0.1193 | 0.1362 | 0.1059 |
| each sensor 5° about a random axis (5 draws, mean ± SD) | 0.1185 ± 0.0009 | 0.0984 ± 0.0029 | 0.0863 ± 0.0007 |
| each sensor 10° about a random axis (5 draws, mean ± SD) | 0.1187 ± 0.0013 | 0.1049 ± 0.0068 | 0.0915 ± 0.0039 |
| each sensor 20° about a random axis (5 draws, mean ± SD) | 0.1252 ± 0.0041 | 0.1339 ± 0.0113 | 0.1131 ± 0.0071 |
| causal input filter | 0.1208 | 0.1165 | 0.0961 |
| anthropometric segment lengths | 0.1418 | 0.1005 | 0.0945 |
| causal filter + anthropometric lengths | 0.1347 | 0.1143 | 0.1016 |

Networks are evaluated without retraining. 'causal' replaces the zero-phase input filter by a forward-only Butterworth filter of the same order and cutoff (13 Hz analytical, 7 Hz networks); the networks remain non-causal within their 0.25 s window. 'anthropometric' replaces the femur and tibia lengths computed from the optical markers by the tape measurements stored in each trial header.
