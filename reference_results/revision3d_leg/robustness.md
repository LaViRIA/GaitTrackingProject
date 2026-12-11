# Robustness to sensor placement and deployment conditions (global MPJPE, m, P95-trimmed)

| Condition | Analytical | TCN Lite (s2) | Transformer (s2) | TCN Lite (rel.) |
|---|---|---|---|---|
| baseline | 0.1182 | 0.0872 | 0.1084 | 0.0978 |
| all sensors 5° about X (long axis, strap twist) | 0.1176 | 0.0865 | 0.1082 | 0.0987 |
| all sensors 10° about X (long axis, strap twist) | 0.1177 | 0.0858 | 0.1092 | 0.1026 |
| all sensors 20° about X (long axis, strap twist) | 0.1207 | 0.0913 | 0.1155 | 0.1242 |
| all sensors 5° about Y (medio-lateral) | 0.1182 | 0.0903 | 0.1067 | 0.1026 |
| all sensors 10° about Y (medio-lateral) | 0.1182 | 0.0950 | 0.1087 | 0.1110 |
| all sensors 20° about Y (medio-lateral) | 0.1183 | 0.1078 | 0.1269 | 0.1396 |
| all sensors 5° about Z (antero-posterior) | 0.1176 | 0.0872 | 0.1058 | 0.1003 |
| all sensors 10° about Z (antero-posterior) | 0.1175 | 0.0873 | 0.1038 | 0.1064 |
| all sensors 20° about Z (antero-posterior) | 0.1193 | 0.0977 | 0.1026 | 0.1361 |
| each sensor 5° about a random axis (5 draws, mean ± SD) | 0.1185 ± 0.0009 | 0.0879 ± 0.0013 | 0.1092 ± 0.0009 | 0.0984 ± 0.0029 |
| each sensor 10° about a random axis (5 draws, mean ± SD) | 0.1187 ± 0.0013 | 0.0881 ± 0.0038 | 0.1094 ± 0.0037 | 0.1049 ± 0.0068 |
| each sensor 20° about a random axis (5 draws, mean ± SD) | 0.1252 ± 0.0041 | 0.1018 ± 0.0059 | 0.1243 ± 0.0179 | 0.1339 ± 0.0113 |
| causal input filter | 0.1208 | 0.0922 | 0.1207 | 0.1165 |
| anthropometric segment lengths | 0.1418 | 0.1070 | 0.1132 | 0.1005 |
| causal filter + anthropometric lengths | 0.1347 | 0.1062 | 0.1239 | 0.1143 |

Networks are evaluated without retraining. 'causal' replaces the zero-phase input filter by a forward-only Butterworth filter of the same order and cutoff (13 Hz analytical, 7 Hz networks); the networks remain non-causal within their 0.25 s window. 'anthropometric' replaces the femur and tibia lengths computed from the optical markers by the tape measurements stored in each trial header.
