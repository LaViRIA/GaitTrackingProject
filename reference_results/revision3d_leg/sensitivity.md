# One-at-a-time sensitivity of the analytical pipeline

Each row changes one parameter from the selected configuration (◀). MPJPE as in the paper (P95-trimmed), 80 training trials and 20 test trials.

| parameter | value | selected | MPJPE train (m) | MPJPE test (m) |
|---|---|---|---|---|
| cutoff_freq | 5 |  | 0.1256 | 0.1183 |
| cutoff_freq | 7 |  | 0.1246 | 0.1188 |
| cutoff_freq | 9 |  | 0.1242 | 0.1186 |
| cutoff_freq | 11 |  | 0.1242 | 0.1182 |
| cutoff_freq | 13 | ◀ | 0.1242 | 0.1182 |
| cutoff_freq | 15 |  | 0.1241 | 0.1183 |
| filter_order | 2 |  | 0.1243 | 0.1183 |
| filter_order | 4 |  | 0.1243 | 0.1182 |
| filter_order | 6 | ◀ | 0.1242 | 0.1182 |
| filter_order | 8 |  | 0.1242 | 0.1182 |
| pca_percentile | 0 |  | 0.1242 | 0.1182 |
| pca_percentile | 5 |  | 0.1242 | 0.1182 |
| pca_percentile | 20 | ◀ | 0.1242 | 0.1182 |
| pca_percentile | 40 |  | 0.1245 | 0.1182 |
| pca_percentile | 60 |  | 0.1253 | 0.1184 |
| madgwick_gain | 0.0050 |  | 0.1243 | 0.1180 |
| madgwick_gain | 0.0100 | ◀ | 0.1242 | 0.1182 |
| madgwick_gain | 0.0200 |  | 0.1252 | 0.1194 |
| madgwick_gain | 0.0330 |  | 0.1273 | 0.1219 |
| madgwick_gain | 0.0500 |  | 0.1321 | 0.1255 |
| madgwick_gain | 0.1000 |  | 0.1610 | 0.1476 |
| calibration_samples | 40 |  | 0.1243 | 0.1184 |
| calibration_samples | 60 |  | 0.1243 | 0.1182 |
| calibration_samples | 100 | ◀ | 0.1242 | 0.1182 |
| calibration_samples | 150 |  | 0.1243 | 0.1183 |
| pivot_height_threshold | 0.0000 |  | 0.1259 | 0.1193 |
| pivot_height_threshold | 0.0050 | ◀ | 0.1242 | 0.1182 |
| pivot_height_threshold | 0.0100 |  | 0.1244 | 0.1186 |
| pivot_height_threshold | 0.0200 |  | 0.1274 | 0.1228 |
| pivot_height_threshold | 0.0400 |  | 0.1387 | 0.1384 |
| swing_velocity_threshold | 0.1000 |  | 0.1242 | 0.1182 |
| swing_velocity_threshold | 0.3000 | ◀ | 0.1242 | 0.1182 |
| swing_velocity_threshold | 0.7000 |  | 0.1242 | 0.1182 |
| swing_velocity_threshold | 1.5000 |  | 0.1242 | 0.1182 |
| swing_velocity_threshold | off |  | 0.1242 | 0.1182 |

train_subjects: range over all variants 0.1241–0.1610 m (selected 0.1242 m).

test_subjects: range over all variants 0.1180–0.1476 m (selected 0.1182 m).
