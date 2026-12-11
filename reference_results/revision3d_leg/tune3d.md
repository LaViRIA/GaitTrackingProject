# Analytical pipeline re-tuned on the 3D reference (80 training trials)

Selected: `{'cutoff_freq': 13, 'filter_order': 6, 'pca_percentile': 20, 'madgwick_gain': 0.01, 'slerp_clip_min': 0.5, 'calibration_samples': 100, 'fusion_filter': 'madgwick', 'pivot_height_threshold': 0.005, 'swing_velocity_threshold': 0.3, 'hip_sep_mode': 'k_scaled'}` after 3 round(s). Training MPJPE 0.1242 m (first-submission configuration with tape hip width: 0.1331 m).

| parameter | value | MPJPE | RelMPJPE | selected |
|---|---|---|---|---|
| cutoff_freq | 7 | 0.1246 | 0.0605 | False |
| cutoff_freq | 9 | 0.1242 | 0.0605 | False |
| cutoff_freq | 11 | 0.1242 | 0.0605 | False |
| cutoff_freq | 13 | 0.1242 | 0.0604 | True |
| filter_order | 5 | 0.1242 | 0.0604 | False |
| filter_order | 6 | 0.1242 | 0.0604 | True |
| filter_order | 7 | 0.1242 | 0.0604 | False |
| pca_percentile | 5 | 0.1242 | 0.0604 | False |
| pca_percentile | 10 | 0.1242 | 0.0604 | False |
| pca_percentile | 20 | 0.1242 | 0.0604 | True |
| pca_percentile | 30 | 0.1242 | 0.0604 | False |
| madgwick_gain | 0.0100 | 0.1242 | 0.0604 | True |
| madgwick_gain | 0.0200 | 0.1252 | 0.0619 | False |
| madgwick_gain | 0.0330 | 0.1273 | 0.0635 | False |
| slerp_clip_min | 0.3000 | 0.1247 | 0.0605 | False |
| slerp_clip_min | 0.5000 | 0.1242 | 0.0604 | True |
| calibration_samples | 60 | 0.1243 | 0.0604 | False |
| calibration_samples | 70 | 0.1244 | 0.0604 | False |
| calibration_samples | 80 | 0.1244 | 0.0604 | False |
| calibration_samples | 100 | 0.1242 | 0.0604 | True |
| fusion_filter | madgwick | 0.1242 | 0.0604 | True |
| fusion_filter | ekf | 0.1350 | 0.0610 | False |
| pivot_height_threshold | 0.0050 | 0.1242 | 0.0604 | True |
| pivot_height_threshold | 0.0100 | 0.1244 | 0.0604 | False |
| pivot_height_threshold | 0.0150 | 0.1255 | 0.0604 | False |
| swing_velocity_threshold | 0.3000 | 0.1242 | 0.0604 | True |
| swing_velocity_threshold | 0.5000 | 0.1242 | 0.0604 | False |
| swing_velocity_threshold | 0.7000 | 0.1242 | 0.0604 | False |
| hip_sep_mode | tape | 0.1342 | 0.0853 | False |
| hip_sep_mode | k_scaled | 0.1242 | 0.0604 | True |
