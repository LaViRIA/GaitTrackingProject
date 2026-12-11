# Test-subject features compared with the 20 training subjects

Per-subject means of trial features, z-scored against the training trials. Tilt: angle (°) between the rest gravity vector and the sensor +X axis (nominally up); gyro RMS in rad/s; speed in m/s from the hip marker.

| subject | max |z| | most atypical features (z vs training) |
|---|---|---|
| 14 | 1.5876 | gyro_rms_RF -1.6 (0.74), gyro_rms_LF -1.4 (0.79), tilt_LT +1.3 (10.75), acc_sd_RF -1.3 (2.05), gyro_rms_RT -1.2 (1.40) |
| 15 | 2.5108 | gyro_rms_LF +2.5 (1.26), gyro_rms_RF +2.3 (1.22), gyro_rms_RT +2.3 (1.84), gyro_rms_LT +2.2 (1.85), acc_sd_LF +2.1 (3.21) |
| 18 | 2.5237 | acc_sd_RT +2.5 (3.16), femur -2.0 (0.40), height -1.9 (1.50), tibia -1.8 (0.31), tilt_LT +1.4 (10.99) |
| 21 | 2.5167 | femur +2.5 (0.55), tibia +2.0 (0.49), height +1.8 (1.86), acc_sd_LT +1.6 (3.15), tilt_LF -1.6 (5.33) |
| 24 | 1.4181 | acc_sd_LF -1.4 (2.03), speed -1.2 (0.25), tilt_LF -1.0 (8.64), gyro_rms_LF -0.9 (0.84), gyro_rms_LT -0.8 (1.46) |

Training range: tilt_RF 2.21–21.30; tilt_RT 1.13–15.40; tilt_LF 2.02–27.17; tilt_LT 0.81–15.04; speed 0.19–0.43; femur 0.39–0.53; tibia 0.32–0.54; height 1.53–1.87

Subject 21 trials: mcd-0.csv: speed 0.27, tilts RF 11° RT 9° LF 5° LT 8°; mcd-1.csv: speed 0.25, tilts RF 9° RT 8° LF 5° LT 8°; mcd-2.csv: speed 0.30, tilts RF 7° RT 7° LF 5° LT 6°; mcd-3.csv: speed 0.29, tilts RF 10° RT 10° LF 6° LT 8°
