# Optical reference uncertainty and dataset statistics (all 120 trials)

## Dataset

- Trials: 120 from 30 subjects; directions: 60 R / 60 L.
- Trial duration (IMU): 8.32 ± 0.82 (range 6.99–10.89) s; total 16.6 min; IMU samples per trial 827 ± 83 (range 691–1090); total 99278 samples.
- IMU–camera overlap per trial: 8.23 ± 0.80 (range 6.81–10.58) s.
- IMU sampling rate: 99.3 ± 0.7 (range 97.5–100.0) Hz; timestamp jitter SD 0.25 ± 0.34 (range 0.00–2.33) ms; intervals > 15 ms per trial: 0.0 ± 0.2 (range 0.0–2.0); longest gap 74 ms.
- Camera (ArUco) frame rate: 30.3 ± 0.0 (range 30.3–30.3) fps; frames per trial 285 ± 26 (range 229–352).
- Participants: height 1.68 ± 0.10 (range 1.50–1.87) m; age 24.6 ± 4.0 (range 20.0–33.0) years; anthropometric femur 0.465 ± 0.036 (range 0.390–0.550) m, tibia 0.394 ± 0.047 (range 0.310–0.540) m, hip width 0.306 ± 0.037 (range 0.240–0.390) m.

## Marker detection

| marker | detection rate | longest gap per trial (ms) |
|---|---|---|
| hip | 99.2 % (min 64.3 %) | median 0, max 2343 |
| R_knee | 64.4 % (min 19.7 %) | median 1006, max 3927 |
| L_knee | 63.9 % (min 12.1 %) | median 1254, max 4653 |
| R_ankle | 77.6 % (min 30.1 %) | median 214, max 3696 |
| L_ankle | 77.7 % (min 28.5 %) | median 66, max 3531 |

Frames with all five markers detected: 25.258 ± 5.851 (range 5.246–60.667) %. Missing detections are linearly interpolated onto the IMU timestamps within the time span covered by all markers (evaluate_full_neural_vs_analytical.get_ground_truth_global_trajectory).

## Uncertainty proxies of the optical reference

- Within-trial SD of the 3D femur length (camera-side hip–knee): 0.8 ± 0.4 (range 0.3–3.2) cm (mean length 0.464 ± 0.035 (range 0.376–0.568) m).
- Within-trial SD of the 3D tibia length: near leg 0.9 ± 0.3 (range 0.3–2.3) cm; far leg 1.5 ± 0.7 (range 0.6–4.0) cm.
- Same, sagittal (X–Z) lengths only, as used by the evaluation: femur 0.6 ± 0.2 (range 0.3–1.8) cm; tibia near 0.8 ± 0.3 (range 0.3–1.8) cm; tibia far 1.2 ± 0.4 (range 0.4–2.6) cm.
- High-frequency noise (residual above 6 Hz) per axis: X 0.26 ± 0.14 (range 0.10–0.93) cm, Y (depth) 0.67 ± 0.30 (range 0.24–1.96) cm, Z 0.13 ± 0.05 (range 0.05–0.34) cm.
- Total SD of the depth (Y) coordinate of a marker within a trial: 3.8 ± 1.2 (range 2.0–7.5) cm (the evaluation replaces Y by fixed lateral planes).

A rigid segment has constant length, so the length SD bounds the combined error of two markers plus skin motion. Under independent errors the per-marker sagittal uncertainty is about SD/√2.

## IMU–camera synchronisation check

Lag that maximises the correlation between the optical knee angle and the IMU-only analytical knee angle (near leg, ±300 ms search): 5.2 ± 43.7 (range -300.0–170.0) ms; median 10 ms; |lag| ≤ 30 ms in 82 % of trials; peak correlation 0.91 ± 0.06 (range 0.67–1.00).
