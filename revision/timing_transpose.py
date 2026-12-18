# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""Inference time of TCN Lite and the TransPose-style network (Sec. IV-B of the paper).

One CPU thread, batch size 1, one 25-sample window of the 28 network inputs, forward pass only
(no normalisation or data transfer), 200 warm-up calls and the median of 3000 timed calls. The
TransPose-style network is the selected quarter-width variant (S1 64, S2 16, B1 16, B2 64); its
time does not depend on the weights, so it is built untrained.
The paper reports 0.33 ms (TCN Lite) and 1.23 ms (TransPose-style), a ratio of 3.8, on an Intel
Core i7-13620H. Compare the ratio, not the absolute times, on other hardware.

Usage: GAIT_GT_MODE=3d .venv/bin/python -m revision.timing_transpose
Needs the released TCN Lite run under runs/3d/ (reproducibility/restore_3d_runs.sh).
"""
import platform
import time

import torch

import revision.common as C

WARMUP, CALLS = 200, 3000
TPS_ARCH = {"h_s1": 64, "h_s2": 16, "h_b1": 16, "h_b2": 64}


def median_ms(model, x):
    with torch.inference_mode():
        for _ in range(WARMUP):
            model(x)
        ts = []
        for _ in range(CALLS):
            t = time.perf_counter()
            model(x)
            ts.append(time.perf_counter() - t)
    ts.sort()
    return 1000 * ts[len(ts) // 2]


def main():
    torch.set_num_threads(1)
    tcn = C.LOADERS["tcn"](str(C.run_dir("tcn", C.released_seed("tcn")) / C.NET_CKPT["tcn"]))[0].cpu().eval()
    # imported only now: models.nn_transpose replaces the TCN Lite class of models.nn_tcn_lite on import
    import models.nn_transpose as TP
    tps = TP.TransPoseLeg(input_dim=28, **TPS_ARCH).eval()
    x = torch.randn(1, 25, 28)
    res = {}
    for name, m in (("TCN Lite", tcn), ("TransPose-style (quarter widths)", tps)):
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        res[name] = median_ms(m, x)
        print(f"{name:34s} {n:8,d} parameters  median {res[name]:.3f} ms per window")
    a, b = res.values()
    print(f"ratio {b / a:.1f}  (CPU: {platform.processor() or platform.machine()}, torch {torch.__version__})")


if __name__ == "__main__":
    main()
