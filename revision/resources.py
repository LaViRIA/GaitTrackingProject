# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Memory footprint and processor duty cycle for real-time operation.
Streams one 25-sample window per new 100 Hz sample on one CPU thread.
Usage: .venv/bin/python -m revision.resources
"""
import platform, resource, time
import numpy as np
import torch
from revision.common import OUT, CKPTS, load_tcn, load_trans, run_analytical, test_files

def rss_mb():
    with open("/proc/self/status") as f:
        for l in f:
            if l.startswith("VmRSS"):
                return int(l.split()[1]) / 1024

def main():
    torch.set_num_threads(1)
    import revision.common as C
    C.DEVICE = torch.device("cpu")
    try:
        cpu_name = open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": \t")
    except (OSError, IndexError):
        cpu_name = platform.processor() or platform.machine()
    out = {"cpu": cpu_name}
    base = rss_mb()
    md = ["# Memory and processor load (one CPU thread, batch 1)\n", f"CPU: {out['cpu']}\n",
          "| Model | parameters | weights (kB, fp32) | process RSS increase (MB) | median latency (ms) | P99 (ms) | duty cycle at 100 Hz, one core |", "|---|---|---|---|---|---|---|"]
    for name, loader, key in (("TCN Lite", load_tcn, "tcn"), ("Transformer", load_trans, "trans")):
        r0 = rss_mb()
        model, ns, ws = loader(CKPTS["released"][key])
        model = model.cpu().eval()
        npar = sum(p.numel() for p in model.parameters())
        x = torch.randn(1, ws, 28)
        lat = []
        with torch.inference_mode():
            for i in range(2200):
                t0 = time.perf_counter(); model(x); t1 = time.perf_counter()
                if i >= 200: lat.append((t1 - t0) * 1e3)
        lat = np.array(lat)
        r1 = rss_mb()
        md.append(f"| {name} | {npar:,} | {npar*4/1024:.0f} | {r1-r0:.1f} | {np.median(lat):.3f} | {np.percentile(lat,99):.3f} | {np.median(lat)/10*100:.1f} % |")
        out[name] = dict(params=npar, lat_med=float(np.median(lat)), lat_p99=float(np.percentile(lat, 99)), rss_inc=r1 - r0)
    # analytical: wall time per frame for one trial, single process
    s, m, a = test_files()[0]
    t0 = time.process_time(); rec = run_analytical((m, a)); t1 = time.process_time()
    n = len(rec["hip_r"])
    md.append(f"\nAnalytical pipeline (offline implementation, includes file parsing and filtering): {(t1-t0)/n*1e3:.3f} ms CPU time per frame ({(t1-t0)/n*1e3/10*100:.1f} % of one core at 100 Hz).")
    md.append(f"\nProcess RSS with Python, NumPy and PyTorch loaded: {base:.0f} MB; peak RSS of this script: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB. The models themselves need < 0.5 MB; the footprint is dominated by the PyTorch runtime, which an embedded export (e.g. ONNX Runtime or TFLite Micro) would avoid.")
    md.append("\nDuty cycle = median latency / 10 ms sample period, i.e. the fraction of one core used when a new window is evaluated at every sample (the paper's inference uses a stride of 12 samples, which lowers it a further 12-fold).")
    (OUT / "resources.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

if __name__ == "__main__":
    main()
