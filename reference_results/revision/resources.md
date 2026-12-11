# Memory and processor load (one CPU thread, batch 1)

CPU: 	: 13th Gen Intel(R) Core(TM) i7-13620H

| Model | parameters | weights (kB, fp32) | process RSS increase (MB) | median latency (ms) | P99 (ms) | duty cycle at 100 Hz, one core |
|---|---|---|---|---|---|---|
| TCN Lite | 14,549 | 57 | 11.2 | 0.310 | 0.335 | 3.1 % |
| Transformer | 27,455 | 107 | 10.2 | 0.964 | 1.027 | 9.6 % |

Analytical pipeline (offline implementation, includes file parsing and filtering): 0.376 ms CPU time per frame (3.8 % of one core at 100 Hz).

Process RSS with Python, NumPy and PyTorch loaded: 645 MB; peak RSS of this script: 670 MB. The models themselves need < 0.5 MB; the footprint is dominated by the PyTorch runtime, which an embedded export (e.g. ONNX Runtime or TFLite Micro) would avoid.

Duty cycle = median latency / 10 ms sample period, i.e. the fraction of one core used when a new window is evaluated at every sample (the paper's inference uses a stride of 12 samples, which lowers it a further 12-fold).
