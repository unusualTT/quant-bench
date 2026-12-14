# quant-bench

A reproducible harness for asking: **what does weight quantization cost in quality, and what does it buy in memory and speed?**

- A small NumPy transformer decoder (RoPE or learned positions, KV cache) that can run at **fp32, fp16, int8, fp8 (E4M3) or int4** (group-wise, packed)
- A **quality** comparison against fp32 (logit MSE, KL divergence, top-1 agreement, perplexity) and **CPU latency** measurements (prefill, decode p50/p95, tokens/s)
- An analytic **roofline model** for real model shapes (7B, 70B with GQA) on stated hardware profiles, giving decode step time, arithmetic intensity, whether each step is memory- or compute-bound, and the batch size where that flips
- Every result is saved as JSON plus CSV, along with the environment it ran in (CPU, NumPy, BLAS, git commit), and has a schema check

## Usage

```bash
pip install -e .[dev]
qbench run configs/small.yaml --out results
qbench report results/latest.json --out reports
qbench roofline --model configs/models/7b-like.yaml --hw configs/hw/datacenter-gpu.yaml --plot roof.png
qbench probe-hw            # measures this machine's bandwidth/FLOPs -> configs/hw/local-cpu.yaml
pytest                     # 23 tests
```

## Results: `configs/small.yaml`, measured on a 4-vCPU Xeon

The full report is in [reports/report.md](reports/report.md).

| Scheme | Weights (MB) | KL vs fp32 | Top-1 agreement | Perplexity |
|---|---:|---:|---:|---:|
| fp32 | 13.6 | 0 | 1.000 | 8.858 |
| fp16 | 7.35 | 1.1e-7 | 1.000 | 8.858 |
| int8 | 4.22 | 1.4e-4 | 0.991 | 8.863 |
| fp8 | 4.24 | 1.8e-3 | 0.968 | 8.866 |
| int4 (g32) | 2.83 | 0.024 | 0.898 | 9.100 |

On CPU, the NumPy decode is **not** faster when quantized: fp32 runs at 3.97 ms per step and int4 at 7.16 ms (batch 1, prompt 64), because the weights are dequantized in Python. That result is expected, and the harness reports it rather than hiding it.

The speed case comes from the roofline model. It is **modelled, not measured**, and uses an illustrative 3 TB/s / 1000 TFLOP/s profile. For a 7B-shaped model at batch 1 and 2K context, every scheme is memory-bound:

| Scheme | Weights (GB) | Step (ms) | Tokens/s |
|---|---:|---:|---:|
| fp16 | 13.2 | 4.76 | 210 |
| int8 | 6.7 | 2.60 | 384 |
| int4 | 3.6 | 1.56 | 642 |

The hardware profiles in `configs/hw/*-gpu.yaml` are illustrative spec-class numbers, not specific products. `local-cpu.yaml` was measured with `qbench probe-hw`.

## License

MIT
