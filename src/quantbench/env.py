"""Environment metadata capture and a STREAM-like local CPU microbenchmark."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def blas_info() -> str:
    try:
        cfg = np.show_config(mode="dicts")
        blas = cfg["Build Dependencies"]["blas"]
        return f"{blas.get('name', '?')} {blas.get('version', '')}".strip()
    except Exception:  # older numpy or unexpected layout
        return "unknown"


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                               text=True, timeout=5).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def environment_metadata() -> dict:
    threads = {k: os.environ[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                          "MKL_NUM_THREADS") if k in os.environ}
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "blas": blas_info(),
        "thread_env": threads,
        "git_commit": git_commit(),
    }


def _best(fn, repeats: int) -> float:
    fn()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def measure_bandwidth(n: int = 1 << 24, repeats: int = 5) -> dict:
    """STREAM-style copy and triad in NumPy; returns GB/s (best of ``repeats``).

    Bytes are counted for what NumPy actually touches: copy reads b and writes
    a (16 B/elem); the two-pass triad ``a = b*s; a += c`` moves 40 B/elem.
    """
    a = np.zeros(n)
    b = np.full(n, 1.5)
    c = np.full(n, 2.5)

    def triad():
        np.multiply(b, 3.0, out=a)
        np.add(a, c, out=a)

    copy_gbs = 16 * n / _best(lambda: np.copyto(a, b), repeats) / 1e9
    triad_gbs = 40 * n / _best(triad, repeats) / 1e9
    return {"copy_gbs": copy_gbs, "triad_gbs": triad_gbs, "array_mb": 8 * n / 1e6}


def measure_matmul_tflops(n: int = 2048, repeats: int = 3) -> float:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, n), dtype=np.float32)
    y = rng.standard_normal((n, n), dtype=np.float32)
    return 2 * n**3 / _best(lambda: x @ y, repeats) / 1e12


def probe_local_cpu() -> dict:
    bw = measure_bandwidth()
    tf = measure_matmul_tflops()
    return {
        "name": "local-cpu",
        "source": "measured",
        "mem_bandwidth_gbs": round(max(bw["copy_gbs"], bw["triad_gbs"]), 2),
        "peak_tflops": round(tf, 4),
        "notes": (
            f"Measured {environment_metadata()['timestamp_utc']} on {cpu_model()} "
            f"({os.cpu_count()} vCPU). Bandwidth: single-threaded NumPy copy/triad "
            f"(copy {bw['copy_gbs']:.1f} GB/s, triad {bw['triad_gbs']:.1f} GB/s, "
            f"{bw['array_mb']:.0f} MB arrays). Compute: FP32 2048^3 matmul via "
            f"{blas_info()}. Achieved, not theoretical peak."
        ),
    }
