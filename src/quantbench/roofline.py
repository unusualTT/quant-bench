"""Analytic roofline / memory-bandwidth model for autoregressive decoding.

For one decode step with batch ``B`` at context length ``S``::

    bytes = W_lin * bpw / 8 + W_head * a          (weights, read once per step)
          + B * 2 * L * S * d_kv * c              (KV cache read)
    flops = 2 * B * (W_lin + W_head)              (matmuls)
          + 4 * B * L * S * d                     (QK^T and AV)
    t     = max(bytes / BW, flops / P)
    tok/s = B / t

``bpw`` is the scheme's effective bits per weight (including group scales),
``a`` the bytes of unquantized parameters/activations, ``c`` the bytes per KV
element. Weight-only schemes still compute in the activation dtype, so the
compute roof ``P`` does not change with the scheme; only bytes moved do.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from .quant import SCHEMES


def _from_dict(cls, d: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class ArchConfig:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    d_ff: int
    vocab_size: int
    n_kv_heads: int | None = None
    gated_mlp: bool = True

    @property
    def kv_dim(self) -> int:
        return (self.n_kv_heads or self.n_heads) * (self.d_model // self.n_heads)

    @property
    def linear_params(self) -> int:
        d = self.d_model
        attn = 2 * d * d + 2 * d * self.kv_dim
        mlp = (3 if self.gated_mlp else 2) * d * self.d_ff
        return self.n_layers * (attn + mlp)

    @property
    def head_params(self) -> int:
        return self.vocab_size * self.d_model


@dataclass
class HardwareProfile:
    name: str
    mem_bandwidth_gbs: float
    peak_tflops: float
    source: str = "illustrative"  # "illustrative" spec-sheet-style or "measured"
    mem_capacity_gb: float | None = None
    notes: str = ""

    @property
    def ridge_point(self) -> float:
        """FLOPs/byte at which the compute and memory roofs meet."""
        return self.peak_tflops * 1e12 / (self.mem_bandwidth_gbs * 1e9)


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_arch(path: str | Path) -> ArchConfig:
    return _from_dict(ArchConfig, load_yaml(path))


def load_hardware(path: str | Path) -> HardwareProfile:
    return _from_dict(HardwareProfile, load_yaml(path))


def decode_step(
    arch: ArchConfig,
    hw: HardwareProfile,
    scheme: str,
    batch: int,
    seq_len: int,
    group_size: int = 128,
    act_bytes: float = 2.0,
    kv_bytes: float = 2.0,
) -> dict:
    bpw = SCHEMES[scheme].bits_per_weight(group_size)
    weight_bytes = arch.linear_params * bpw / 8 + arch.head_params * act_bytes
    kv_read = batch * 2 * arch.n_layers * seq_len * arch.kv_dim * kv_bytes
    nbytes = weight_bytes + kv_read
    flops = 2 * batch * (arch.linear_params + arch.head_params)
    flops += 4 * batch * arch.n_layers * seq_len * arch.d_model
    t_mem = nbytes / (hw.mem_bandwidth_gbs * 1e9)
    t_comp = flops / (hw.peak_tflops * 1e12)
    t = max(t_mem, t_comp)
    fits = hw.mem_capacity_gb is None or nbytes <= hw.mem_capacity_gb * 1e9
    return {
        "scheme": scheme,
        "batch": batch,
        "seq_len": seq_len,
        "weight_gb": weight_bytes / 1e9,
        "kv_gb": kv_read / 1e9,
        "flops": flops,
        "intensity": flops / nbytes,
        "step_ms": t * 1e3,
        "tokens_per_s": batch / t,
        "bound": "memory" if t_mem >= t_comp else "compute",
        "fits_in_memory": fits,
    }


def crossover_batch(
    arch: ArchConfig,
    hw: HardwareProfile,
    scheme: str,
    seq_len: int,
    group_size: int = 128,
    act_bytes: float = 2.0,
    kv_bytes: float = 2.0,
) -> float | None:
    """Smallest (real-valued) batch where decode becomes compute bound.

    Solves ``B*F/P = (W + B*K)/BW``. Returns None when per-sequence KV traffic
    alone keeps the step memory bound at every batch size.
    """
    bpw = SCHEMES[scheme].bits_per_weight(group_size)
    w = arch.linear_params * bpw / 8 + arch.head_params * act_bytes
    k = 2 * arch.n_layers * seq_len * arch.kv_dim * kv_bytes
    f = 2 * (arch.linear_params + arch.head_params) + 4 * arch.n_layers * seq_len * arch.d_model
    bw, peak = hw.mem_bandwidth_gbs * 1e9, hw.peak_tflops * 1e12
    denom = f / peak - k / bw
    return None if denom <= 0 else (w / bw) / denom


def plot_roofline(arch, hw, schemes, seq_len, batches, path, group_size=128) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from .report import PALETTE, style_axes

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=110)
    xs = np.logspace(-1, 4, 200)
    roof = np.minimum(hw.peak_tflops, hw.mem_bandwidth_gbs * 1e9 * xs / 1e12)
    ax1.plot(xs, roof, color="#191919", lw=2)
    ax1.axvline(hw.ridge_point, color="#999999", lw=1, ls=":")
    ax1.text(hw.ridge_point * 1.1, hw.peak_tflops * 0.02, f"ridge {hw.ridge_point:.0f}",
             color="#666666", fontsize=8)
    for i, s in enumerate(schemes):
        pts = [decode_step(arch, hw, s, b, seq_len, group_size) for b in batches]
        ai = [p["intensity"] for p in pts]
        perf = [p["flops"] / (p["step_ms"] / 1e3) / 1e12 for p in pts]
        ax1.plot(ai, perf, "o-", color=PALETTE[i], lw=2, ms=6, label=s,
                 markeredgecolor="white", markeredgewidth=1.5)
        ax2.plot(batches, [p["tokens_per_s"] for p in pts], "o-", color=PALETTE[i], lw=2, ms=6,
                 label=s, markeredgecolor="white", markeredgewidth=1.5)
    ax1.set(xscale="log", yscale="log", xlabel="Arithmetic intensity (FLOPs/byte)",
            ylabel="Attainable TFLOP/s", title="Decode on the roofline")
    ax2.set(xscale="log", yscale="log", xlabel="Batch size", ylabel="Predicted tokens/s",
            title=f"Decode throughput (S={seq_len})")
    for ax in (ax1, ax2):
        style_axes(ax)
    ax2.legend(frameon=False, fontsize=8)
    fig.suptitle(f"{arch.name} on {hw.name} ({hw.source}; modelled, not measured)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
