"""Weight-only quantization schemes.

Every scheme turns an FP32 weight matrix of shape ``(in_features, out_features)``
into a compact stored representation and can reconstruct ("dequantize") an FP32
matrix on the fly. Activations and accumulation stay in FP32, so these are
weight-only schemes in the spirit of W8A16 / W4A16 kernels.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------- FP8


def _e4m3_table() -> np.ndarray:
    """All finite non-negative E4M3 (OCP "FN" variant) values, sorted.

    Layout: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits. Exponent 0
    encodes subnormals; the all-ones pattern ``S.1111.111`` is NaN, so the
    largest finite magnitude is 448.
    """
    vals = []
    for code in range(0x7F):  # 0x7F is NaN
        exp, mant = code >> 3, code & 0x7
        if exp == 0:
            vals.append(mant / 8 * 2.0**-6)
        else:
            vals.append((1 + mant / 8) * 2.0 ** (exp - 7))
    return np.asarray(vals, dtype=np.float32)


E4M3_VALUES = _e4m3_table()  # index == code for codes 0..126
E4M3_MAX = float(E4M3_VALUES[-1])  # 448.0


def fp8_e4m3_encode(x: np.ndarray) -> np.ndarray:
    """Round to nearest E4M3 value (saturating) and return uint8 codes."""
    mag = np.minimum(np.abs(x).astype(np.float32), E4M3_MAX)
    hi = np.clip(np.searchsorted(E4M3_VALUES, mag), 1, len(E4M3_VALUES) - 1)
    lo = hi - 1
    pick_hi = (E4M3_VALUES[hi] - mag) < (mag - E4M3_VALUES[lo])
    code = np.where(pick_hi, hi, lo).astype(np.uint8)
    return code | (np.signbit(x).astype(np.uint8) << 7)


def fp8_e4m3_decode(code: np.ndarray) -> np.ndarray:
    mag = E4M3_VALUES[code & 0x7F]
    return np.where(code & 0x80, -mag, mag).astype(np.float32)


# ----------------------------------------------------------------- INT4 packing


def pack_int4(q: np.ndarray) -> np.ndarray:
    """Pack signed 4-bit ints in [-8, 7] two-per-byte along axis 0."""
    if q.shape[0] % 2:
        raise ValueError("int4 packing needs an even number of rows")
    u = (q.astype(np.int16) + 8).astype(np.uint8)
    return (u[0::2] | (u[1::2] << 4)).astype(np.uint8)


def unpack_int4(packed: np.ndarray) -> np.ndarray:
    out = np.empty((packed.shape[0] * 2,) + packed.shape[1:], dtype=np.int8)
    out[0::2] = (packed & 0x0F).astype(np.int8) - 8
    out[1::2] = (packed >> 4).astype(np.int8) - 8
    return out


# --------------------------------------------------------------------- tensors


@dataclass
class QTensor:
    """A quantized weight matrix: stored arrays plus a dequantize function."""

    scheme: str
    shape: tuple[int, int]
    data: dict[str, np.ndarray] = field(default_factory=dict)
    _dequant: Callable[[dict[str, np.ndarray]], np.ndarray] | None = None

    @property
    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in self.data.values()))

    def dequantize(self) -> np.ndarray:
        return self._dequant(self.data)


def _q_fp32(w: np.ndarray, **_) -> QTensor:
    return QTensor("fp32", w.shape, {"w": w.astype(np.float32)}, lambda d: d["w"])


def _q_fp16(w: np.ndarray, **_) -> QTensor:
    return QTensor(
        "fp16", w.shape, {"w": w.astype(np.float16)}, lambda d: d["w"].astype(np.float32)
    )


def _q_int8(w: np.ndarray, **_) -> QTensor:
    """Symmetric per-output-channel INT8 with FP16 scales."""
    amax = np.abs(w).max(axis=0, keepdims=True)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float16)
    q = np.clip(np.rint(w / scale.astype(np.float32)), -127, 127).astype(np.int8)
    return QTensor(
        "int8",
        w.shape,
        {"q": q, "scale": scale},
        lambda d: d["q"].astype(np.float32) * d["scale"].astype(np.float32),
    )


def _q_int4(w: np.ndarray, group_size: int = 64, **_) -> QTensor:
    """Symmetric group-wise INT4 along the input dim, packed two per byte."""
    k, n = w.shape
    if k % group_size or group_size % 2:
        raise ValueError(f"in_features={k} not divisible by group_size={group_size}")
    g = w.reshape(k // group_size, group_size, n)
    amax = np.abs(g).max(axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float16)
    q = np.clip(np.rint(g / scale.astype(np.float32)), -8, 7).astype(np.int8)

    def deq(d: dict[str, np.ndarray]) -> np.ndarray:
        qq = unpack_int4(d["q"]).reshape(-1, group_size, n).astype(np.float32)
        return (qq * d["scale"].astype(np.float32)).reshape(k, n)

    return QTensor("int4", w.shape, {"q": pack_int4(q.reshape(k, n)), "scale": scale}, deq)


def _q_fp8(w: np.ndarray, **_) -> QTensor:
    """E4M3 with a per-output-channel FP32 scale mapping amax to 448."""
    amax = np.abs(w).max(axis=0, keepdims=True)
    scale = np.where(amax > 0, amax / E4M3_MAX, 1.0).astype(np.float32)
    codes = fp8_e4m3_encode(w / scale)
    return QTensor(
        "fp8", w.shape, {"q": codes, "scale": scale}, lambda d: fp8_e4m3_decode(d["q"]) * d["scale"]
    )


@dataclass(frozen=True)
class Scheme:
    name: str
    description: str
    quantize: Callable[..., QTensor]
    bits_per_weight: Callable[[int], float]  # group_size -> effective bits (incl. scales)


SCHEMES: dict[str, Scheme] = {
    "fp32": Scheme("fp32", "FP32 baseline", _q_fp32, lambda g: 32.0),
    "fp16": Scheme("fp16", "FP16 storage", _q_fp16, lambda g: 16.0),
    "int8": Scheme("int8", "INT8 per-channel symmetric", _q_int8, lambda g: 8.0),
    "int4": Scheme("int4", "INT4 group-wise symmetric", _q_int4, lambda g: 4.0 + 16.0 / g),
    "fp8": Scheme("fp8", "FP8 E4M3 per-channel scale", _q_fp8, lambda g: 8.0),
}


def quantize(w: np.ndarray, scheme: str, group_size: int = 64) -> QTensor:
    if scheme not in SCHEMES:
        raise KeyError(f"unknown scheme {scheme!r}; known: {sorted(SCHEMES)}")
    return SCHEMES[scheme].quantize(np.asarray(w, dtype=np.float32), group_size=group_size)
