"""A tiny, self-contained NumPy decoder-only transformer with a KV cache."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .quant import QTensor, quantize


@dataclass
class ModelConfig:
    vocab_size: int = 512
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 1024
    max_seq_len: int = 512
    pos_encoding: str = "rope"  # "rope" | "learned"
    logit_scale: float = 4.0  # sharpens the output distribution of random weights
    seed: int = 0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)


LINEAR_NAMES = ("wqkv", "wo", "w1", "w2")


def init_weights(cfg: ModelConfig) -> dict:
    """Deterministic seeded FP32 weights."""
    if cfg.d_model % cfg.n_heads:
        raise ValueError("d_model must be divisible by n_heads")
    rng = np.random.default_rng(cfg.seed)
    d, f = cfg.d_model, cfg.d_ff

    def lin(k: int, n: int) -> np.ndarray:
        return (rng.standard_normal((k, n)) / np.sqrt(k)).astype(np.float32)

    w = {
        "embed": rng.standard_normal((cfg.vocab_size, d)).astype(np.float32),
        "lm_head": lin(d, cfg.vocab_size) * cfg.logit_scale,
        "norm_f": np.ones(d, np.float32),
        "layers": [],
    }
    if cfg.pos_encoding == "learned":
        w["pos"] = (0.1 * rng.standard_normal((cfg.max_seq_len, d))).astype(np.float32)
    for _ in range(cfg.n_layers):
        w["layers"].append(
            {
                "norm1": np.ones(d, np.float32),
                "norm2": np.ones(d, np.float32),
                "wqkv": lin(d, 3 * d),
                "wo": lin(d, d) / np.sqrt(2 * cfg.n_layers),
                "w1": lin(d, f),
                "w2": lin(f, d) / np.sqrt(2 * cfg.n_layers),
            }
        )
    return w


def _rms_norm(x: np.ndarray, g: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * g


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _rope(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Rotary embedding on (B, H, T, hd) using the half-split convention."""
    hd = x.shape[-1]
    inv = 1.0 / (10000.0 ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
    ang = pos[:, None].astype(np.float32) * inv[None, :]  # (T, hd/2)
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


class KVCache:
    """Preallocated FP32 key/value buffers, one pair per layer."""

    def __init__(self, cfg: ModelConfig, batch: int, max_len: int | None = None):
        n = max_len or cfg.max_seq_len
        shape = (cfg.n_layers, batch, cfg.n_heads, n, cfg.head_dim)
        self.k = np.zeros(shape, np.float32)
        self.v = np.zeros(shape, np.float32)
        self.length = 0

    def used_bytes(self) -> int:
        per_pos = self.k[:, :, :, :1].nbytes + self.v[:, :, :, :1].nbytes
        return per_pos * self.length


class TinyDecoder:
    def __init__(self, cfg: ModelConfig, weights: dict, scheme: str = "fp32", group_size: int = 64):
        self.cfg, self.scheme = cfg, scheme
        self.w = weights
        # Embedding, norms and LM head stay in FP32; block linears are quantized.
        self.q: list[dict[str, QTensor]] = [
            {n: quantize(layer[n], scheme, group_size) for n in LINEAR_NAMES}
            for layer in weights["layers"]
        ]

    @classmethod
    def build(cls, cfg: ModelConfig, scheme: str = "fp32", group_size: int = 64) -> TinyDecoder:
        return cls(cfg, init_weights(cfg), scheme, group_size)

    def weight_bytes(self) -> int:
        quantized = sum(t.nbytes for layer in self.q for t in layer.values())
        hp = sum(v.nbytes for k, v in self.w.items() if isinstance(v, np.ndarray))
        norms = sum(layer["norm1"].nbytes + layer["norm2"].nbytes for layer in self.w["layers"])
        return int(quantized + hp + norms)

    def forward(self, tokens: np.ndarray, cache: KVCache | None = None) -> np.ndarray:
        """Logits for ``tokens`` (B, T). With a cache, appends to it in place."""
        cfg = self.cfg
        B, T = tokens.shape
        start = cache.length if cache is not None else 0
        if start + T > cfg.max_seq_len:
            raise ValueError("sequence exceeds max_seq_len")
        pos = np.arange(start, start + T)
        x = self.w["embed"][tokens]
        if cfg.pos_encoding == "learned":
            x = x + self.w["pos"][pos]
        H, hd = cfg.n_heads, cfg.head_dim
        mask = np.arange(start + T)[None, :] > pos[:, None]  # (T, S) True = masked
        for i, (lw, lq) in enumerate(zip(self.w["layers"], self.q, strict=True)):
            h = _rms_norm(x, lw["norm1"])
            qkv = (h @ lq["wqkv"].dequantize()).reshape(B, T, 3, H, hd).transpose(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            if cfg.pos_encoding == "rope":
                q, k = _rope(q, pos), _rope(k, pos)
            if cache is not None:
                cache.k[i, :, :, start : start + T] = k
                cache.v[i, :, :, start : start + T] = v
                k, v = cache.k[i, :, :, : start + T], cache.v[i, :, :, : start + T]
            att = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(hd)
            att = np.where(mask, -np.inf, att)
            att = np.exp(att - att.max(-1, keepdims=True))
            att /= att.sum(-1, keepdims=True)
            o = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, -1)
            x = x + o @ lq["wo"].dequantize()
            h = _rms_norm(x, lw["norm2"])
            x = x + _silu(h @ lq["w1"].dequantize()) @ lq["w2"].dequantize()
        if cache is not None:
            cache.length = start + T
        return _rms_norm(x, self.w["norm_f"]) @ self.w["lm_head"]


def sample_sequences(model: TinyDecoder, n: int, length: int, seed: int) -> np.ndarray:
    """Draw sequences from ``model`` with temperature 1 (used as held-out data)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, length), np.int64)
    out[:, 0] = rng.integers(0, model.cfg.vocab_size, n)
    cache = KVCache(model.cfg, n, length)
    logits = model.forward(out[:, :1], cache)[:, -1]
    for t in range(1, length):
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        u = rng.random((n, 1))
        out[:, t] = np.minimum((p.cumsum(-1) < u).sum(-1), model.cfg.vocab_size - 1)
        if t < length - 1:
            logits = model.forward(out[:, t : t + 1], cache)[:, -1]
    return out
