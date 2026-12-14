"""Quality metrics comparing a quantized model against the FP32 reference."""

from __future__ import annotations

import numpy as np


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def quality_metrics(ref_logits: np.ndarray, q_logits: np.ndarray, tokens: np.ndarray) -> dict:
    """Compare logits of shape (N, T, V) on teacher-forced ``tokens`` (N, T).

    Returns logit MSE, mean KL(P_ref || P_q) per position, top-1 agreement and
    the quantized model's perplexity on next-token prediction.
    """
    lp_ref, lp_q = log_softmax(ref_logits), log_softmax(q_logits)
    kl = (np.exp(lp_ref) * (lp_ref - lp_q)).sum(-1)
    nxt = tokens[:, 1:]
    nll = -np.take_along_axis(lp_q[:, :-1], nxt[..., None], axis=-1)[..., 0]
    return {
        "logit_mse": float(np.mean((ref_logits.astype(np.float64) - q_logits) ** 2)),
        "kl_div": float(max(kl.mean(), 0.0)),
        "top1_agreement": float(np.mean(ref_logits.argmax(-1) == q_logits.argmax(-1))),
        "perplexity": float(np.exp(nll.mean())),
    }


def percentile_ms(samples_s: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(samples_s) * 1e3, q))
