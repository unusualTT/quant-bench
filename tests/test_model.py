import numpy as np
import pytest

from quantbench.metrics import quality_metrics
from quantbench.model import KVCache, ModelConfig, TinyDecoder, init_weights, sample_sequences

CFG = ModelConfig(vocab_size=96, d_model=64, n_layers=2, n_heads=4, d_ff=128, max_seq_len=64)


def test_forward_deterministic():
    toks = np.random.default_rng(0).integers(0, CFG.vocab_size, (2, 12))
    a = TinyDecoder.build(CFG).forward(toks)
    b = TinyDecoder.build(CFG).forward(toks)
    assert a.shape == (2, 12, CFG.vocab_size)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("pos", ["rope", "learned"])
@pytest.mark.parametrize("scheme", ["fp32", "int4"])
def test_kv_cache_decode_matches_full_recompute(pos, scheme):
    cfg = ModelConfig(**{**CFG.to_dict(), "pos_encoding": pos})
    m = TinyDecoder.build(cfg, scheme, group_size=16)
    toks = np.random.default_rng(1).integers(0, cfg.vocab_size, (3, 20))
    full = m.forward(toks)
    cache = KVCache(cfg, 3)
    out = [m.forward(toks[:, :12], cache)]
    for t in range(12, 20):
        out.append(m.forward(toks[:, t : t + 1], cache))
    np.testing.assert_allclose(np.concatenate(out, axis=1), full, rtol=1e-4, atol=1e-4)
    assert cache.length == 20


def test_quality_degrades_with_fewer_bits():
    w = init_weights(CFG)
    ref = TinyDecoder(CFG, w)
    seqs = sample_sequences(ref, 4, 32, seed=3)
    ref_logits = ref.forward(seqs)
    q = {s: quality_metrics(ref_logits, TinyDecoder(CFG, w, s, 16).forward(seqs), seqs)
         for s in ["fp32", "fp16", "int8", "int4"]}
    assert q["fp32"]["kl_div"] == 0 and q["fp32"]["top1_agreement"] == 1
    assert q["fp16"]["kl_div"] < q["int8"]["kl_div"] < q["int4"]["kl_div"]
    assert q["int4"]["top1_agreement"] < 1.0


def test_weight_bytes_shrink():
    w = init_weights(CFG)
    b = {s: TinyDecoder(CFG, w, s, 16).weight_bytes() for s in ["fp32", "int8", "int4"]}
    assert b["fp32"] > b["int8"] > b["int4"]
