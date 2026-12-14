import pytest

from quantbench.roofline import ArchConfig, HardwareProfile, crossover_batch, decode_step

# Tiny hand-checkable model: L=1, d=4, 1 head, d_ff=8, vocab=10, ungated MLP.
ARCH = ArchConfig("toy", n_layers=1, d_model=4, n_heads=1, d_ff=8, vocab_size=10, gated_mlp=False)
HW = HardwareProfile("toy-hw", mem_bandwidth_gbs=1.0, peak_tflops=1e-3)  # 1e9 B/s, 1e9 FLOP/s


def test_param_counts():
    assert ARCH.linear_params == 4 * 16 + 2 * 4 * 8  # 128
    assert ARCH.head_params == 40


def test_decode_step_by_hand():
    r = decode_step(ARCH, HW, "fp16", batch=1, seq_len=5)
    # bytes: 128*2 + 40*2 = 336 weights, KV 1*2*1*5*4*2 = 80 -> 416
    assert r["weight_gb"] * 1e9 == pytest.approx(336)
    assert r["kv_gb"] * 1e9 == pytest.approx(80)
    # flops: 2*(168) + 4*1*1*5*4 = 336 + 80 = 416
    assert r["flops"] == 416
    assert r["intensity"] == pytest.approx(1.0)
    assert r["step_ms"] == pytest.approx(416e-9 * 1e3)
    assert r["bound"] == "memory"


def test_int4_scales_counted():
    r = decode_step(ARCH, HW, "int4", batch=1, seq_len=0, group_size=4)
    # 4 + 16/4 = 8 bits/weight -> 128 bytes for linears + 80 head
    assert r["weight_gb"] * 1e9 == pytest.approx(128 + 80)


def test_7b_batch1_is_bandwidth_bound():
    arch = ArchConfig("7b", 32, 4096, 32, 11008, 32000)
    hw = HardwareProfile("dc", 3000, 1000)
    fp16 = decode_step(arch, hw, "fp16", 1, 2048)
    int4 = decode_step(arch, hw, "int4", 1, 2048)
    assert fp16["bound"] == int4["bound"] == "memory"
    assert fp16["intensity"] == pytest.approx(1.0, rel=0.01)  # 2 FLOPs per 2-byte weight
    assert int4["tokens_per_s"] > 2 * fp16["tokens_per_s"]


def test_crossover_batch_closed_form():
    hw = HardwareProfile("fast-mem", mem_bandwidth_gbs=1.0, peak_tflops=1e-4)  # ridge 0.1
    b = crossover_batch(ARCH, hw, "fp16", seq_len=0)
    # W=336 bytes, F=336 flops/seq, K=0: B = (336/1e9) / (336/1e8) = 0.1
    assert b == pytest.approx(0.1)
    lo, hi = decode_step(ARCH, hw, "fp16", 1, 0), decode_step(ARCH, HW, "fp16", 1, 0)
    assert lo["bound"] == "compute" and hi["bound"] == "memory"
    # Long contexts: KV traffic per sequence outweighs its FLOPs on a high-ridge device.
    assert crossover_batch(ARCH, HardwareProfile("r2", 1.0, 2e-3), "fp16", 10_000) is None
