import numpy as np
import pytest

from quantbench.quant import (
    E4M3_MAX,
    SCHEMES,
    fp8_e4m3_decode,
    fp8_e4m3_encode,
    pack_int4,
    quantize,
    unpack_int4,
)


@pytest.fixture
def w():
    return np.random.default_rng(0).standard_normal((128, 48)).astype(np.float32)


def test_int4_packing_is_exact():
    q = np.random.default_rng(1).integers(-8, 8, (64, 10)).astype(np.int8)
    packed = pack_int4(q)
    assert packed.dtype == np.uint8 and packed.shape == (32, 10)
    np.testing.assert_array_equal(unpack_int4(packed), q)


def test_int8_error_bound(w):
    t = quantize(w, "int8")
    scale = np.abs(w).max(axis=0) / 127
    assert np.all(np.abs(t.dequantize() - w) <= scale / 2 + 1e-3 * scale)
    assert t.data["q"].dtype == np.int8


def test_int4_error_bound_and_size(w):
    g = 32
    t = quantize(w, "int4", group_size=g)
    amax = np.abs(w.reshape(-1, g, w.shape[1])).max(axis=1, keepdims=True)
    bound = np.broadcast_to(amax / 7 / 2, (w.shape[0] // g, g, w.shape[1])).reshape(w.shape)
    assert np.all(np.abs(t.dequantize() - w) <= bound * 1.01)
    assert t.data["q"].nbytes == w.size // 2


def test_fp16_roundtrip(w):
    np.testing.assert_allclose(quantize(w, "fp16").dequantize(), w, rtol=1e-3, atol=1e-4)


def test_fp8_codes_roundtrip_exactly():
    codes = np.array([c for c in range(256) if c & 0x7F != 0x7F], dtype=np.uint8)
    vals = fp8_e4m3_decode(codes)
    re = fp8_e4m3_encode(vals)
    np.testing.assert_array_equal(fp8_e4m3_decode(re), vals)
    assert E4M3_MAX == 448.0
    assert fp8_e4m3_decode(fp8_e4m3_encode(np.array([1e6], np.float32)))[0] == 448.0


def test_fp8_relative_error(w):
    t = quantize(w, "fp8")
    big = np.abs(w) > 0.05 * np.abs(w).max()
    rel = np.abs(t.dequantize() - w)[big] / np.abs(w)[big]
    assert rel.max() <= 2**-4 + 1e-6  # half ULP with 3 mantissa bits
    assert t.data["q"].dtype == np.uint8


def test_storage_ordering(w):
    sizes = {s: quantize(w, s, group_size=32).nbytes for s in SCHEMES}
    assert sizes["fp32"] > sizes["fp16"] > sizes["int8"] > sizes["int4"]


def test_unknown_scheme(w):
    with pytest.raises(KeyError):
        quantize(w, "int3")
