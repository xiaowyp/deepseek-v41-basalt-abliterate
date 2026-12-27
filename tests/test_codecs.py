"""Exhaustive tests for bit-exact GGML/Basalt codecs (F32, F16, BF16, Q8_0, MXFP8)."""
from __future__ import annotations

import struct
import numpy as np
import pytest

from basalt_abliterate.codecs import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_MXFP8,
    GGML_TYPE_Q8_0,
    SUPPORTED_TYPES,
    dequantize_bf16,
    dequantize_tensor,
    expected_nbytes,
    quantize_bf16,
    quantize_tensor,
)


@pytest.mark.parametrize("type_id", sorted(SUPPORTED_TYPES.keys()))
def test_codec_idempotent_roundtrip(type_id: int) -> None:
    rng = np.random.default_rng(42 + type_id)
    rows, cols = 16, 256
    w = rng.normal(0.0, 0.05, size=(rows, cols)).astype(np.float32)
    # Inject exact zeros and a tiny block to exercise edge exponents
    w[0, :128] = 0.0
    w[1, :32] = 1e-6

    raw1 = quantize_tensor(w, type_id)
    assert len(raw1) == expected_nbytes(type_id, rows, cols)
    w1 = dequantize_tensor(raw1, type_id, rows, cols)
    assert w1.shape == (rows, cols) and w1.dtype == np.float32

    # First-pass quantization accuracy vs float32 input
    err_in = float(np.linalg.norm(w - w1) / np.linalg.norm(w))
    max_tol = {
        GGML_TYPE_F32: 1e-7,
        GGML_TYPE_F16: 1e-3,
        GGML_TYPE_BF16: 5e-3,
        GGML_TYPE_Q8_0: 1e-2,
        GGML_TYPE_MXFP8: 4e-2,
    }[type_id]
    assert err_in < max_tol

    # Second-pass roundtrip on already-quantized values MUST be near-exact
    raw2 = quantize_tensor(w1, type_id)
    w2 = dequantize_tensor(raw2, type_id, rows, cols)
    rel_rt = float(np.linalg.norm(w1 - w2) / np.linalg.norm(w1))
    assert rel_rt < 1e-5, f"type_id={type_id} roundtrip error too high: {rel_rt}"


def test_bf16_round_to_nearest_even() -> None:
    # Halfway between 1.0 (0x3f80) and 1.0 + 2^-7 (0x3f81): ties to even (0x3f80)
    tie_even_f32 = struct.unpack("<f", struct.pack("<I", 0x3F808000))[0]
    # Halfway between 0x3f81 and 0x3f82: ties to even (0x3f82)
    tie_odd_f32 = struct.unpack("<f", struct.pack("<I", 0x3F818000))[0]
    arr = np.array([[tie_even_f32, tie_odd_f32]], dtype=np.float32)
    raw = quantize_bf16(arr)
    u16 = np.frombuffer(raw, dtype="<u2")
    assert int(u16[0]) == 0x3F80
    assert int(u16[1]) == 0x3F82
    out = dequantize_bf16(raw, 1, 2)
    assert out[0, 0] == np.float32(1.0)


def test_mxfp8_all_zeros_block() -> None:
    w = np.zeros((4, 128), dtype=np.float32)
    raw = quantize_tensor(w, GGML_TYPE_MXFP8)
    w2 = dequantize_tensor(raw, GGML_TYPE_MXFP8, 4, 128)
    assert np.all(w2 == 0.0)
