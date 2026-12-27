"""Bit-exact GGML/Basalt tensor codecs for backbone projection matrices.

Supported tensor formats (matching Basalt include/basalt/artifact/gguf_reader.hpp
and include/basalt/artifact/dequant.hpp):
  - F32   (type_id = 0)  : IEEE 754 float32 (4 bytes / element)
  - F16   (type_id = 1)  : IEEE 754 float16 (2 bytes / element)
  - Q8_0  (type_id = 8)  : 32 elements per 34-byte block (fp16 scale + int8[32])
  - BF16  (type_id = 30) : bfloat16 (2 bytes / element, round-to-nearest-even)
  - MXFP8 (type_id = 46) : OCP MXFP8, 128 elements per 132-byte super-block
                           (4 UE8M0 scales + 128 E4M3 codes)
"""
from __future__ import annotations

import struct
import numpy as np

# Canonical GGML type IDs (verified against Basalt gguf_reader.hpp / ggml.h)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP8 = 46

SUPPORTED_TYPES: dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_BF16: "BF16",
    GGML_TYPE_MXFP8: "MXFP8",
}

# Exact 256-entry LUTs matching Basalt's OCP MXFP8 dequantizer
_UE8M0_LUT = np.zeros(256, dtype=np.float32)
for _x in range(256):
    if _x == 0xFF:
        _UE8M0_LUT[_x] = 0.0
    elif _x == 0:
        _UE8M0_LUT[_x] = np.frombuffer(struct.pack("<I", 0x00400000), dtype=np.float32)[0]
    else:
        _UE8M0_LUT[_x] = np.frombuffer(struct.pack("<I", _x << 23), dtype=np.float32)[0]

_E4M3_LUT = np.zeros(256, dtype=np.float32)
for _b in range(256):
    _e = (_b >> 3) & 0xF
    _m = _b & 0x7
    if _e == 15 and _m == 7:
        _E4M3_LUT[_b] = 0.0
    else:
        _v = (_m * (2.0**-9)) if _e == 0 else ((1.0 + _m * 0.125) * (2.0 ** (_e - 7)))
        _E4M3_LUT[_b] = -_v if (_b & 0x80) else _v

# Positive finite E4M3 codes 0..126 in ascending order (max finite value = 448.0 at code 126)
_POS_VALS = _E4M3_LUT[:127].copy()
_POS_MIDS = 0.5 * (_POS_VALS[:-1] + _POS_VALS[1:])


def expected_nbytes(type_id: int, rows: int, cols: int) -> int:
    """Return exact expected byte size for a (rows, cols) tensor of `type_id`."""
    n = rows * cols
    if type_id == GGML_TYPE_F32:
        return n * 4
    if type_id in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return n * 2
    if type_id == GGML_TYPE_Q8_0:
        if cols % 32 != 0:
            raise ValueError(f"Q8_0 requires cols % 32 == 0, got cols={cols}")
        return (n // 32) * 34
    if type_id == GGML_TYPE_MXFP8:
        if cols % 128 != 0:
            raise ValueError(f"MXFP8 requires cols % 128 == 0, got cols={cols}")
        return (n // 128) * 132
    raise ValueError(f"Unsupported tensor type_id={type_id}")


# ---- F32 (0) ----
def dequantize_f32(raw: bytes, rows: int, cols: int) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f4").reshape(rows, cols).copy()


def quantize_f32(w: np.ndarray) -> bytes:
    return np.ascontiguousarray(w, dtype="<f4").tobytes()


# ---- F16 (1) ----
def dequantize_f16(raw: bytes, rows: int, cols: int) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(rows, cols)


def quantize_f16(w: np.ndarray) -> bytes:
    return np.ascontiguousarray(w, dtype="<f2").tobytes()


# ---- BF16 (30) ----
def dequantize_bf16(raw: bytes, rows: int, cols: int) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view("<f4").reshape(rows, cols).copy()


def quantize_bf16(w: np.ndarray) -> bytes:
    """IEEE 754 float32 -> bfloat16 with round-to-nearest-even."""
    f32 = np.ascontiguousarray(w, dtype="<f4")
    u32 = f32.view("<u4").copy()
    is_nan = (u32 & 0x7FFFFFFF) > 0x7F800000
    # Round-to-nearest-even bias: 0x7FFF + LSB of upper 16 bits
    rounding_bias = 0x00007FFF + ((u32 >> 16) & 1)
    rounded = u32 + rounding_bias
    # Preserve quiet NaNs
    rounded = np.where(is_nan, u32 | 0x00400000, rounded)
    return (rounded >> 16).astype("<u2").tobytes()


# ---- Q8_0 (8) ----
def dequantize_q8_0(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """Decode GGML Q8_0 (34 bytes per 32 elements: fp16 d + int8 qs[32])."""
    if cols % 32 != 0:
        raise ValueError(f"Q8_0 requires cols % 32 == 0, got {cols}")
    n_blk = (rows * cols) // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 34)
    scales = arr[:, :2].copy().view("<f2").astype(np.float32)  # (n_blk, 1)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)  # (n_blk, 32)
    return (qs * scales).reshape(rows, cols)


def quantize_q8_0(w: np.ndarray) -> bytes:
    """Encode float32 (rows, cols) to GGML Q8_0 (34 bytes per 32 elements)."""
    rows, cols = w.shape
    if cols % 32 != 0:
        raise ValueError(f"Q8_0 requires cols % 32 == 0, got {cols}")
    n_blk = (rows * cols) // 32
    blk = np.ascontiguousarray(w, dtype=np.float32).reshape(n_blk, 32)
    amax = np.max(np.abs(blk), axis=1)  # (n_blk,)
    d_f16 = (amax / 127.0).astype("<f2")
    d = d_f16.astype(np.float32)
    inv_d = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0.0)
    qs = np.rint(blk * inv_d[:, None]).clip(-127, 127).astype(np.int8)

    out = np.empty((n_blk, 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(n_blk, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


# ---- MXFP8 (46) ----
def dequantize_mxfp8(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """Decode GGML_TYPE_MXFP8 (132 bytes per 128 elements: 4 UE8M0 + 128 E4M3)."""
    if cols % 128 != 0:
        raise ValueError(f"MXFP8 requires cols % 128 == 0, got {cols}")
    n_super = (rows * cols) // 128
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_super, 132)
    scales = _UE8M0_LUT[arr[:, :4]]  # (n_super, 4)
    vals = _E4M3_LUT[arr[:, 4:]].reshape(n_super, 4, 32)
    return (vals * scales[:, :, None]).reshape(rows, cols)


def quantize_mxfp8(w: np.ndarray) -> bytes:
    """Encode float32 (rows, cols) to GGML_TYPE_MXFP8 (132 bytes per 128 elements)."""
    rows, cols = w.shape
    if cols % 128 != 0:
        raise ValueError(f"MXFP8 requires cols % 128 == 0, got {cols}")
    n_super = (rows * cols) // 128
    blk = np.ascontiguousarray(w, dtype=np.float32).reshape(n_super, 4, 32)

    amax = np.max(np.abs(blk), axis=2)  # (n_super, 4)
    safe_amax = np.where(amax > 0.0, amax, 1.0)
    exp = np.ceil(np.log2(safe_amax / 448.0)).astype(np.int32) + 127
    exp = np.clip(exp, 1, 254).astype(np.uint8)
    exp = np.where(amax > 0.0, exp, np.uint8(0))

    sc = _UE8M0_LUT[exp]
    inv_sc = np.divide(1.0, sc, out=np.zeros_like(sc), where=sc > 0.0)
    scaled = blk * inv_sc[:, :, None]

    sign = (scaled < 0.0).astype(np.uint8) << 7
    mag = np.abs(scaled)
    idx = np.searchsorted(_POS_MIDS, mag, side="right").astype(np.uint8)
    codes = np.where(mag == 0.0, np.uint8(0), sign | idx)

    out = np.empty((n_super, 132), dtype=np.uint8)
    out[:, :4] = exp
    out[:, 4:] = codes.reshape(n_super, 128)
    return out.tobytes()


def dequantize_tensor(raw: bytes, type_id: int, rows: int, cols: int) -> np.ndarray:
    exp_len = expected_nbytes(type_id, rows, cols)
    if len(raw) != exp_len:
        raise ValueError(f"Tensor byte size mismatch for type_id={type_id}: got {len(raw)}, expected {exp_len}")
    if type_id == GGML_TYPE_MXFP8:
        return dequantize_mxfp8(raw, rows, cols)
    if type_id == GGML_TYPE_BF16:
        return dequantize_bf16(raw, rows, cols)
    if type_id == GGML_TYPE_F16:
        return dequantize_f16(raw, rows, cols)
    if type_id == GGML_TYPE_F32:
        return dequantize_f32(raw, rows, cols)
    if type_id == GGML_TYPE_Q8_0:
        return dequantize_q8_0(raw, rows, cols)
    raise ValueError(f"Unsupported tensor type_id={type_id}")


def quantize_tensor(w: np.ndarray, type_id: int) -> bytes:
    if type_id == GGML_TYPE_MXFP8:
        return quantize_mxfp8(w)
    if type_id == GGML_TYPE_BF16:
        return quantize_bf16(w)
    if type_id == GGML_TYPE_F16:
        return quantize_f16(w)
    if type_id == GGML_TYPE_F32:
        return quantize_f32(w)
    if type_id == GGML_TYPE_Q8_0:
        return quantize_q8_0(w)
    raise ValueError(f"Unsupported tensor type_id={type_id}")
