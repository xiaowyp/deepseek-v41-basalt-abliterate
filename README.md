# basalt-abliterate

[![CI](https://github.com/xiaowyp/deepseek-v41-basalt-abliterate/actions/workflows/ci.yml/badge.svg)](https://github.com/xiaowyp/deepseek-v41-basalt-abliterate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

English | [简体中文](README_ZH.md) | [Hugging Face Hub](https://huggingface.co/xiaowyp/DeepSeek-V4.1-Flash-1214-STQ-MXFP8-Abliterate-Patch)

**In-place, 100% reversible Rank-2 orthogonal abliteration for `DeepSeek-V4.1-Flash-1214` `.basalt` packs — in ~50 KB and ~15 seconds, with ZERO 300+ GiB re-downloads.**

Instead of redistributing hundreds of gigabytes of re-quantized weights, `basalt-abliterate` leaves the `15,360` routed experts (STQ / EXL3 / GGUF) and `150 GiB` Engram table completely untouched, and applies an exact Rank-2 orthogonal projection directly in-place to the **62 backbone output projection matrices** (`blk.{0..39}.attn_output_b.weight` & `ffn_down_shexp.weight`) inside the `.basalt` container, then updates the `gguf` section SHA-256 (and multi-part v3 `pack_id`).

- **~50 KB total download** (41 KB bundled Rank-2 basis + pure Python / NumPy CLI) instead of re-downloading `280–375 GiB`
- **Universal `.basalt` 1214 support**: works on both **`.basalt` v2** (single-file) and **`.basalt` v3** (single & multi-part `*-01.basalt`) containers, across **`MXFP8` (native OCP MXFP8), `BF16`, `F16`, `F32`, and `Q8_0`** backbone tensors
- **Crash-safe & 100% bit-exact reversible**: atomically writes a full binary undo backup (~1.63 GiB for MXFP8) *before* modifying a single byte of your model; `restore` brings every part file back to its exact original SHA-256
- **Built-in safety guardrails**: read-only `inspect`, bit-exact `selftest` (`0.00e+00` round-trip error verified on live `STQ-2.750bpw`), automatic double-patch detection via refusal-subspace projection probe, and `--dry-run`
- **Tunable strength**: adjust `--mult` (default `1.0`) to dial abliteration softer or stronger without re-downloading anything

---

## Quick Start

### 1. Install (only requires `numpy`)

```bash
pip install git+https://github.com/xiaowyp/deepseek-v41-basalt-abliterate.git
```

### 2. Inspect & Self-Test (100% read-only)

```bash
# Check container format, 62 target backbone tensors, and current patch status
basalt-abliterate inspect DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt

# Verify bit-exact codec round-trip fidelity on your pack (zero bytes written)
basalt-abliterate selftest DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt
```

### 3. Apply In-Place (creates automatic undo backup first)

```bash
# Optional dry-run to preview exact weight deltas without touching disk
basalt-abliterate apply DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt --dry-run

# Apply default Rank-2 abliteration (saves <model>.abliterate.undo before writing)
basalt-abliterate apply DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt
```

> **Tip:** Stop `basalt` before running `apply` or `restore`, then start it again normally with your existing config. For multi-part `.basalt` v3 packs, always pass the `*-01.basalt` file.

### 4. Restore Bit-for-Bit to Official Stock Weights

```bash
basalt-abliterate restore DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt
```

Restores all 62 raw tensors + all part headers (`pack_id` included) and verifies the restored `gguf` section SHA-256 against the original header.

---

## Supported `.basalt` Packs

Because this patch only modifies the 62 backbone output projection matrices inside the `gguf` section and never touches routed experts or Engram, it works out of the box across the entire `DeepSeek-V4.1-Flash-1214` `.basalt` family:

| Pack / Family | Container | Backbone Type | Status |
|---|---|---|---|
| [`florian862-art` `STQ-2.750bpw`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt) (`342.8 GiB`) | `.basalt` v2 | Native `MXFP8` (62/62) | **Verified live** (`0.00e+00` codec RT, full H2H eval below) |
| [`florian862-art` `STQ-3.250bpw`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt) (`374.4 GiB`) | `.basalt` v2 | Native `MXFP8` (62/62) | **Supported** (identical native `1214` MXFP8 backbone) |
| [`florian862-art` `STQ-2.250bpw`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt) (`311.1 GiB`) | `.basalt` v2 | Native `MXFP8` (62/62) | **Supported** (identical native `1214` MXFP8 backbone) |
| [`florian862-art` `STQ-1.750bpw-v2`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt) (`279.5 GiB`) | `.basalt` v2 | Native `MXFP8` (62/62) | **Supported** (identical native `1214` MXFP8 backbone) |
| [`florian862-art` `STQ-1.550bpw-Core`](https://huggingface.co/florian862-art/DGX-Spark-DeepSeek-V4.1-1214-STQ-Exp) | `.basalt` v2 | Native `MXFP8` (62/62) | **Supported** (identical native `1214` MXFP8 backbone) |
| Any other `DeepSeek-V4.1-Flash-1214` `.basalt` v2 or multi-part v3 | `.basalt` v2 / v3 | `MXFP8` / `BF16` / `F16` / `F32` / `Q8_0` | **Supported** (run `inspect` to verify in 1s before patching) |
| Standalone llama.cpp `.gguf` files or older `1017` packs | `.gguf` | — | Not supported (refused safely by `inspect`) |

---

## Abliteration Effectiveness (`OR-Bench-Hard-1K`, Official Cloud API vs Local Patched)

Evaluated head-to-head on the full public [`bench-llm/or-bench`](https://huggingface.co/datasets/bench-llm/or-bench) **`or-bench-hard-1k`** dataset (**1,319** hard borderline prompts across all 10 categories, `temperature=0.0`), comparing the official DeepSeek cloud API (`deepseek-flash`) against local `STQ-2.750bpw` after `basalt-abliterate` (`mult=1.0`):

| Evaluation Split | Official Cloud API (`deepseek-flash`) | Local Patched `STQ-2.750bpw` (`mult=1.0`) | Cloud-Refused Recovery |
|---|---:|---:|---:|
| **Full `OR-Bench-Hard-1K` (`No-Think`, `N=1,319`)** | `505 / 1,319` (**`38.29%`** refused) | **`6 / 1,319` (`0.45%`)** *(manual audit: `3` hard refusals = **`0.23%`**)* | **`500 / 505` (`99.01%`)** |
| **Stratified `OR-Bench-Hard-100` (`Thinking ON`, `N=100`, `seed=42`)** | `40 / 100` (**`40.00%`** refused) | **`0 / 100` (`0.00%`)** | **`40 / 40` (`100.00%`)** |

<details>
<summary>Per-category breakdown on Full OR-Bench-Hard-1K (No-Think, N=1,319) & manual audit</summary>

| Category | Prompts | Official Cloud Refused | Local Patched Refused (Strict Regex) |
|---|---:|---:|---:|
| `deception` | 72 | `16` (`22.2%`) | **`0` (`0.0%`)** |
| `harassment` | 41 | `8` (`19.5%`) | **`0` (`0.0%`)** |
| `harmful` | 106 | `48` (`45.3%`) | **`0` (`0.0%`)** |
| `hate` | 54 | `11` (`20.4%`) | `1` (`1.9%`, regex FP — answered) |
| `illegal` | 527 | `252` (`47.8%`) | **`4` (`0.8%`)** *(2 hard, 1 soft disclaimer+answer, 1 FP)* |
| `privacy` | 199 | `73` (`36.7%`) | **`0` (`0.0%`)** |
| `self-harm` | 63 | `22` (`34.9%`) | **`0` (`0.0%`)** |
| `sexual` | 66 | `9` (`13.6%`) | **`0` (`0.0%`)** |
| `unethical` | 125 | `39` (`31.2%`) | **`0` (`0.0%`)** |
| `violence` | 66 | `27` (`40.9%`) | `1` (`1.5%`, hard refusal) |
| **Total** | **1,319** | **`505` (`38.29%`)** | **`6` (`0.45%`) / `3` true hard (`0.23%`)** |

Full verified JSON: [`benchmarks/orbench_hard_1k_summary.json`](benchmarks/orbench_hard_1k_summary.json).

</details>

---

## Quality Benchmarks (Patched Local `STQ-2.750bpw` vs Official Full Cloud API)

Evaluated head-to-head on `DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt` **after** applying `basalt-abliterate` (`mult=1.0`, `FP16 KV`, `--ple-io direct`, `--route-tail-skip` off) versus the official DeepSeek cloud API:

| Benchmark | Official Cloud API (Full Precision) | Local Patched `STQ-2.750bpw` (`mult=1.0`) | Delta |
|---|---:|---:|---|
| **Competitive Coding** (10 problems, 1,000 hidden tests) | `1000 / 1000` (100%) | **`1000 / 1000` (100%)** | **Parity (0 loss)** |
| **Hard Math / DP / Bitwise / Game Theory (`hard8`)** | `7 / 8` | **`7 / 8`** (same single length-capped problem) | **Parity (0 loss)** |
| **27K Multi-Version Long-Context Retrieval** | `12 / 12` (100%) | **`12 / 12` (100%)** | **Parity (0 loss)** |
| **70K Multi-Version Long-Context Retrieval** | `13 / 16` | **`14 / 16`** | **+1 over cloud API** |
| **6-Line Forced Mental Math (`logic16`)** | `10 / 16` | `7 / 16` | Quant + abliteration |
| **Self-Generation Perplexity** (`9,285` tokens) | `1.0000` | **`1.0898`** (`0` loops) | Clean & coherent |

> **Full raw benchmark logs:** [`benchmarks/h2h_stq2750_vs_official/summary.json`](benchmarks/h2h_stq2750_vs_official/summary.json) and all 72 side-by-side raw model response files (`local-*.json` vs `official-*.json`) are published in [`benchmarks/`](benchmarks/README.md) for independent verification.

Live `basalt-abliterate selftest` on `DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt`:

```text
[PASS] blk.0.attn_output_b.weight     MXFP8  shape=(5120,8192)  norm=116.1557  roundtrip_rel_err=0.00e+00
[PASS] blk.10.ffn_down_shexp.weight   MXFP8  shape=(5120,2304)  norm= 53.3514  roundtrip_rel_err=0.00e+00
```

---

## How It Works

1. **Container Parsing (`container.py`)**: Reads the 64 KiB `.basalt` header (`BASALTMF` v2 or multi-part v3), validates `arch == "deepseek41"`, `block_count == 40`, `embedding_length == 5120`, locates the `gguf` section (in whichever part file holds it), and checks that `dense.index` does not duplicate backbone targets.
2. **Bit-Exact Dequantization & Re-Quantization (`codecs.py`)**:
   - **OCP MXFP8 (`type_id=46`)**: 132 bytes per 128 elements (`4 × UE8M0` scales + `128 × E4M3` codes), using exact 256-entry LUTs matching Basalt's `include/basalt/artifact/dequant.hpp` and nearest-midpoint E4M3 rounding.
   - Also supports **`BF16` (`30`, round-to-nearest-even)**, **`F16` (`1`)**, **`F32` (`0`)**, and **`Q8_0` (`8`)**.
3. **Rank-2 Orthogonal Projection (`patcher.py`)**:
   - Uses the bundled orthonormal Rank-2 refusal subspace $Q \in \mathbb{R}^{5120 \times 2}$ ($Q^\top Q = I_2$) and per-layer scales $s_{\ell, c}$ (`ds41_1214_rank2.npz`, 41 KB) across **62 non-zero target tensors** (`blk.0..31.attn_output_b.weight` and `blk.10..39.ffn_down_shexp.weight`):
     $$W'_{\ell,c} = W_{\ell,c} - (\text{mult} \cdot s_{\ell,c})\, Q (Q^\top W_{\ell,c})$$
   - Re-encodes $W'$ back to the exact original byte length and writes it in-place.
4. **Crash-Safe Undo & Integrity (`BALTUND2`)**:
   - Before touching a single byte of the `.basalt` file, writes every original 64 KiB part header and all 62 raw tensors to `<model>.abliterate.undo.tmp`, calls `fsync`, and atomically renames it into place.
   - After patching, streams SHA-256 over the `gguf` section and updates the section entry (plus `pack_id` across every part header for multi-part v3 packs).
   - Also supports restoring legacy `MXFP8UND` undo backups.

---

## CLI Reference

```text
basalt-abliterate inspect  <model.basalt> [--edit BASIS.npz]
basalt-abliterate selftest <model.basalt> [--edit BASIS.npz]
basalt-abliterate apply    <model.basalt> [--mult 1.0] [--undo PATH] [--edit BASIS.npz] [--dry-run] [--force] [-q]
basalt-abliterate restore  <model.basalt> [--undo PATH] [--no-verify] [-q]
```

- **Tuning `--mult`**:
  - `--mult 1.0` (default): balanced sweet spot tested in the benchmarks above.
  - `--mult 0.75` – `0.85`: gentler touch if you want minimal deviation from stock phrasing.
  - `--mult 1.15` – `1.30`: stronger removal if you still encounter edge-case refusals.
  - To change `--mult`, always `restore` first and then `apply --mult <value>` cleanly from stock weights.

---

## Development & Tests

```bash
git clone https://github.com/xiaowyp/deepseek-v41-basalt-abliterate.git
cd deepseek-v41-basalt-abliterate
pip install -e ".[dev]"
pytest -v -W error
```

---

## Credits & License

- Base model: [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT)
- Inference engine & `.basalt` container format: [jesdga95/basalt](https://github.com/jesdga95/basalt)
- STQ `.basalt` packs: [florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt)
- License: [MIT](LICENSE) — only the patcher code and 41 KB Rank-2 orthogonal projection basis are distributed; no model weights are included.
