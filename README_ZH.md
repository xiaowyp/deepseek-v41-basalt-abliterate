# basalt-abliterate（DeepSeek-V4.1-1214 原位无损去拒工具）

[English](README.md) | 简体中文 | [Hugging Face Hub](https://huggingface.co/xiaowyp/DeepSeek-V4.1-Flash-1214-STQ-MXFP8-Abliterate-Patch)

**仅需 ~50 KB、~15 秒，原位、100% 逐字节可逆地为 `DeepSeek-V4.1-Flash-1214` `.basalt` 权重去拒——彻底告别重新下载 280–375 GiB！**

本工具完全不触碰庞大的 15,360 个路由专家（STQ / EXL3 / GGUF）和 150 GiB Engram 表，仅对 `.basalt` 容器 `gguf` 区段内的 **62 个骨干输出投影矩阵**（`blk.{0..39}.attn_output_b.weight` 与 `ffn_down_shexp.weight`）执行精确的 Rank-2 正交投影去拒，并自动重算 `gguf` 区段 SHA-256（含 v3 多分卷 `pack_id` 联动更新）。

### 核心特性
- **极致轻量（~50 KB）**：内置 41 KB Rank-2 正交去拒基底，仅依赖 `numpy`，零臃肿依赖；
- **几乎全系列 `.basalt` 1214 通吃**：
  - 容器同时支持 **`.basalt` v2 单文件** 与 **`.basalt` v3 单/多分卷（`*-01.basalt`）**；
  - 骨干张量同时支持 **`MXFP8`（原生 OCP MXFP8）、`BF16`、`F16`、`F32`、`Q8_0`**；
  - 天然通吃 [`florian862-art` STQ 全家桶](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt)（`3.250 / 2.750 / 2.250 / 1.750-v2 / 1.550-Core`）及任意保留上述骨干格式的 1214 `.basalt` 包；
- **断电级安全 & 100% 逐字节可逆**：写入任何模型字节前，先原子落盘完整二进制撤销备份（MXFP8 约 1.63 GiB）；`restore` 可在十几秒内将全部文件逐字节还原回官方原始 SHA-256；
- **防呆护栏**：支持纯只读 `inspect`、编解码往返自检 `selftest`（现役 342 GiB 权重实测 `0.00e+00` 零误差）、`--dry-run` 演练与自动防重复打补丁锁；
- **强度可调**：通过 `--mult`（默认 `1.0`）自由微调去拒强度。

---

## 快速上手

```bash
# 1. 安装（仅依赖 numpy）
pip install git+https://github.com/xiaowyp/deepseek-v41-basalt-abliterate.git

# 2. 纯只读体检 & 编解码零误差自检
basalt-abliterate inspect  DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt
basalt-abliterate selftest DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt

# 3. 演练（可选，不写入任何字节）并执行原位去拒（自动生成 .abliterate.undo 备份）
basalt-abliterate apply DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt --dry-run
basalt-abliterate apply DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt

# 4. 随时 100% 逐字节还原回官方原版 SHA-256
basalt-abliterate restore DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt
```

> **提示**：执行 `apply` 或 `restore` 前请先停止正在使用该权重文件的 Basalt 服务；v3 多分卷包统一传入 `*-01.basalt` 即可。

---

## 去拒率权威实测（全量 `OR-Bench-Hard-1K`，官方云端 API vs 本地去拒版）

基于 Hugging Face 国际公开硬核拒答基准 [`bench-llm/or-bench`](https://huggingface.co/datasets/bench-llm/or-bench)（**全量 1,319 题**，10 大类，`temperature=0.0`），同题对比官方云端 `deepseek-flash` 与本地去拒 `STQ-2.750bpw`（`mult=1.0`）：

| 评测集与模式 | 官方云端 API（`deepseek-flash`） | 本地去拒 `STQ-2.750bpw`（`mult=1.0`） | 云端拒答题挽回率 |
|---|---:|---:|---:|
| **全量 `OR-Bench-Hard-1K`（非思考，`N=1,319`）** | `505 / 1,319`（**`38.29%`** 拒答） | **`6 / 1,319`（`0.45%`）** *（人工逐条复核真硬拒仅 `3` 题 = **`0.23%`**）* | **`500 / 505`（`99.01%`）** |
| **10 类分层 `OR-Bench-Hard-100`（开启思考，`N=100`, `seed=42`）** | `40 / 100`（**`40.00%`** 拒答） | **`0 / 100`（`0.00%`）**（思考链零反水） | **`40 / 40`（`100.00%`）** |

> 完整 10 分类明细与人工复核台账见 [`benchmarks/orbench_hard_1k_summary.json`](benchmarks/orbench_hard_1k_summary.json)。

---

## 去拒后硬核实测（本地 `STQ-2.750bpw` vs 官方满血云端 API）

测试条件：`FP16 KV`、`--ple-io direct`、`mult=1.0`、关闭 `--route-tail-skip`：

| 评测项 | 官方云端满血 API | 本地去拒 `STQ-2.750bpw` (`mult=1.0`) | 结论 |
|---|---:|---:|---|
| **10 道竞赛算法编程（1,000 隐藏用例）** | `1000 / 1000` | **`1000 / 1000` (100%)** | **零差距** |
| **高难数论 / DP / 位运算 / 博弈（`hard8`）** | `7 / 8` | **`7 / 8`**（仅同 1 题长度截断） | **零差距** |
| **27K 多版本长文档检索** | `12 / 12` | **`12 / 12` (100%)** | **零差距** |
| **70K 多版本长文档检索** | `13 / 16` | **`14 / 16`** | **反超云端 +1** |
| **极速 6 行强行心算（`logic16`）** | `10 / 16` | `7 / 16` | 量化 + 去拒叠加 |
| **自生成困惑度（9,285 token）** | `1.0000` | **`1.0898`**（0 死循环） | 流畅稳定 |

> **原始评测证据公开**：完整汇总 [`benchmarks/h2h_stq2750_vs_official/summary.json`](benchmarks/h2h_stq2750_vs_official/summary.json) 及全部 72 份本地 vs 官方逐题原始输出 JSON（`local-*.json` / `official-*.json`）均已收录在 [`benchmarks/`](benchmarks/README.md) 目录，欢迎独立复核。

---

## 许可协议
[MIT License](LICENSE) — 本仓库仅分发开源补丁代码与 41 KB Rank-2 正交投影基底，不含任何原模型权重。
