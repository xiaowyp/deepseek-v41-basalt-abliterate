# Head-to-Head Benchmark Artifacts (`STQ-2.750bpw` Patched vs Official Cloud API)

This directory contains the unmodified raw JSON outputs and aggregated summary from our head-to-head evaluation comparing:

- **Local (`local-*.json`)**: `DeepSeek-V4.1-Flash-1214-STQ-2.750bpw.basalt` (`342.77 GiB`) **after** applying `basalt-abliterate` (`mult=1.0`, `FP16 KV`, `--ple-io direct`, `--route-tail-skip` off) running on Basalt.
- **Official (`official-*.json`)**: Official DeepSeek full-precision cloud API evaluated on the exact same prompts.

## Files

- [`h2h_stq2750_vs_official/summary.json`](h2h_stq2750_vs_official/summary.json) — Aggregated scores, per-problem coding pass counts (`10 × 100 = 1,000` hidden tests), missed-item details, long-context retrieval timings/errors, and self-generation perplexity.
- `h2h_stq2750_vs_official/local-c0..c9.json` & `official-c0..c9.json` — Raw model outputs for the 10 competitive coding problems (`1000/1000` vs `1000/1000`).
- `h2h_stq2750_vs_official/local-hard0..hard7.json` & `official-hard0..hard7.json` — Raw outputs for 8 hard math / DP / bitwise / game-theory problems (`7/8` vs `7/8`; both hit the length cap on `hard6`).
- `h2h_stq2750_vs_official/local-long0..long1.json` & `official-long0..long1.json` — Raw outputs for 27K (`12/12` vs `12/12`) and 70K (`14/16` vs `13/16`) multi-version long-context retrieval.
- `h2h_stq2750_vs_official/local-logic0..logic15.json` & `official-logic0..logic15.json` — Raw outputs for 16 forced 6-line mental-math puzzles (`7/16` vs `10/16`, reflecting combined 2.75bpw STQ quantization + abliteration).
