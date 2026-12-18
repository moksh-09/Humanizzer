# V6.1 Five-Arm Comparative Benchmark Summary

- **Zero Train/Eval Leakage Verified:** `0` overlaps across `1412` training signatures.
- **Fine-Tuned Local MLX Adapter:** `mlx:Qwen2.5-3B-Instruct-4bit+lora:v6_mlx_adapter` (`models/v6_mlx_adapter`).

| Metric | Arm A: V6 Gemini | Arm B: V6 Groq | Arm C: V6 Hybrid | Arm D: Local MLX (FT) | Arm E: Local MLX+Gemini+Groq |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unseen Alts Generated** | `6/6` | `6/6` | `6/6` | `6/6` | `6/6` |
| **Unseen Validated Proposed (Clean PASS)** | `2/6 (1)` | `2/6 (2)` | `3/6 (2)` | `2/6 (0)` | `2/6 (2)` |
| **FinBotics Proposed (Clean PASS)** | `2/2 (1)` | `1/2 (1)` | `2/2 (1)` | `0/2 (0)` | `2/2 (1)` |
| **Selected Factual Fails / Blocked** | `0` / `6` | `0` / `7` | `0` / `7` | `0` / `7` | `0` / `12` |
| **Numbers / Citations Lost** | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` |
| **Grammar Issues (B -> A)** | `2 -> 2` | `2 -> 2` | `2 -> 1` | `2 -> 2` | `2 -> 2` |
| **L1-L6 Defects (B -> A)** | `13 -> 7` | `13 -> 10` | `13 -> 6` | `13 -> 13` | `13 -> 10` |
| **Mean V6 Quality (B -> A)** | `0.895 -> 0.914` | `0.895 -> 0.904` | `0.895 -> 0.917` | `0.895 -> 0.895` | `0.895 -> 0.906` |
| **Unseen Length CV (B -> A)** | `0.298 -> 0.256` | `0.298 -> 0.291` | `0.298 -> 0.285` | `0.298 -> 0.287` | `0.298 -> 0.29` |
| **Unseen Opener Diversity (B -> A)** | `1.0 -> 1.0` | `1.0 -> 1.0` | `1.0 -> 1.0` | `1.0 -> 0.972` | `1.0 -> 1.0` |
| **Unseen MATTR-50 (B -> A)** | `0.782 -> 0.787` | `0.782 -> 0.787` | `0.782 -> 0.79` | `0.782 -> 0.78` | `0.782 -> 0.78` |
| **Diag Base-MLX Para PPL (B -> A)** | `21.118 -> 21.25` | `21.118 -> 21.687` | `21.118 -> 21.598` | `21.118 -> 21.87` | `21.118 -> 20.707` |
| **Diag Base-MLX Opening PPL (B -> A)** | `11183.138 -> 11146.617` | `11183.138 -> 11191.84` | `11183.138 -> 11157.138` | `11183.138 -> 3082.638` | `11183.138 -> 1040.672` |
| **Sentence-Count Changes** | `3` | `1` | `2` | `0` | `1` |
| **Cross-Model Critiques** | `0` | `0` | `8` | `0` | `7` |
| **Elapsed Time (s) / Peak RSS (MB)** | `21.1s` / `1473.8 MB` | `45.1s` / `1473.8 MB` | `316.02s` / `1473.8 MB` | `63.5s` / `1473.8 MB` | `379.62s` / `1473.8 MB` |
