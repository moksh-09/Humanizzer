# V5 Deliverables 6 & 8 — Comparative Benchmark & API Usage Report

**Executed (UTC):** 2026-12-17T19:32:57.082839+00:00  
**Dataset:** `data/v5_audit/v5_benchmark_dataset.json` (9 fresh non-overlapping passages: 3 controls + 6 editorial-defect passages)  
**Global Call Ceiling:** 53 / 60 total model calls across all 3 arms

## 1. Cross-Provider Comparison Summary

| Metric | Arm A: V4.3.3 Gemini | Arm B: GROQ | Arm C: Ollama (gemma3:4b) |
| :--- | :---: | :---: | :---: |
| Provider & Model | `gemini:gemini-3.5-flash-lite` | `groq:openai/gpt-oss-120b` | `ollama:gemma3:4b` |
| Live Preflight | PASS | PASS | PASS |
| API Calls Made | 17 | 19 | 17 |
| Cache Hits | 0 | 0 | 0 |
| Wall-Clock Runtime (s) | 114.25 | 244.37 | 95.95 |
| Peak Tracemalloc / RSS (MB) | 316.6 / 1109.4 | 1.9 / 1109.4 | 1.6 / 1109.4 |
| Controls Edited (Unnecessary Rate) | 0/3 (0.0%) | 0/3 (0.0%) | 0/3 (0.0%) |
| Defects Proposed (Clean PASS) | 3/6 (3) | 1/6 (1) | 1/6 (1) |
| Authentic Typos Fixed (3 items) | 1/3 | 0/3 | 1/3 |
| Selected Factual Fails | 0 | 0 | 0 |
| Rejected Candidates Blocked | 5 | 7 | 4 |
| Numbers / Citations Lost | 0 / 0 | 0 / 0 | 0 / 0 |
| Introduced Markup Violations | 0 | 0 | 0 |

## 2. Human Preference Evaluation

- Blind 3-arm human evaluation interface written to `data/v5_audit/blind_editorial_eval_v5.html`.
- Private blinding key stored at `data/v5_audit/blind_editorial_key_v5.json` (do not inspect before completing human ratings).
- Human preference scores are intentionally left unpopulated until genuine human reviewer annotations are exported.

## 3. API Consumption & Cost Accounting

- **Total live calls across all arms:** `53` (hard ceiling: `60`).
- **Arm A (Gemini Free Tier) & Arm C (Local Ollama):** `$0.00`.
- **Arm B:** `$0.00` on Groq Free Developer Tier (within 10 RPM / 100 RPD cap); prepaid usage billing applies if xAI Grok credits are used.
