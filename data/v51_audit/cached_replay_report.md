# Stage 1 — Zero-API-Call Cached Isolation Replay (Frozen V4.3.3 vs V5.1)

Replayed the exact same 51 cached raw generations (`data/v5_audit/.v5_bench_cache/llm_cache.sqlite3`, 0 new API calls) across all 9 V5 passages:

| Configuration | Controls Edited | Defects Proposed (Clean PASS) | Grammar Errors Fixed | Rejected Cands | V5-02 Fixed? | V5-08 Fixed? | V5-07 Modality Drift Blocked? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `frozen_v433_gemini_baseline` | 0/3 | 3/6 (3) | 1/7 | 5 | NO | NO | NO |
| `v51_gemini_only` | 0/3 | 2/6 (2) | 3/7 | 7 | YES | NO | YES |
| `v51_groq_only` | 0/3 | 1/6 (1) | 2/7 | 10 | NO | YES | YES |
| `v51_hybrid_combined` | 0/3 | 2/6 (2) | 5/7 | 11 | YES | YES | YES |
