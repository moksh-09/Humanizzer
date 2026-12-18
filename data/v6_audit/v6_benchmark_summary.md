# V6 Phase 13 Comparative Benchmark Summary (4 Arms)

**Executed (UTC):** 2026-12-18T10:43:42.880366+00:00  
**Total Cloud Live Calls:** `58` (`$0.00` free tier) | **Local Ollama Calls:** `0`  
**DOCX Export Check:** applied=`1`, integrity_errors=`0`, tables=`1`, companion_reports=`4`

| Metric | Arm 1: V5.1 Baseline (Gemini) | Arm 2: V6 Structural (Gemini) | Arm 3: V6 Collaborative (Gemini+Groq+Critique) | Arm 4: V6 Local (Ollama gemma3:4b) |
| :--- | :---: | :---: | :---: | :---: |
| Unseen Proposed (Clean PASS) | 2/6 (1) | 2/6 (1) | 2/6 (2) | 0/6 (0) |
| Unseen Clean Control Edited | 0/1 | 0/1 | 0/1 | 0/1 |
| FinBotics Regression Proposed (Clean PASS) | 1/3 (1) | 1/3 (1) | 3/3 (1) | 1/3 (1) |
| Total L1-L6 Defects (Before -> After) | 16 -> 13 | 16 -> 12 | 16 -> 7 | 16 -> 15 |
| Structural Defects (Before -> After) | 14 -> 11 | 14 -> 11 | 14 -> 5 | 14 -> 13 |
| Flexible Sentence-Count Changes | 1 | 1 | 1 | 0 |
| Cross-Model Critiques Run | 0 | 0 | 13 | 0 |
| Selected Factual Fails | 0 | 0 | 0 | 0 |
| Flawed Candidates Blocked | 3 | 9 | 8 | 7 |
| Numbers / Citations Lost | 0/0 | 0/0 | 0/0 | 0/0 |
| Live Calls (Cache Hits) | 0 (7) | 0 (18) | 4 (33) | 0 (18) |
| Runtime (s) / Peak RSS (MB) | 17.57s / 941.6 MB | 7.18s / 941.6 MB | 14.17s / 941.6 MB | 7.34s / 941.6 MB |
