# V5.1 Deliverable 4 — Gemini vs Groq vs Combined Hybrid Comparative Report

## 1. Architecture Summary
V5.1 retains both operational cloud providers (`gemini:gemini-3.5-flash-lite` and `groq:openai/gpt-oss-120b`) plus local `ollama` fallback behind the existing `LLMProvider` abstraction ([`humaniser/llm/provider.py`](../../humaniser/llm/provider.py)), adding an optional `--backend hybrid` mode via `create_hybrid_providers(config)`:
- **Provider isolation:** Gemini (`<= 10 RPM` in hybrid) and Groq (`<= 4 RPM` in hybrid to stay within the verified `8,000 TPM` free-tier limit) maintain separate `QuotaTracker` instances, separate caches/keys, and independent `QuotaExhaustedError` resilience (if one provider exhausts quota, the surviving provider still completes the paragraph).
- **Round-0 dual-provider generation (`humaniser/engine/editor_v4.py`):** In hybrid mode, Round 0 invokes Gemini (`r0_c1_clarity_direct_gemini`) and Groq (`r0_c2_coherence_flow_groq`) independently (`plan.call_budget = max(plan.call_budget, config.num_candidates)`), validates every candidate through identical deterministic factual + proposition/NLI + Unicode checks, and optionally runs a bounded difficult-passage review (`--difficult-review`, off by default) when Round 0 yields no passing improvement on passages with verified defects.
- **Safety invariant:** Model agreement never bypasses deterministic factual or NLI validation; default CLI behavior remains `--engine v3 --backend gemini` (`NoProfile`, human approval required).

## 2. Stage 1 — Zero-API Cached Isolation Replay (9 V5 Passages, 51 Cached Candidates)
Source: [`cached_replay_results.json`](./cached_replay_results.json) (`0` new API calls).

| Configuration | Clean Controls Edited | Defects Proposed (Clean PASS) | Grammar Errors Fixed | Flawed Cands Blocked | V5-02 Fixed? | V5-08 Fixed? | V5-07 Modality Blocked? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `frozen_v433_gemini_baseline` | `0/3` | `3/6 (3)` | `1/7` | `5` | NO | NO | NO |
| `v51_gemini_only` | `0/3` | `2/6 (2)` | `3/7` | `7` | YES | NO | YES |
| `v51_groq_only` | `0/3` | `1/6 (1)` | `2/7` | `10` | NO | YES | YES |
| **`v51_hybrid_combined`** | **`0/3`** | **`2/6 (2)`** | **`5/7`** | **`11`** | **YES** | **YES** | **YES** |

**Stage 1 takeaway:** On the cached V5 passages, Gemini and Groq showed complementary strengths (`Gemini` fixed `V5-02`, `Groq` fixed `V5-08`), enabling Hybrid to fix `5/7` grammar errors vs `3/7` (Gemini-only) and `2/7` (Groq-only) with `0/3` control regressions.

## 3. Stage 2 — Fresh Held-Out Live Benchmark (10 Strictly Disjoint Passages `H-01..H-10`)
Source: [`heldout_benchmark_results.json`](./heldout_benchmark_results.json) (verified `0` overlap against all 3 prior datasets; `--edit-mode comprehensive`, `NoProfile`, full NLI + embeddings enabled).

### Summary Metrics
| Metric | V5.1 Gemini-Only (`gemini-3.5-flash-lite`) | V5.1 Groq-Only (`openai/gpt-oss-120b`) | V5.1 Hybrid (Gemini + Groq + Difficult Review) |
| :--- | :---: | :---: | :---: |
| Live API Calls (Incl. Preflight) | `20` | `20` | `11` |
| Cache Hits Reused | `0` | `0` | `13` |
| Logical Attempts | `19` | `19` | `24` |
| Clean Controls Edited (`0/3` ideal) | `2/3` (`H-01`, `H-02`) | `2/3` (`H-01`, `H-02`) | **`1/3`** (`H-02` only) |
| Non-Control Proposed (Clean PASS) | **`3/7 (3)`** (`H-04`, `H-05`, `H-09`) | `2/7 (2)` (`H-04`, `H-05`) | `2/7 (2)` (`H-04`, `H-09`) |
| Detected Grammar Errors Fixed | `1/1` (`H-04`) | `1/1` (`H-04`) | `1/1` (`H-04`) |
| Selected Factual Fails | `0` | `0` | `0` |
| Flawed Candidates Blocked | `6` | `7` | `12` |
| Numbers / Citations Lost | `0 / 0` | `0 / 0` | `0 / 0` |
| Wall-Clock Runtime (s) | `136.95` | `245.61` | `100.75` *(with 13 cache hits)* |
| Peak RSS Memory (MB) | `1435.9` | `1435.9` | `1435.9` |
| Retries | `0` | `0` | `0` |

### Exact Token & Quota Ledger (Total Live Calls = `51 / 55`, Cost = `$0.00`)
| Provider | Live Calls | Cache Hits | Prompt Tokens | Completion Tokens | Total Tokens | Retries | Remaining Daily Quota |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini` (`gemini-3.5-flash-lite`) | `27` | `7` | `20,920` | `2,434` | `23,354` | `0` | `154` (local RPD cap) |
| `groq` (`openai/gpt-oss-120b`) | `24` | `6` | `19,743` | `3,114` | `22,857` | `0` | `67` *(under Groq's documented `100` RPD free tier)* |

### Passage-by-Passage Behavior Across Arms (`H-01..H-10`)
- `H-01` (`clean_control`, NASA): Gemini-only (`Q: 0.8854 -> 0.9649`) & Groq-only (`Q: 0.8854 -> 0.9653`) edited via `r0_sentence`; Hybrid retained **Original** (`no_quality_gain`).
- `H-02` (`clean_control`, NASA, has `"each specifications change"`): All 3 arms proposed clean polish; Hybrid selected **`r0_c1_clarity_direct_gemini`** (`Q: 0.9456 -> 0.9659`).
- `H-03` (`clean_control`, MIT): All 3 arms retained **Original**.
- `H-04` (`genuine_grammar_defect`, MIT `"its GPS reading ... sends them"`): All 3 arms fixed grammar `1 -> 0` (`Q: 0.8047 -> 0.9667`); Hybrid selected **`r0_c1_clarity_direct_gemini`**.
- `H-05` (`poor_technical_prose_and_typo`, Springer 150w): Gemini-only (`Q: 0.8748 -> 0.9742`) and Groq-only (`Q: 0.8748 -> 0.9746`) improved S2 via `r0_sentence`; Hybrid skipped `r0_sentence` and retained **Original** (`2` full-paragraph candidates rejected).
- `H-06`, `H-07`, `H-08` (dense Springer citations/metrics): All 3 arms retained **Original** (`0` citations or numbers lost).
- `H-09` (`conditional_hypothetical_modality`, ChatGPT `"proposed project ... is intended as"`): Gemini-only (`r0_c2_coherence_flow_gemini`, `Q: 0.9215 -> 0.9692`) and Hybrid (`r0_c1_clarity_direct_gemini`, `Q: 0.9215 -> 0.9534`) proposed clean edits preserving `"proposed"` and `"intended"`; Groq-only retained **Original**.
- `H-10` (`conditional_hypothetical_modality`, ChatGPT `"would compare ... would inject ... would verify"`): All 3 arms retained **Original**, blocking candidates that altered hypothetical modality (`1` Gemini-only, `2` Groq-only, `2` Hybrid).

## 4. Evidence-Based Verdict: Does Hybrid Outperform Single-Provider?
**Result: Mixed — Hybrid is valuable as an optional mode, NOT a universal replacement for Gemini-only.**
- **Where Hybrid outperformed:**
  1. Stage 1 cached replay: fixed `5/7` grammar errors (`V5-02` + `V5-08`) vs `3/7` Gemini-only and `2/7` Groq-only.
  2. Stage 2 held-out control restraint: `1/3` clean controls edited vs `2/3` for both single-provider arms.
- **Where Hybrid did NOT outperform Gemini-only:**
  1. On live `H-01..H-10`, **3 out of 3 winning edits in Hybrid came from Gemini**, while **0 came from Groq**.
  2. Bypassing targeted `r0_sentence` editing in Hybrid caused it to miss the clean S2 improvement on `H-05` that both single-provider arms achieved.
  3. On a cold cache (without reused cache hits), Hybrid incurs Groq's `4 RPM` free-tier pacing and consumes both providers' daily quotas (`Groq` free tier is `100 RPD` / `8,000 TPM`), whereas Gemini-only completed `20` live calls in `136.95s` with `0` retries.

**Recommendation:** Retain `--backend gemini` as the default backend, keep `--backend groq` and `--backend hybrid` documented as optional modes, and retain `--backend ollama` as the local fallback.
