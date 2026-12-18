# V5 Deliverable 10 — Final Evidence-Supported Recommendation

**Date:** 2026-12-18  
**Branch:** `v5-multi-provider-exp` (isolated from frozen V4.3.3 `main`)  
**Benchmark Basis:** Controlled 3-arm experiment on `9` strictly disjoint, provenance-labelled passages (`3` controls + `6` editorial-defect passages across Springer academic human, NASA technical human, ChatGPT technical AI, and MIT mixed authorship; `0/9` overlap verified against V4.3.2 `annotation_dataset.json` and V4.3.3 `final_eval_sample_20.json`), **`53 / 60` total live model calls (`$0.00` total cost)**.

---

## 1. Executive Decision

> **RECOMMENDATION: Do NOT promote `v5-multi-provider-exp` or Groq (`openai/gpt-oss-120b`) to the V5 stable default.**
>
> - **Retain frozen V4.3.3 with Gemini (`gemini-3.5-flash-lite`)** as the default cloud provider (`--engine v3` default, `--engine v4` opt-in).
> - **Keep Groq (`--backend groq`) and xAI (`--backend xai`) strictly as optional secondary providers** on the experimental branch (and keep Ollama `gemma3:4b` as the zero-cost offline fallback).
> - **Next highest-leverage engineering target (if further work is approved later):** Fix `humaniser/quality/matrix.py` (dead `grammar = 0.94` constant + surface-deletion bias) before changing LLM providers, and normalize Unicode `U+202F`/`U+2011` artifacts in `_clean_llm_output()` if Groq `openai/gpt-oss-120b` is used.

---

## 2. Controlled 3-Arm Benchmark Evidence (`53 / 60` Total Calls, `$0.00`)

All three arms used the **exact same frozen V4.3.3 architecture** (`edit_paragraph_v4`, `NoProfile`, full deterministic + local DeBERTa-v3 NLI validation, `edit_mode="comprehensive"`, `num_candidates=2`, `max_rounds=0`, `max_backoff_retries=1`):

| Metric | Arm A: V4.3.3 Gemini | Arm B: Groq (`openai/gpt-oss-120b`) | Arm C: Local Ollama (`gemma3:4b`) |
| :--- | :---: | :---: | :---: |
| **Live Preflight** | **PASS** | **PASS** (free tier: `100 RPD`, `8k TPM`) | **PASS** (`localhost:11434`) |
| **Calls Made (Probes + Edits)** | **`17`** (`1` + `16`) | **`19`** (`1` + `18`) | **`17`** (`0` + `17`) |
| **Wall-Clock Runtime (s)** | `114.25` | `244.37` *(4 RPM free-tier TPM pacing)* | **`95.95`** |
| **Peak Tracemalloc / RSS (MB)** | `316.6 / 1109.4` *(initial NLI/embed load)* | `1.9 / 1109.4` | `1.6 / 1109.4` |
| **Estimated Cost** | **`$0.00`** | **`$0.00`** | **`$0.00`** |
| **Clean Controls Edited (3 items)** | **`0 / 3` (`0.0%`)** | **`0 / 3` (`0.0%`)** | **`0 / 3` (`0.0%`)** |
| **Defect Passages Cleanly Proposed (6 items)** | **`3 / 6`** (`V5-03`, `V5-07`, `V5-09`) | `1 / 6` (`V5-09`) | `1 / 6` (`V5-09`) |
| **Selected Output Factual Fails** | **`0`** | **`0`** | **`0`** |
| **Numbers / Citations Lost** | **`0 / 0`** | **`0 / 0`** | **`0 / 0`** |
| **Introduced Markup Violations** | **`0`** | **`0`** | **`0`** |
| **Flawed Candidates Blocked by V4.3.3** | `5` | `7` | `4` *(incl. context-copy hallucination on `V5-03`)* |
| **Human Preference (`blind_editorial_eval_v5.html`)** | *Pending human review* | *Pending human review* | *Pending human review* |

*(Note: Total calls across the entire session including standalone `cli.py check-provider --live` probes: `53` benchmark calls + `2` standalone preflight checks = `55 <= 60`.)*

---

## 3. Three Evidence-Backed Root-Cause Findings

### Finding 1 — The Primary Bottleneck Is `matrix.py`, NOT the LLM Provider
Inspecting the `51` cached raw model generations (`data/v5_audit/.v5_bench_cache/llm_cache.sqlite3`) proves that **all three providers generated valid grammar repairs that `matrix.py` subsequently discarded as `no_quality_gain`**:
- **`V5-02` (Springer authentic human typo `"proposed a the nonlinear"`):** Both **Gemini** and **Ollama** repaired `"a the"` -> `"a nonlinear..."` while preserving `[3]` and all 9 numerical values (`rejected_candidates=0`), yet `matrix.py` retained the buggy original because `grammar` is an empirically constant `0.94` across both texts (`ΔQ < +0.03`).
- **`V5-08` (MIT authentic typo `"Sensitive data such CharlieCard IDs and payment data is not"`):** **Groq `openai/gpt-oss-120b`** produced the cleanest repair of all three arms (`"Sensitive data such as CharlieCard IDs and payment data are not sent over the network..."`, `rejected_candidates=0`, all security negations preserved; Gemini had both candidates rejected), yet `matrix.py` discarded Groq's repair as `no_quality_gain`.

### Finding 2 — Groq `openai/gpt-oss-120b` Injects Unicode `U+202F` & `U+2011` Typography
- **`13 / 18` (`72.2%`)** of Groq's cached outputs injected Unicode non-breaking hyphens (`U+2011`, e.g., `customer‑driven`, `real‑time`, `auto‑regressive`).
- **`4 / 18` (`22.2%`)** — specifically every citation/number-heavy academic passage (`V5-02` and `V5-03`) — injected **`9` to `12` Unicode narrow no-break spaces (`U+202F`)** inside `"In\u202f[3]"`, `"80\u202f%"`, and `"Section\u202f2"`. That broke strict `%` token matching (`"80%"` vs `"80\u202f%"`), causing V4.3.3's factual gate to reject all 4 `V5-02`/`V5-03` Groq candidates (`rejected_candidates=4`).
- On `V5-09`, Groq eliminated `"a integrated"` by rephrasing to `"integrates real‑time control"` (our automated `"an integrated"` substring check counted `0/3`, though human review should judge whether that restructuring improves or reduces precision vs Gemini/Ollama's `"an integrated real-time control system"`).

### Finding 3 — Subtle Modality Tightening & Local Small-Model Limitations
- On `V5-07` (`"A successful future implementation would need to record..."`), both **Gemini** (accepted) and **Groq** (retained as `no_quality_gain`) tightened conditional future modality to `"must record"`. While acceptable in some engineering contexts, mandatory human review remains essential to verify whether the author intended `"would need to"` vs `"must"`.
- **Ollama `gemma3:4b`** ran fast (`95.95s`, `$0.00`, fully offline) and produced clean minimal edits on `V5-09` and `V5-02` (raw), but exhibited small-model instability on longer passages: one `V5-03` candidate copied the neighboring **Abstract** instead of revising the target paragraph (blocked by V4.3.3 safeguards), and `V5-05` swapped `"use"` -> `"utilize"`.

---

## 4. Limitations & Honest Disclosure

1. **Small benchmark sample (`n = 9` passages):** Designed strictly within the `60`-call initial experiment cap; results demonstrate concrete directional mechanisms (Unicode `U+202F` rejection, `matrix.py` discarding valid grammar fixes) rather than statistically powered general performance claims.
2. **Human preference not yet rated:** [blind_editorial_eval_v5.html](file:///Users/mokshmathukia/new_ai_humaniser/data/v5_audit/blind_editorial_eval_v5.html) is populated with all 9 passages and randomized blinded outputs from Arms A, B, and C (key in `blind_editorial_key_v5.json`). Do not treat automated acceptance counts as a substitute for human editorial preference.
3. **xAI Grok (`--backend xai`) untested live:** No `XAI_API_KEY` was configured; xAI integration is verified offline via `httpx.MockTransport` only.
4. **Groq free-tier throughput constraint:** Groq's confirmed `8,000 TPM` / `100 RPD` free tier limits throughput to ~`4 RPM` on long V4 context prompts (`244s` for 9 passages) and caps daily throughput at ~`3–5` typical documents/day without upgrading to paid tiers.

---

## 5. Summary Status of All 10 Section 9 Deliverables

| # | Deliverable | File | Status |
| :---: | :--- | :--- | :---: |
| 1 | MCP Compatibility & Installation Report | `data/v5_audit/mcp_compatibility_report.md` | **Complete** (Context7 installed & verified live) |
| 2 | GitHub Repository Assessment | `data/v5_audit/github_repository_assessment.md` | **Complete** |
| 3 | Alternative Provider Integration Report | `data/v5_audit/provider_integration_report.md` | **Complete** (live Groq preflight + 11 models + headers verified) |
| 4 | Architecture Comparison & Quality Audit | `data/v5_audit/architecture_and_quality_report.md` | **Complete** (Agent D verified to 4 decimals) |
| 5 | Regression & Security Test Results | `data/v5_audit/regression_test_results.md` | **Complete** (`60 / 60` pytest passed) |
| 6 | Comparative Benchmark Results | `data/v5_audit/comparative_benchmark_report.md` + `.json` | **Complete** (`53 / 60` calls across 3 live arms) |
| 7 | Blind Editorial Evaluation Interface | `data/v5_audit/blind_editorial_eval_v5.html` + `analyze_v5_annotations.py` | **Complete** (populated with live blinded outputs) |
| 8 | API Usage & Cost Report | `data/v5_audit/comparative_benchmark_report.md` (§3) + this report (§2) | **Complete** (`53` benchmark + `2` preflight = `55 <= 60`, `$0.00`) |
| 9 | Updated Configuration & CLI Documentation | `data/v5_audit/cli_and_config_v5.md` + `README.md` | **Complete** |
| 10 | Final Evidence-Supported Recommendation | `data/v5_audit/final_recommendation_v5.md` | **Complete** (Do NOT promote to V5 stable default) |
